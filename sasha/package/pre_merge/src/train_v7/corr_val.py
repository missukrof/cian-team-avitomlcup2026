# Pool-regime corrector trained on val (5 folds by user, OOF): score' = a * z_blend + g(features of other showings of the item).
# Train feeds are prod tops, val/test are random pool parts: the relation "the item is shown in other feeds soon before / after"
# -> click has the opposite sign there, so it has to be learned on val.  g is a small MLP with a zero-initialised output; loss is the
# listwise softmax over the feed.  Features: counts of showings before/after in 1/6/24/72 h, time to next / since previous showing,
# remaining / elapsed hours in the part, cross-feed f-statistics (fx).  Labels of test are never used; test gets the model fitted on all val.
# Usage: python corr_val.py <name> <val_scores.npy> <test_scores.npy> [--feats xf,fx] [--epochs 12] [--hid 32]
import os, sys, argparse, json
import numpy as np, torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument('name')
ap.add_argument('val')
ap.add_argument('test')
ap.add_argument('--feats', default='xf,fx')
ap.add_argument('--epochs', type=int, default=12)
ap.add_argument('--hid', type=int, default=32)
ap.add_argument('--lr', type=float, default=3e-3)
ap.add_argument('--wd', type=float, default=1e-2)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--bs', type=int, default=256)
ap.add_argument('--drop', type=float, default=0.1)
a = ap.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
XFD = os.environ.get('CUP7_XF', './tmp/cup7/xf')
FXD = os.environ.get('CUP7_FXN', './tmp/cup7/fx')


def zfeed(x, off):
    fi = feed_index(off)
    n = len(off) - 1
    c = np.diff(off).astype(np.float64)
    x = x.astype(np.float64)
    mu = np.bincount(fi, weights=x, minlength=n) / c
    sd = np.sqrt(np.maximum(np.bincount(fi, weights=x * x, minlength=n) / c - mu**2, 1e-12))
    return ((x - mu[fi]) / sd[fi]).astype(np.float32)


def feats(part):
    cols = []
    if 'xf' in a.feats:
        x = np.load(f'{XFD}/{part}_xf.npy').astype(np.float32)
        cnt = np.log1p(np.clip(x[:, :8], 0, None))
        nx = np.where(x[:, 8:10] > 50, -1.0, x[:, 8:10])
        has = (x[:, 8:10] < 50).astype(np.float32)
        cols += [cnt, nx / 4.3, has, x[:, 10:12] / 72.0, (cnt[:, :4] - cnt[:, 4:8])]
    if 'fx' in a.feats:
        f = np.nan_to_num(np.load(f'{FXD}/{part}_fx.npy').astype(np.float32))
        cols.append(f)
    return np.concatenate(cols, 1)


v = load('val', ['c_off', 'c_tgt', 'user_id', 'ts'], mmap=False)
t = load('test', ['c_off', 'ts'], mmap=False)
off = v['c_off']
y = v['c_tgt'].astype(np.float32)
F = len(off) - 1
fi = feed_index(off)
L = np.diff(off)
lkv = np.load('./tmp/cup7/feat/val_link.npy')[:, 0] > 0
lkt = np.load('./tmp/cup7/feat/test_link.npy')[:, 0] > 0
zv = zfeed(np.load(a.val), off) + 10.0 * lkv
zt = zfeed(np.load(a.test), t['c_off']) + 10.0 * lkt
Xv = feats('val')
Xt = feats('test')
mu = Xv.mean(0)
sd = Xv.std(0) + 1e-6
# standardise with pooled val+test statistics (no labels involved)
allx = np.concatenate([Xv, Xt])
mu = allx.mean(0)
sd = allx.std(0) + 1e-6
del allx
Xv = (Xv - mu) / sd
Xt = (Xt - mu) / sd
uid = v['user_id'].astype(np.int64)
g = np.where(uid > 0, uid, -(np.arange(F) + 1))
_, gi = np.unique(g, return_inverse=True)
fold = np.random.default_rng(12345).permutation(gi.max() + 1)[gi] % 5
base = ndcg_feeds(zv, y, off, return_per_feed=True)
print(f'base (with link) {base.mean():.5f}; features {Xv.shape[1]}', flush=True)


class G(nn.Module):
    def __init__(s, d_in, hid, drop):
        super().__init__()
        s.net = nn.Sequential(
            nn.Linear(d_in, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 1)
        )
        nn.init.zeros_(s.net[-1].weight)
        nn.init.zeros_(s.net[-1].bias)
        s.a = nn.Parameter(torch.ones(()))

    def forward(s, z, x):
        return s.a * z + s.net(x).squeeze(-1)


def pack(feeds, offs, Xn, zn, yn=None):
    """padded tensors for a list of feeds"""
    Ls = offs[feeds + 1] - offs[feeds]
    Lm = int(Ls.max())
    B = len(feeds)
    idx = np.zeros((B, Lm), np.int64)
    m = np.arange(Lm)[None, :] < Ls[:, None]
    idx[m] = np.concatenate([np.arange(offs[f], offs[f + 1]) for f in feeds])
    out = [torch.from_numpy(zn[idx]).to(dev), torch.from_numpy(Xn[idx]).to(dev), torch.from_numpy(m).to(dev), idx]
    if yn is not None:
        out.append(torch.from_numpy(yn[idx] * m).to(dev))
    return out


def predict(model, feeds, offs, Xn, zn, n):
    model.eval()
    out = np.zeros(n, np.float32)
    with torch.no_grad():
        fs = feeds[np.argsort(offs[feeds + 1] - offs[feeds])]
        for i in range(0, len(fs), 512):
            z_, x_, m_, idx = pack(fs[i : i + 512], offs, Xn, zn)
            s = model(z_, x_).cpu().numpy()
            mm = m_.cpu().numpy()
            out[idx[mm]] = s[mm]
    model.train()
    return out


def fit(tr_feeds, epochs, eval_fn=None):
    model = G(Xv.shape[1], a.hid, a.drop).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    rng = np.random.default_rng(a.seed)
    hist = []
    for ep in range(epochs):
        fs = tr_feeds[np.argsort(L[tr_feeds] + rng.random(len(tr_feeds)))]
        batches = [fs[i : i + a.bs] for i in range(0, len(fs), a.bs)]
        rng.shuffle(batches)
        for fb in batches:
            z_, x_, m_, idx, y_ = pack(fb, off, Xv, zv, y)
            s = model(z_, x_).masked_fill(~m_, -1e4)
            lp = torch.log_softmax(s, 1)
            nc = y_.sum(1)
            ok = nc > 0
            loss = (-(lp * y_).sum(1)[ok] / nc[ok]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if eval_fn is not None:
            hist.append(eval_fn(model))
    return model, hist


E = a.epochs
oof = np.zeros((E, len(y)), np.float32)
for k in range(5):
    trf = np.flatnonzero(fold != k)
    vaf = np.flatnonzero(fold == k)
    rows = np.flatnonzero(fold[fi] == k)

    def ev(model, vaf=vaf, rows=rows, k=k, store=[0]):
        p = predict(model, vaf, off, Xv, zv, len(y))
        oof[store[0], rows] = p[rows]
        store[0] += 1
        return 0

    fit(trf, E, ev)
    print(f'fold {k} done', flush=True)
res = [float(np.nanmean(ndcg_feeds(oof[e], y, off, return_per_feed=True))) for e in range(E)]
print('OOF NDCG by epoch: ' + ' '.join(f'{e + 1}:{r:.5f}' for e, r in enumerate(res)))
be = int(np.argmax(res))
day = (v['ts'].astype(np.int64) + 3 * 3600) // 86400
d0 = day.min()
per = ndcg_feeds(oof[E - 1], y, off, return_per_feed=True)
print(
    f'last epoch {res[E - 1]:.5f} (delta {res[E - 1] - base.mean():+.5f}); best epoch {be + 1} {res[be]:.5f} (delta {res[be] - base.mean():+.5f}); by day (last): '
    + str([(int(d - d0), round(float(per[day == d].mean()), 5)) for d in np.unique(day) if (day == d).sum() > 100])
)
# where does the gain come from: feeds by share of rows with other showings within 72h
x72 = (np.load(f'{XFD}/val_xf.npy')[:, [3, 7]] > 0).any(1)
sh = np.bincount(fi, weights=x72, minlength=F) / L
for lab, m in [
    ('no such rows', sh == 0),
    ('0-10%', (sh > 0) & (sh <= 0.1)),
    ('10-25%', (sh > 0.1) & (sh <= 0.25)),
    ('>25%', sh > 0.25),
]:
    print(
        f'   feeds with share of rows having other showings {lab}: {m.mean():.3f} of feeds, delta {per[m].mean() - base[m].mean():+.5f}'
    )
model, _ = fit(np.arange(F), E)
pt = predict(model, np.arange(len(t['c_off']) - 1), t['c_off'], Xt, zt, int(t['c_off'][-1]))
od = f'./tmp/cup7/nn/{a.name}'
os.makedirs(od, exist_ok=True)
np.save(f'{od}/val.npy', oof[E - 1])
np.save(f'{od}/test.npy', pt)
json.dump(dict(args=vars(a), base=float(base.mean()), oof=res), open(f'{od}/meta.json', 'w'))
print('a =', float(model.a), '| saved', od)
# effect on the test ranking: public (first 30% of feeds by time) vs private
tf = feed_index(t['c_off'])
order = np.argsort(t['ts'], kind='stable')
pub = np.zeros(len(t['c_off']) - 1, bool)
pub[order[: int(0.30 * len(pub))]] = True


def top1(s_):
    o = np.lexsort((-s_.astype(np.float64), tf))
    return o[t['c_off'][:-1]]


ch = top1(pt) != top1(zt)
print(f'top-1 changed by the corrector: public {ch[pub].mean():.4f} | private {ch[~pub].mean():.4f}')
