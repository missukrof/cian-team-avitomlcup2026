"""Do the most val-like train feeds (by the covariate-shift weight) show the same aux-head behaviour as val feeds?
usage: python auxshift.py <run> [n_feeds]"""

import sys, json
import numpy as np, torch
import cup
from cup import load_part, build, load_state, make_batch, open_emb, to_dev, ndcg_flat

run = sys.argv[1]
NF = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
root = './shm/cup2/data'
R = './shm/cup2/runs'
cfg = json.load(open(f'{R}/{run}/cfg.json'))
cfg['amp_dtype'] = torch.float16
cup.POSB = True
dev = torch.device('cuda')
model = build(cfg, dev, root)
load_state(model, torch.load(f'{R}/{run}/pre.pt', map_location=dev)['model'])
model.eval()
E = open_emb(root)


def score(d, idx):
    Mall = np.diff(d['c_off'])
    idx = idx[np.argsort(Mall[idx], kind='stable')]
    A = {}
    S = {}
    for k in range(0, len(idx), 48):
        ix = np.sort(idx[k : k + 48])
        b = make_batch(d, E, ix, cfg['hcap'], True)
        cm = b['cmask'].numpy()
        bd = to_dev(b, dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            s = model(bd)
        a = model._aux.float().cpu().numpy()
        s = s.float().cpu().numpy()
        for r, i in enumerate(ix):
            m = cm[r].sum()
            A[i] = a[r, :m]
            S[i] = s[r, :m]
    return A, S


def rep(tag, d, feeds, A, S):
    sds = []
    cor = []
    zc = []
    top = []
    bot = []
    nd = []
    ndm = []
    Ms = []
    ctr = []
    f = []
    for i in feeds:
        a = A[i]
        s = S[i]
        m = len(a)
        if m < 8:
            continue
        y = np.asarray(d['c_target'][d['c_off'][i] : d['c_off'][i + 1]]).astype(np.float32)
        za = (a - a.mean()) / max(a.std(), 1e-6)
        zs = (s - s.mean()) / max(s.std(), 1e-6)
        sds.append(a.std())
        cor.append(np.mean(za * zs))
        zc.append(za[y > 0].mean() if y.sum() else np.nan)
        o = np.argsort(-a)
        q = max(m // 10, 1)
        top.append(y[o[:q]].mean())
        bot.append(y[o[-q:]].mean())
        Ms.append(m)
        ctr.append(y.mean())
        off = np.array([0, m])
        nd.append(ndcg_flat(s, y, off)[0])
        ndm.append(ndcg_flat(-a, y, off)[0])
        f.append(np.asarray(d['c_f'][d['c_off'][i] : d['c_off'][i + 1]]).astype(np.float64).mean(0))
    print(
        f'{tag:44s} feeds {len(sds):5d} M {np.mean(Ms):6.1f} CTR {np.mean(ctr):.4f} | aux sd {np.mean(sds):.4f} corr(aux,main) {np.mean(cor):+.3f} aux z of clicked {np.nanmean(zc):+.3f} | '
        f'CTR aux top dec {np.mean(top):.4f} bottom {np.mean(bot):.4f} | NDCG main {np.mean(nd):.4f} minus-aux {np.mean(ndm):.4f} | mean f {np.round(np.mean(f, 0), 3)}',
        flush=True,
    )


tr = load_part(root, 'train')
ntr = len(tr['c_off']) - 1
w = np.load(f'{root}/train/w_shift.npy')
print('w_shift: pct 1,10,50,90,99', np.percentile(w, [1, 10, 50, 90, 99]), 'mean', w.mean())
feeds = np.arange(int(ntr * 0.72), int(ntr * 0.72) + NF)
A, S = score(tr, feeds)
wf = w[feeds]
q = np.quantile(wf, [0.5, 0.8, 0.95, 0.99])
rep('train: all', tr, feeds, A, S)
rep('train: w_shift below median', tr, feeds[wf < q[0]], A, S)
rep('train: w_shift 50-80%', tr, feeds[(wf >= q[0]) & (wf < q[1])], A, S)
rep('train: w_shift 80-95%', tr, feeds[(wf >= q[1]) & (wf < q[2])], A, S)
rep('train: w_shift 95-99%', tr, feeds[(wf >= q[2]) & (wf < q[3])], A, S)
rep('train: w_shift top 1%', tr, feeds[wf >= q[3]], A, S)
# per-feed aux sd distribution: is there a cluster of train feeds with a flat aux head, like in val?
sd_tr = np.array([A[i].std() for i in feeds if len(A[i]) >= 8])
va = load_part(root, 'val')
nv = len(va['c_off']) - 1
iv = np.random.default_rng(0).choice(nv, 6000, replace=False)
Av, Sv = score(va, iv)
sd_va = np.array([Av[i].std() for i in iv if len(Av[i]) >= 8])
rep('VAL', va, iv, Av, Sv)
print(
    'per-feed aux sd percentiles 1,5,10,25,50,75,90,99: train',
    np.round(np.percentile(sd_tr, [1, 5, 10, 25, 50, 75, 90, 99]), 3),
    '| val',
    np.round(np.percentile(sd_va, [1, 5, 10, 25, 50, 75, 90, 99]), 3),
)
print('share of feeds with aux sd < 0.08: train', float(np.mean(sd_tr < 0.08)), 'val', float(np.mean(sd_va < 0.08)))
flat = np.array([i for i in feeds if len(A[i]) >= 8 and A[i].std() < 0.08])
if len(flat) > 30:
    rep('train feeds with a flat aux head (sd<0.08)', tr, flat, A, S)
    day = (tr['ts'][flat].astype(np.int64) + 3 * 3600) // 86400
    print(
        '   their days:',
        np.unique(day, return_counts=True),
        '| share of all scored feeds by day:',
        np.unique((tr['ts'][feeds].astype(np.int64) + 3 * 3600) // 86400, return_counts=True),
    )
notflat = np.array([i for i in iv if len(Av[i]) >= 8 and Av[i].std() >= 0.15])
if len(notflat) > 30:
    rep('VAL feeds with a NON-flat aux head (sd>=0.15)', va, notflat, Av, Sv)
