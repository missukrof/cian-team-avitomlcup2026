"""What marks the feeds of the second kind (flat aux head)? Score unseen train feeds with a quick-test model, label a feed
B if the within-feed sd of the aux head is < 0.08, and compare everything observable between A and B (train) and val.
usage: python explore19.py <run> [n_feeds]"""

import sys, json
import numpy as np, torch
import cup
from cup import load_part, build, load_state, make_batch, open_emb, to_dev

run = sys.argv[1]
NF = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
root = './shm/cup2/data'
R = './shm/cup2/runs'
np.set_printoptions(linewidth=250, precision=3, suppress=True)
cfg = json.load(open(f'{R}/{run}/cfg.json'))
cfg['amp_dtype'] = torch.float16
cup.POSB = True
dev = torch.device('cuda')
model = build(cfg, dev, root)
load_state(model, torch.load(f'{R}/{run}/pre.pt', map_location=dev)['model'])
model.eval()
E = open_emb(root)


def aux_sd(d, idx):
    Mall = np.diff(d['c_off'])
    order = idx[np.argsort(Mall[idx], kind='stable')]
    out = {}
    for k in range(0, len(order), 48):
        ix = np.sort(order[k : k + 48])
        b = make_batch(d, E, ix, cfg['hcap'], True)
        cm = b['cmask'].numpy()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            model(to_dev(b, dev))
        a = model._aux.float().cpu().numpy()
        for r, i in enumerate(ix):
            out[i] = a[r, : cm[r].sum()].std()
    return np.array([out[i] for i in idx])


def describe(tag, d, feeds):
    co = d['c_off']
    ho = d['h_off']
    M = co[feeds + 1] - co[feeds]
    H = ho[feeds + 1] - ho[feeds]
    uid = (
        np.asarray(d['user_id'][feeds]).astype(np.int64)
        if 'user_id' in d
        else np.load(f'{root}/{PART}/user_id.npy')[feeds].astype(np.int64)
    )
    ue = np.asarray(d['user_emb'][feeds]).astype(np.float64)
    ts = np.asarray(d['ts'][feeds]).astype(np.int64)
    hour = ((ts + 3 * 3600) // 3600) % 24
    T = []
    S = []
    HC = []
    noemb = []
    rep = []
    ncat_h = []
    ncat_c = []
    top_cat_share = []
    same0 = []
    ctr = []
    f = []
    t0 = []
    s0 = []
    ccats = []
    for i in feeds:
        h0, h1 = int(ho[i]), min(int(ho[i + 1]), int(ho[i]) + 128)
        a, b = int(co[i]), int(co[i + 1])
        t = np.asarray(d['h_type'][h0:h1])
        s = np.asarray(d['h_src'][h0:h1])
        hc = np.asarray(d['h_cat'][h0:h1])
        he = np.asarray(d['h_emb'][h0:h1])
        T.append(np.bincount(t, minlength=12)[:12])
        S.append(np.bincount(s, minlength=12)[:12])
        noemb.append(np.mean(he < 0) if len(he) else np.nan)
        rep.append(np.mean(he[1:] == he[:-1]) if len(he) > 1 else np.nan)
        ncat_h.append(len(np.unique(hc)) if len(hc) else 0)
        cc = np.asarray(d['c_cat'][a:b])
        cnt = np.bincount(cc.astype(np.int64), minlength=128)
        ncat_c.append((cnt > 0).sum())
        top_cat_share.append(cnt.max() / (b - a))
        ccats.append(cnt[:128] / (b - a))
        same0.append(np.mean(cc == hc[0]) if len(hc) else np.nan)
        t0.append(t[0] if len(t) else -1)
        s0.append(s[0] if len(s) else -1)
        ctr.append(np.asarray(d['c_target'][a:b]).mean() if 'c_target' in d else np.nan)
        f.append(np.asarray(d['c_f'][a:b]).astype(np.float64).mean(0))
    T = np.array(T).sum(0)
    S = np.array(S).sum(0)
    print(
        f'--- {tag}: feeds {len(feeds)} | M mean {M.mean():.1f} median {np.median(M):.0f} | history len mean {H.mean():.1f} share empty {np.mean(H == 0):.3f} share full(256) {np.mean(H >= 256):.3f}'
    )
    print(
        f'    user_id==0: {np.mean(uid == 0):.3f} | user emb all-zero: {np.mean(np.abs(ue).sum(1) == 0):.3f} | user emb norm mean {np.sqrt((ue**2).sum(1)).mean():.1f} | hour hist (x100) {np.round(np.bincount(hour, minlength=24) / len(hour) * 100).astype(int)}'
    )
    print(f'    history type mix {np.round(T / T.sum(), 3)}')
    print(f'    history src  mix {np.round(S / S.sum(), 3)}')
    print(
        f'    most recent event: type mix {np.round(np.bincount(np.array(t0) + 1, minlength=12)[1:12] / len(t0), 3)} src mix {np.round(np.bincount(np.array(s0) + 1, minlength=12)[1:12] / len(s0), 3)}'
    )
    print(
        f'    history: share without embedding {np.nanmean(noemb):.3f} | repeats of the previous item {np.nanmean(rep):.3f} | distinct categories {np.mean(ncat_h):.2f}'
    )
    print(
        f'    candidates: distinct categories {np.mean(ncat_c):.2f} | share of the top category {np.mean(top_cat_share):.3f} | share in the category of the most recent event {np.nanmean(same0):.3f} | '
        f'feed CTR {np.nanmean(ctr):.4f} | mean f {np.round(np.mean(f, 0), 3)}'
    )
    cm = np.mean(ccats, 0)
    top = np.argsort(-cm)[:8]
    print(f'    top candidate categories (id: share): {[(int(k), round(float(cm[k]), 3)) for k in top]}')
    return cm


PART = 'train'
tr = load_part(root, 'train')
tr['user_id'] = np.load(f'{root}/train/user_id.npy')
ntr = len(tr['c_off']) - 1
feeds = np.arange(int(ntr * 0.72), int(ntr * 0.72) + NF)
feeds = feeds[np.diff(tr['c_off'])[feeds] >= 8]
sd = aux_sd(tr, feeds)
np.save('./shm/cup2/runs/auxsd_train_feeds.npy', feeds)
np.save('./shm/cup2/runs/auxsd_train_sd.npy', sd)
print(
    'train: share B (sd<0.08)', np.mean(sd < 0.08), 'share in between (0.08..0.15)', np.mean((sd >= 0.08) & (sd < 0.15))
)
ca = describe('TRAIN kind A (sd>=0.15)', tr, feeds[sd >= 0.15])
cb = describe('TRAIN kind B (sd<0.08)', tr, feeds[sd < 0.08])
PART = 'val'
va = load_part(root, 'val')
va['user_id'] = np.load(f'{root}/val/user_id.npy')
nv = len(va['c_off']) - 1
iv = np.arange(nv)
iv = iv[np.diff(va['c_off'])[iv] >= 8]
iv = np.random.default_rng(0).choice(iv, 6000, replace=False)
sdv = aux_sd(va, iv)
print('val: share B', np.mean(sdv < 0.08), 'in between', np.mean((sdv >= 0.08) & (sdv < 0.15)))
describe('VAL kind B (sd<0.08)', va, iv[sdv < 0.08])
describe('VAL kind A (sd>=0.15)', va, iv[sdv >= 0.15])
