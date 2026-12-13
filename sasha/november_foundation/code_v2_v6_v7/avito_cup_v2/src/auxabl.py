"""Which input carries the information about the shown position in train (and is absent in val)?
Permute one input group inside every feed and look at the aux head: within-feed sd and correlation with the true order.
usage: python auxabl.py <run> [n_feeds]"""

import sys, json
import numpy as np, torch
import cup
from cup import load_part, build, load_state, make_batch, open_emb, to_dev

run = sys.argv[1]
NF = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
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
rng = np.random.default_rng(0)
CAND = ['c_cat', 'c_f', 'c_e', 'c_has']


def run_part(part, idx, abl):
    d = load_part(root, part)
    Mall = np.diff(d['c_off'])
    idx = idx[np.argsort(Mall[idx], kind='stable')]
    sds = []
    cors = []
    cm_ = []
    ctr_top = []
    ctr_bot = []
    for k in range(0, len(idx), 48):
        ix = np.sort(idx[k : k + 48])
        b = make_batch(d, E, ix, cfg['hcap'], True)
        cm = b['cmask'].numpy()
        B, Mm = cm.shape
        M = cm.sum(1)
        perm = np.tile(np.arange(Mm), (B, 1))
        for r in range(B):
            perm[r, : M[r]] = rng.permutation(M[r])
        pt = torch.from_numpy(perm)
        keys = {'none': [], 'c_f': ['c_f'], 'c_cat': ['c_cat'], 'emb': ['c_e', 'c_has'], 'all_cand': CAND}.get(abl, [])
        for kk in keys:
            v = b[kk]
            ind = pt.view(B, Mm, *([1] * (v.dim() - 2))).expand_as(v) if v.dim() > 2 else pt
            b[kk] = torch.gather(v, 1, ind)
        if abl == 'no_hist':
            b['hmask'][:, 1:] = False
        if abl == 'hist_shuffle':  # history of another feed of the batch
            pr = torch.from_numpy(rng.permutation(B))
            for kk in ('h_cat', 'h_type', 'h_src', 'h_e', 'h_has', 'hmask'):
                b[kk] = b[kk][pr]
        if abl == 'no_user':
            b['u_e'] = torch.zeros_like(b['u_e'])
        if abl == 'user_shuffle':
            b['u_e'] = b['u_e'][torch.from_numpy(rng.permutation(B))]
        if abl == 'hour0':
            b['hour'] = torch.zeros_like(b['hour'])
        bd = to_dev(b, dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            s = model(bd)
        a = model._aux.float().cpu().numpy()
        s = s.float().cpu().numpy()
        y = b['y'].numpy() if 'y' in b else None
        if abl == 'all_cand' and y is not None:
            y = np.take_along_axis(y, perm, 1)
        for r in range(B):
            m = M[r]
            if m < 8:
                continue
            ar = a[r, :m]
            sr = s[r, :m]
            sds.append(ar.std())
            za = (ar - ar.mean()) / max(ar.std(), 1e-6)
            zs = (sr - sr.mean()) / max(sr.std(), 1e-6)
            cm_.append(np.mean(za * zs))
            if 'p_rk' in b:
                rk = b['p_rk'][r, :m].numpy().astype(np.float64)
                if abl == 'all_cand':
                    rk = rk[perm[r, :m]]
                zr = -(rk - rk.mean()) / max(rk.std(), 1e-6)
                cors.append(np.mean(za * zr))
            if y is not None:
                o = np.argsort(-ar)
                q = max(m // 10, 1)
                ctr_top.append(y[r, :m][o[:q]].mean())
                ctr_bot.append(y[r, :m][o[-q:]].mean())
    print(
        f'{part:5s} {abl:13s} within-feed sd of aux {np.mean(sds):.4f} | corr(aux, main) {np.mean(cm_):+.3f} | '
        + (f'corr(aux, true order) {np.mean(cors):+.3f} | ' if cors else '')
        + (f'CTR of aux top decile {np.mean(ctr_top):.4f} bottom decile {np.mean(ctr_bot):.4f}' if ctr_top else ''),
        flush=True,
    )


ntr = len(np.load(f'{root}/train/c_off.npy')) - 1
nv = len(np.load(f'{root}/val/c_off.npy')) - 1
itr = np.arange(int(ntr * 0.74), int(ntr * 0.74) + NF)
iv = rng.choice(nv, min(NF, nv), replace=False)
for abl in ('none', 'all_cand', 'c_f', 'c_cat', 'emb', 'no_hist', 'hist_shuffle', 'no_user', 'user_shuffle', 'hour0'):
    run_part('train', itr, abl)
    run_part('val', iv, abl)
