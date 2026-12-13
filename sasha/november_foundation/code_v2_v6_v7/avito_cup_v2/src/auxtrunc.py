"""Do val feeds look like train feeds with a part of the shown positions removed?
Take unseen train feeds, keep only a subset of the candidates by shown position, and look at the same statistics that
differ between train and val: within-feed sd of the aux head, corr(aux, main), CTR of aux deciles, mean f1..f5.
usage: python auxtrunc.py <run> [n_feeds]"""

import sys, json
import numpy as np, torch
import cup
from cup import load_part, build, load_state, make_batch, open_emb, to_dev, ragged_idx, ndcg_flat

run = sys.argv[1]
NF = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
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


def subpart(d, feeds, keep_fn):
    co = d['c_off']
    ho = d['h_off']
    rows = []
    M2 = []
    fk = []
    for i in feeds:
        a, b = int(co[i]), int(co[i + 1])
        if keep_fn is None:
            k = np.ones(b - a, bool)
        else:
            pos = np.asarray(d['c_pos'][a:b]).astype(np.int64)
            rk = pos.argsort(kind='stable').argsort()
            k = keep_fn(rk, pos, b - a)
        y = np.asarray(d['c_target'][a:b])
        if k.sum() >= 8 and y[k].sum() > 0:
            rows.append(np.arange(a, b)[k])
            M2.append(int(k.sum()))
            fk.append(i)
    fk = np.array(fk)
    rows = np.concatenate(rows)
    M2 = np.array(M2)
    nd = {
        n: np.asarray(d[n][rows]) for n in ('c_cat', 'c_f', 'c_emb', 'c_target') + (('c_pos',) if 'c_pos' in d else ())
    }
    nd['c_off'] = np.r_[0, np.cumsum(M2)].astype(np.int64)
    H = (ho[fk + 1] - ho[fk]).astype(np.int64)
    hi = ragged_idx(ho[fk].astype(np.int64), H)
    for n in ('h_cat', 'h_type', 'h_src', 'h_emb'):
        nd[n] = np.asarray(d[n][hi])
    nd['h_off'] = np.r_[0, np.cumsum(H)].astype(np.int64)
    for n in ('user_emb', 'ts'):
        nd[n] = np.asarray(d[n][fk])
    return nd


def stats(tag, d):
    n = len(d['c_off']) - 1
    Mall = np.diff(d['c_off'])
    order = np.argsort(Mall, kind='stable')
    A = np.zeros(int(d['c_off'][-1]), np.float32)
    S = np.zeros_like(A)
    for k in range(0, n, 48):
        ix = np.sort(order[k : k + 48])
        b = make_batch(d, E, ix, cfg['hcap'], True)
        ci = b['ci'].numpy()
        cm = b['cmask'].numpy()
        bd = to_dev(b, dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            s = model(bd)
        A[ci] = model._aux.float().cpu().numpy()[cm]
        S[ci] = s.float().cpu().numpy()[cm]
    off = d['c_off']
    y = d['c_target'].astype(np.float32)
    fe = np.repeat(np.arange(n), Mall)
    Mc = np.repeat(Mall, Mall)

    def z(v):
        m = np.bincount(fe, v, n) / Mall
        q = np.bincount(fe, v.astype(np.float64) ** 2, n) / Mall
        sd = np.sqrt(np.maximum(q - m * m, 1e-12))
        return (v - m[fe]) / sd[fe], sd

    za, sda = z(A)
    zs, _ = z(S)
    oo = np.lexsort((-A, fe))
    ra = np.empty(len(A), np.int64)
    ra[oo] = np.arange(len(A)) - np.repeat(off[:-1], Mall)
    dec = np.minimum(ra * 10 // Mc, 9)
    nd = ndcg_flat(S, y, off)
    print(
        f'{tag:34s} feeds {n:5d} M {Mall.mean():6.1f} CTR {y.mean():.4f} clicks/feed {y.sum() / n:.2f} | aux sd {sda.mean():.4f} corr(aux,main) {np.mean(za * zs):+.3f} '
        f'aux z of clicked {za[y > 0].mean():+.3f} | CTR aux top dec {y[dec == 0].mean():.4f} bottom dec {y[dec == 9].mean():.4f} | NDCG main {nd.mean():.4f} minus-aux '
        f'{ndcg_flat(-A, y, off).mean():.4f} | mean f {np.round(d["c_f"].astype(np.float64).mean(0), 3)}',
        flush=True,
    )


tr = load_part(root, 'train')
ntr = len(tr['c_off']) - 1
feeds = np.arange(int(ntr * 0.74), int(ntr * 0.74) + NF)
va = load_part(root, 'val')
nv = len(va['c_off']) - 1
stats('VAL (as is)', subpart(va, rng.choice(nv, min(NF, nv), replace=False), None))
stats('train: all shown', subpart(tr, feeds, None))
for K in (1, 3, 10, 20, 30, 50):
    stats(f'train: without the first {K} shown', subpart(tr, feeds, lambda rk, pos, m, K=K: rk >= K))
for K in (20, 30):
    stats(f'train: raw pos >= {K}', subpart(tr, feeds, lambda rk, pos, m, K=K: pos >= K))
stats('train: only the first 30 shown', subpart(tr, feeds, lambda rk, pos, m: rk < 30))
stats('train: without the last 3 shown', subpart(tr, feeds, lambda rk, pos, m: rk < m - 3))
stats('train: random 60% of candidates', subpart(tr, feeds, lambda rk, pos, m: rng.random(m) < 0.6))
