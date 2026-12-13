import os, sys, numpy as np

S = os.environ['V2_STORE']
bad = []
for t in range(0, 512, 32):
    d = f'{S}/train_{t}_{t + 32}'
    off = np.load(d + '/feeds.npz')['c_off']
    y = np.load(d + '/cand.npz')['tgt'].astype(float)
    s = np.load(d + '/teacher_e4oof.npy').astype(np.float32)
    rng = np.random.default_rng(0)
    a_, b_ = [], []
    for k in range(0, len(off) - 1, 13):
        lo, hi = off[k], off[k + 1]
        yy = y[lo:hi]
        npos = int(yy.sum())
        if npos == 0:
            continue
        idcg = (1 / np.log2(np.arange(npos) + 2)).sum()
        tb = rng.random(hi - lo)
        disc = 1 / np.log2(np.arange(hi - lo) + 2)
        a_.append((yy[np.lexsort((tb, -s[lo:hi]))] * disc).sum() / idcg)
        b_.append((yy[np.argsort(tb)] * disc).sum() / idcg)
    a, b = np.mean(a_), np.mean(b_)
    print(f'train_{t}_{t + 32}: teacher {a:.4f} constant {b:.4f}', flush=True)
    if a < b + 0.05:
        bad.append(f'train_{t}_{t + 32}')
if bad:
    print('E4OOF GUARD FAILED:', bad)
    sys.exit(3)
print('e4oof guard ok: the teacher ranks clicks in all 16 stores (row-aligned)')
