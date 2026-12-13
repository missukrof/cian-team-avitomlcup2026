# Nearest users by the organisers' user embedding (uemb, 128-d int8, cosine): for every feed of <part> the top-K TRAIN feeds
# (other users only; for train queries only feeds of strictly earlier MSK days). Output ./tmp/cup7/uknn/{part}_nb.npy (int32 train feed idx,
# -1 = none) and {part}_sim.npy (float16).   Usage: python uknn.py <part> [K] [feed_lo feed_hi]
import numpy as np, torch, sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

part = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 200
OUT = './tmp/cup7/uknn'
os.makedirs(OUT, exist_ok=True)
dev = torch.device('cuda')
t0 = time.time()
tr = load('train', ['uemb', 'user_id', 'ts'])
q = load(part, ['uemb', 'user_id', 'ts'])


def prep(e):
    x = torch.from_numpy(np.asarray(e)).to(dev).float()
    return torch.nn.functional.normalize(x, dim=-1).half()


Bm = prep(tr['uemb'])
Bu = torch.from_numpy(np.asarray(tr['user_id']).astype(np.int64)).to(dev)
bday = (np.asarray(tr['ts']).astype(np.int64) + 3 * 3600) // 86400
d0 = bday.min()
Bd = torch.from_numpy(bday - d0).to(dev)
Q = prep(q['uemb'])
Qu = torch.from_numpy(np.asarray(q['user_id']).astype(np.int64)).to(dev)
Qd = torch.from_numpy((np.asarray(q['ts']).astype(np.int64) + 3 * 3600) // 86400 - d0).to(dev)
F = Q.shape[0]
NB = Bm.shape[0]
lo = int(sys.argv[3]) if len(sys.argv) > 4 else 0
hi = int(sys.argv[4]) if len(sys.argv) > 4 else F
nb = np.full((hi - lo, K), -1, np.int32)
sm = np.zeros((hi - lo, K), np.float16)
QC = 1024
BC = 400_000
causal = part == 'train'
for a in range(lo, hi, QC):
    b = min(a + QC, hi)
    qv = Q[a:b]
    best_s = torch.full((b - a, K), -2.0, device=dev)
    best_i = torch.full((b - a, K), -1, device=dev, dtype=torch.long)
    for c in range(0, NB, BC):
        e = min(c + BC, NB)
        S = (qv @ Bm[c:e].T).float()
        bad = (Qu[a:b, None] == Bu[None, c:e]) & (Qu[a:b, None] > 0)
        if causal:
            bad = bad | (Bd[None, c:e] >= Qd[a:b, None])
        S = S.masked_fill(bad, -2.0)
        ts_, ti_ = S.topk(min(K, e - c), 1)
        cs = torch.cat([best_s, ts_], 1)
        ci = torch.cat([best_i, ti_ + c], 1)
        best_s, o = cs.topk(K, 1)
        best_i = ci.gather(1, o)
    best_i = torch.where(best_s > -1.5, best_i, torch.full_like(best_i, -1))
    nb[a - lo : b - lo] = best_i.cpu().numpy()
    sm[a - lo : b - lo] = best_s.clamp(min=0).cpu().numpy()
    if (a // QC) % 20 == 0:
        print(f'  {a}/{hi} {time.time() - t0:.0f}s', flush=True)
tag = part if (lo == 0 and hi == F) else f'{part}_{lo}_{hi}'
np.save(f'{OUT}/{tag}_nb.npy', nb)
np.save(f'{OUT}/{tag}_sim.npy', sm)
print(
    part,
    'done',
    nb.shape,
    'mean top-1 sim',
    float(sm[:, 0].astype(np.float32).mean()),
    'mean K-th sim',
    float(sm[:, -1].astype(np.float32).mean()),
    round(time.time() - t0, 1),
    flush=True,
)
