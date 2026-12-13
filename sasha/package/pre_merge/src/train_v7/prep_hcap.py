# Histories in one configuration.
# The history is "the last N_k events of every type k, merged by time, at most 256".  In val / test the ceilings are the same for every feed
# (type 1: 100 + a short tail, type 4: 100 + tail, types 6, 8, 10: 40 + tail); in train every second request was served with larger ceilings
# (type 1 and 4: 200, types 6, 8, 10: 60) - the same user gets one or the other from request to request (x98..x103).
# This script rewrites the TRAIN histories of the second kind to the val / test kind: where the count of type k exceeds what val / test ever show
# (THR), only the newest n events of that type stay, n drawn from the val / test counts at the ceiling (histories go from new to old).
# val / test stay as they are.  Output: a data directory with new train h_off / h_item / h_eidx / h_cat / h_et / h_es and links to everything else.
# Usage: python prep_hcap.py <src_data_dir> <dst_data_dir>
import numpy as np, sys, os, time

SRC, DST = sys.argv[1], sys.argv[2]
BASE = {1: 100, 4: 100, 6: 40, 8: 40, 10: 40}
THR = {1: 115, 4: 122, 6: 45, 8: 45, 10: 45}
rng = np.random.default_rng(0)
CH = 50_000_000


def type_counts(part):
    hof = np.load(f'{SRC}/{part}/h_off.npy')
    H = np.diff(hof)
    F = len(H)
    et = np.load(f'{SRC}/{part}/h_et.npy', mmap_mode='r')
    C = np.zeros((F, 11), np.int32)
    for c in range(0, int(hof[-1]), CH):
        e = np.asarray(et[c : c + CH]).astype(np.int64)
        fi = np.searchsorted(hof, np.arange(c, c + len(e)), 'right') - 1
        np.add.at(C, (fi, np.minimum(e, 10)), 1)
    return hof, H, C


pool = {k: [] for k in BASE}
for part in ['val', 'test']:
    _, _, C = type_counts(part)
    for k in BASE:
        pool[k].append(C[:, k][(C[:, k] >= BASE[k]) & (C[:, k] <= THR[k])])
pool = {k: np.concatenate(v) for k, v in pool.items()}
print(
    'ceilings seen in val / test:',
    {k: (int(v.min()), float(np.median(v)), int(v.max()), len(v)) for k, v in pool.items()},
    flush=True,
)
for part in ['val', 'test']:
    os.makedirs(DST, exist_ok=True)
    if not os.path.exists(f'{DST}/{part}'):
        os.symlink(os.path.realpath(f'{SRC}/{part}'), f'{DST}/{part}')
t0 = time.time()
part = 'train'
s = f'{SRC}/{part}'
d = f'{DST}/{part}'
os.makedirs(d, exist_ok=True)
hof, H, C = type_counts(part)
F = len(H)
N = int(hof[-1])
et = np.load(f'{s}/h_et.npy', mmap_mode='r')
cap = {}
for k in BASE:
    over = C[:, k] > THR[k]
    ck = np.full(F, 1 << 20, np.int32)
    ck[over] = rng.choice(pool[k], int(over.sum()))
    cap[k] = ck
    print(f'type {k}: train histories above the val / test ceiling {over.mean():.4f}', flush=True)
keep = np.ones(N, bool)
f0 = 0
while f0 < F:
    f1 = min(int(np.searchsorted(hof, hof[f0] + CH, 'right')) - 1, F)
    f1 = max(f1, f0 + 1)
    a, b = int(hof[f0]), int(hof[f1])
    e = np.asarray(et[a:b])
    starts = (hof[f0:f1] - a).astype(np.int64)
    fi = np.repeat(np.arange(f1 - f0, dtype=np.int32), H[f0:f1])
    for k in BASE:
        m = e == k
        cs = np.cumsum(m, dtype=np.int32)
        base = np.concatenate([[0], cs])[starts]
        keep[a:b] &= ~(m & ((cs - base[fi]) > cap[k][f0:f1][fi]))
    f0 = f1
fi = np.repeat(np.arange(F, dtype=np.int32), H)
newH = np.bincount(fi[keep], minlength=F).astype(np.int64)
noff = np.zeros(F + 1, np.int64)
np.cumsum(newH, out=noff[1:])
np.save(f'{d}/h_off.npy', noff)
for k in ['h_item', 'h_eidx', 'h_cat', 'h_et', 'h_es']:
    x = np.load(f'{s}/{k}.npy', mmap_mode='r')
    out = np.lib.format.open_memmap(f'{d}/{k}.npy', mode='w+', dtype=x.dtype, shape=(int(noff[-1]),))
    pos = 0
    for c in range(0, N, CH):
        v = np.asarray(x[c : c + CH])[keep[c : c + CH]]
        out[pos : pos + len(v)] = v
        pos += len(v)
    out.flush()
    del out
for fn in os.listdir(s):
    if not os.path.exists(f'{d}/{fn}'):
        os.symlink(os.path.realpath(f'{s}/{fn}'), f'{d}/{fn}')
print(
    f'{part}: events {N} -> {int(noff[-1])} ({1 - noff[-1] / N:.4f} dropped); feeds changed {float((newH != H).mean()):.4f}; mean length {H.mean():.1f} -> {newH.mean():.1f}; '
    f'full histories {float((H == 256).mean()):.3f} -> {float((newH == 256).mean()):.3f}; {time.time() - t0:.0f}s',
    flush=True,
)
