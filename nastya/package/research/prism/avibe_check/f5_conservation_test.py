import os
import time
from pathlib import Path
import numpy as np

t0 = time.time()


def log(m):
    print(f'[{time.time() - t0:5.1f}s] {m}', flush=True)


C3V = Path(os.environ['CUP3_DATA_DIR']) / 'val'
M_v = np.load(C3V / 'c_len.npy').astype(np.int64)
NF = len(M_v)
ts_f = np.load(C3V / 'ts.npy').astype(np.int64)
uid_f = np.load(C3V / 'user_id.npy').astype(np.int64)
ci = np.load(C3V / 'c_item.npy').astype(np.int64)
cf = np.load(C3V / 'c_f.npy').astype(np.float64)
y = (np.load(C3V / 'c_y.npy') > 0.5).astype(np.int8)
N = len(ci)
fid = np.repeat(np.arange(NF), M_v)
ts = ts_f[fid]
f5 = cf[:, 4]
log(f'rows={N:,} feeds={NF:,} ts range={ts.min()}..{ts.max()} (span {(ts.max() - ts.min()) / 3600:.1f}h)')


q62 = f5 * 62
print(
    f'f5*62 integer-ness: max|frac|={np.abs(q62 - np.round(q62)).max():.2e}; distinct={len(np.unique(np.round(q62)))}'
)
h = np.bincount(np.round(q62).astype(int), minlength=63)
print('f5 grid occupancy (share per level, first/mid/last):', np.round(h[[0, 1, 2, 30, 31, 60, 61]] / N * 100, 2))
print(
    f'uniformity: std of level shares (excl. 0) = {np.std(h[1:62] / N * 100):.3f}%  (uniform=1.613% each) -> f5 looks like a QUANTILE RANK'
)
fq = np.round(q62).astype(np.int16)


o = np.lexsort((ts, ci))
ci_s, ts_s, fq_s, y_s, fid_s = ci[o], ts[o], fq[o], y[o], fid[o]
same = ci_s[1:] == ci_s[:-1]
dt = ts_s[1:] - ts_s[:-1]
dq = (fq_s[1:] - fq_s[:-1]).astype(np.int32)
y_prev = y_s[:-1]
log(f'consecutive same-item pairs: {same.sum():,}')


for lo, hi in [
    (0, 0),
    (1, 60),
    (61, 600),
    (601, 3600),
    (3601, 6 * 3600),
    (6 * 3600 + 1, 24 * 3600),
    (24 * 3600 + 1, 10**9),
]:
    m = same & (dt >= lo) & (dt <= hi)
    if m.sum() == 0:
        continue
    print(
        f'  dt in [{lo:>6},{hi:>10}] s | pairs={m.sum():>8,} | P(f5 unchanged)={100 * (dq[m] == 0).mean():6.2f}% | P(up)={100 * (dq[m] > 0).mean():5.2f}% | P(down)={100 * (dq[m] < 0).mean():5.2f}% | E|dq|={np.abs(dq[m]).mean():.2f}'
    )


print('\n=== CONSERVATION OF CLICKS: P(click at earlier appearance k | dq between k and k+1) ===')
base = y_prev[same].mean()
print(f'  baseline P(y_k=1) over all pairs = {100 * base:.3f}%')
for name, m in [
    ('dq < 0', dq < 0),
    ('dq == 0', dq == 0),
    ('dq == +1', dq == 1),
    ('dq in +2..+4', (dq >= 2) & (dq <= 4)),
    ('dq >= +5', dq >= 5),
]:
    mm = same & m
    print(
        f'  {name:<14} | pairs={mm.sum():>8,} | P(y_k=1)={100 * y_prev[mm].mean():6.3f}% | lift={y_prev[mm].mean() / base:5.2f}x'
    )


uniq, inv, cnt = np.unique(ci_s, return_inverse=True, return_counts=True)
nc = cnt[inv][:-1]
print('\n  --- RARE items (nc_va in 2..4) ---')
mr = same & (nc >= 2) & (nc <= 4)
bR = y_prev[mr].mean()
print(f'  baseline = {100 * bR:.3f}% on {mr.sum():,} pairs')
for name, m in [('dq <= 0', dq <= 0), ('dq >= +1', dq >= 1), ('dq >= +3', dq >= 3)]:
    mm = mr & m
    print(
        f'  {name:<14} | pairs={mm.sum():>8,} | P(y_k=1)={100 * y_prev[mm].mean():6.3f}% | lift={y_prev[mm].mean() / bR:5.2f}x'
    )


mc = same & (y_prev == 1)
print(
    f'\n  RECALL: given click at k (pairs={mc.sum():,}): P(dq>0)={100 * (dq[mc] > 0).mean():.2f}% vs P(dq>0 | no click)={100 * (dq[same & (y_prev == 0)] > 0).mean():.2f}%'
)
for lo, hi in [(0, 3600), (3601, 6 * 3600), (6 * 3600 + 1, 10**9)]:
    a = mc & (dt >= lo) & (dt <= hi)
    b = same & (y_prev == 0) & (dt >= lo) & (dt <= hi)
    print(
        f'    dt in [{lo},{hi}]: P(up|click)={100 * (dq[a] > 0).mean():.2f}% (n={a.sum():,}) vs P(up|no click)={100 * (dq[b] > 0).mean():.2f}%'
    )


flag = np.zeros(N, dtype=bool)
idx_prev = o[:-1]
flag[idx_prev[same & (dq >= 1)]] = True
pos_feed = np.bincount(fid, weights=y, minlength=NF) > 0
nflag = np.bincount(fid, weights=flag, minlength=NF)
hit = np.bincount(fid, weights=flag & (y == 1), minlength=NF)
m = pos_feed
print(f'\n=== FEED-LEVEL UPPER BOUND (val feeds with >=1 click: {m.sum():,}) ===')
print(f'  mean #flagged per positive feed = {nflag[m].mean():.2f} (of mean M_v {M_v[m].mean():.1f})')
print(
    f'  P(feed has a flagged click) = {100 * (hit[m] > 0).mean():.2f}% | precision of flag inside pos feeds = {hit[m].sum() / max(nflag[m].sum(), 1) * 100:.2f}%'
)
print(f'  feeds where flagged set == exactly the clicked items: {((hit == nflag) & (nflag > 0) & m).sum():,}')
log('DONE')
