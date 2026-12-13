"""'Snapshot' version of the next-feed rule (val/test, kek). In val/test the history is refreshed rarely (about daily), so the NEXT feed
often carries the same history as feed f and the click of f only shows up in a later feed. Per user, feeds sorted by time are cut into
snapshot groups: consecutive feeds whose history contains no item absent from the previous feed's history. R = the first feed after f
whose history has new items relative to f's history ('refresh'); new(R) = items of R's history not in f's history.
Per candidate X of f:
  snap  - X in new(R)
  mult  - number of feeds of the user between f's snapshot start and R (same snapshot) that also had X as a candidate
  isnext- R is the next feed of f (the old rule)
Prints CTR by (isnext, mult), NDCG on top of v2_08 / v2_09 val scores, test counts by day. Saves ./tmp/cup2/xf/{p}_snap.npz.
usage: python explore27.py"""

import os
import numpy as np, polars as pl
from cupnp import ndcg_flat

D = './tmp/cup2/data'
O = './tmp/cup2/xf'
os.makedirs(O, exist_ok=True)


def snap(p):
    g = lambda n: np.load(f'{D}/{p}/{n}.npy')
    off, hoff, item, hitem, uid, ts = (
        g('c_off'),
        g('h_off'),
        g('c_item'),
        g('h_item'),
        g('user_id'),
        g('ts').astype(np.int64),
    )
    C = off[-1]
    fl = np.zeros(C, np.float32)
    mult = np.zeros(C, np.int16)
    isnext = np.zeros(C, bool)
    rgap = np.full(C, -1, np.int64)
    o = np.lexsort((np.arange(len(uid)), ts, uid))
    st = 0
    while st < len(o):
        en = st
        while en + 1 < len(o) and uid[o[en + 1]] == uid[o[st]]:
            en += 1
        fs = o[st : en + 1]
        if len(fs) > 1:
            H = [set(hitem[hoff[b] : hoff[b + 1]].tolist()) for b in fs]
            # snapshot start index for each position: walk back while the history brings nothing new vs the previous one
            sstart = np.zeros(len(fs), int)
            for j in range(1, len(fs)):
                sstart[j] = sstart[j - 1] if not (H[j] - H[j - 1]) else j
            for j, a in enumerate(fs[:-1]):
                r = next((k for k in range(j + 1, len(fs)) if ts[fs[k]] > ts[a] and (H[k] - H[j])), None)
                if r is None:
                    continue
                new = np.fromiter(H[r] - H[j], np.int64)
                ci = item[off[a] : off[a + 1]]
                m = np.isin(ci, new)
                if not m.any():
                    continue
                fl[off[a] : off[a + 1]] = m
                isnext[off[a] : off[a + 1]] = r == j + 1
                rgap[off[a] : off[a + 1]] = ts[fs[r]] - ts[a]
                # other feeds of the user in [snapshot start of f, R) that had the same candidate
                others = [fs[k] for k in range(sstart[j], r) if k != j]
                if others:
                    oc = np.concatenate([item[off[b] : off[b + 1]] for b in others])
                    u, c = np.unique(oc, return_counts=True)
                    pos = np.searchsorted(u, ci)
                    pos = np.minimum(pos, len(u) - 1)
                    mult[off[a] : off[a + 1]] = np.where(u[pos] == ci, c[pos], 0) * m
        st = en + 1
    return fl, mult, isnext, rgap


for p in ('val', 'test'):
    F, M, NX, RG = snap(p)
    np.savez(f'{O}/{p}_snap.npz', fl=F, mult=M, isnext=NX, rgap=RG)
    ts = np.load(f'{D}/{p}/ts.npy').astype(np.int64)
    off = np.load(f'{D}/{p}/c_off.npy')
    fe = np.repeat(np.arange(len(ts)), np.diff(off))
    day = (ts[fe] + 3 * 3600) // 86400
    f = F > 0
    print(
        f'[{p}] snap-flag {f.sum()} (R = next feed {(f & NX).sum()}, later {(f & ~NX).sum()}); by day of f:',
        dict(zip(*np.unique(day[f], return_counts=True))),
        flush=True,
    )
    if p == 'val':
        y = np.load(f'{D}/val/c_target.npy').astype(np.float32)
        for nm, s in (
            ('R=next', f & NX),
            ('R later', f & ~NX),
            ('R later, mult 0', f & ~NX & (M == 0)),
            ('R later, mult>0', f & ~NX & (M > 0)),
            ('R=next, mult 0', f & NX & (M == 0)),
            ('R=next, mult>0', f & NX & (M > 0)),
        ):
            print(f'   {nm:20s} n={s.sum():5d} CTR {y[s].mean() if s.any() else float("nan"):.3f}', flush=True)
        for lo, hi in ((0, 3600), (3600, 6 * 3600), (6 * 3600, 86400), (86400, 10**9)):
            s = f & ~NX & (RG >= lo) & (RG < hi)
            print(
                f'   R later, gap [{lo / 3600:.0f}h,{hi / 3600:.0f}h): n={s.sum()} CTR {y[s].mean() if s.any() else float("nan"):.3f}',
                flush=True,
            )
        dayf = (ts + 3 * 3600) // 86400
        early_f = dayf <= dayf.min() + 1
        for base in ('v2_08_groups', 'v2_09_xf'):
            v = pl.read_parquet(f'./tmp/cup2/sub/{base}.val.parquet')
            s = v['score'].to_numpy().astype(np.float32)
            top = s.max() - s.min() + 1
            b = ndcg_flat(s, y, off)
            for nm, add in (('snap all', f), ('snap mult0', f & (M == 0)), ('snap later only', f & ~NX)):
                nd = ndcg_flat(s + top * add.astype(np.float32), y, off)
                print(
                    f'   {base} {b.mean():.5f} + top*{nm:16s}: {nd.mean():.5f} ({nd.mean() - b.mean():+.5f}; early {nd[early_f].mean() - b[early_f].mean():+.5f} late {nd[~early_f].mean() - b[~early_f].mean():+.5f})',
                    flush=True,
                )
