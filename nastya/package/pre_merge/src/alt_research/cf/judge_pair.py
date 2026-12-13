from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def feed_ndcg(score: np.ndarray, tgt: np.ndarray, fid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """rows grouped by consecutive feed_id -> (ndcg per feed, length per feed, first row of each feed)"""
    cut = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]])
    n = np.diff(np.r_[cut, len(fid)])
    out = np.ones(len(cut))
    disc = 1.0 / np.log2(np.arange(2, int(n.max()) + 2))
    for j, (a, m) in enumerate(zip(cut, n)):
        y = tgt[a : a + m]
        k = int(y.sum())
        if k:
            o = np.argsort(-score[a : a + m], kind='stable')
            out[j] = (y[o] * disc[:m]).sum() / disc[:k].sum()
    return out, n, cut


def compare(a: np.ndarray, b: np.ndarray, tgt: np.ndarray, fid: np.ndarray, keep: np.ndarray | None = None) -> dict:
    na, n, cut = feed_ndcg(a, tgt, fid)
    nb, _, _ = feed_ndcg(b, tgt, fid)
    sel = np.ones(len(cut), bool) if keep is None else keep
    d = (na - nb)[sel]
    res = dict(
        feeds=int(sel.sum()),
        arm=float(na[sel].mean()),
        twin=float(nb[sel].mean()),
        diff=float(d.mean()),
        se=float(d.std(ddof=1) / np.sqrt(max(len(d), 2))),
        better=float((d > 0).mean()),
        worse=float((d < 0).mean()),
    )
    for lo, hi in ((0, 40), (40, 120), (120, 10**6)):
        s = (n[sel] >= lo) & (n[sel] < hi)
        res[f'diff_M{lo}_{hi if hi < 10**6 else "inf"}'] = float(d[s].mean()) if s.any() else float('nan')
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arm')
    ap.add_argument('twin')
    ap.add_argument(
        '--twin-hold', default='', help="folder with the twin's hold_natural.npy / hold_rows.npz (default: TWIN_DIR)"
    )
    ap.add_argument('--rows-val', default='', help='rows_val.npz (feed_id, item_id of every val row in store order)')
    ap.add_argument(
        '--val-cand', default='', help="the val store's cand.npz (labels 'tgt') and feeds.npz next to it (scored feeds)"
    )
    a = ap.parse_args()
    arm, twin = Path(a.arm), Path(a.twin)
    th = Path(a.twin_hold) if a.twin_hold else twin
    out = {}
    if (arm / 'hold_natural.npy').exists() and (th / 'hold_natural.npy').exists():
        ra, rt = np.load(arm / 'hold_rows.npz'), np.load(th / 'hold_rows.npz')
        assert np.array_equal(ra['feed_id'], rt['feed_id']) and np.array_equal(ra['item_id'], rt['item_id']), (
            'hold-out rows differ'
        )
        out['hold'] = compare(
            np.load(arm / 'hold_natural.npy'),
            np.load(th / 'hold_natural.npy'),
            ra['target'].astype(np.float64),
            ra['feed_id'].astype(np.int64),
        )
    if a.rows_val and a.val_cand:
        rows = np.load(a.rows_val)
        fid = rows['feed_id'].astype(np.int64)
        tgt = np.load(a.val_cand)['tgt'].astype(np.float64)
        f = np.load(Path(a.val_cand).with_name('feeds.npz'))
        uid, ts, ff = f['user_id'].astype(np.int64), f['ts'].astype(np.int64), f['feed_id'].astype(np.int64)
        o = np.lexsort((ts, uid))
        last = np.zeros(len(uid), bool)
        last[o[np.r_[uid[o][1:] != uid[o][:-1], True]]] = True
        scored = set(ff[last | (uid == 0)].tolist())
        cut = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]])
        keep = np.array([x in scored for x in fid[cut]])
        for r in ('fresh', 'k4', 'k7'):
            pa, pt = arm / f'val_{r}.npy', twin / f'val_{r}.npy'
            if pa.exists() and pt.exists():
                out[f'val_{r}'] = compare(np.load(pa), np.load(pt), tgt, fid, keep)
    for k, v in out.items():
        print(
            f'{k:10s} feeds {v["feeds"]:6d}  arm {v["arm"]:.5f}  twin {v["twin"]:.5f}  diff {v["diff"]:+.5f} +- {v["se"]:.5f}  '
            f'better {v["better"]:.3f} worse {v["worse"]:.3f}  by M: '
            + ' '.join(f'{kk[5:]} {vv:+.5f}' for kk, vv in v.items() if kk.startswith('diff_M'))
        )
    (arm / 'pair_vs_twin.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
