from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def feed_ndcg(score: np.ndarray, target: np.ndarray, M: np.ndarray) -> np.ndarray:
    code = np.repeat(np.arange(len(M)), M)
    o = np.lexsort((target, -score, code))
    start = np.r_[0, np.cumsum(M)[:-1]]
    r = np.arange(len(score)) - start[code[o]]
    dcg = np.bincount(code[o], target[o] / np.log2(r + 2), minlength=len(M))
    npos = np.bincount(code, target, minlength=len(M)).astype(int)
    ideal = np.r_[0, np.cumsum(1 / np.log2(np.arange(int(M.max()) if len(M) else 1) + 2))]
    return np.where(npos > 0, dcg / np.where(npos > 0, ideal[npos], 1), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctl', required=True)
    ap.add_argument('--x', required=True)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    c, x = Path(a.ctl), Path(a.x)
    rc, rx = np.load(c / 'hold_rows.npz'), np.load(x / 'hold_rows.npz')
    for k in ('feed_id', 'item_id', 'target', 'M'):
        if k in rc.files:
            assert np.array_equal(rc[k], rx[k]), f'hold-out rows differ ({k}): not the same stores / --holdout'
    t, M = rc['target'].astype(float), rc['M'].astype(np.int64)
    s0, s1 = np.load(c / 'hold_natural.npy').astype(np.float64), np.load(x / 'hold_natural.npy').astype(np.float64)
    assert len(s0) == len(s1) == len(t) == int(M.sum())
    n0, n1 = feed_ndcg(s0, t, M), feed_ndcg(s1, t, M)
    ok = np.isfinite(n0)
    d = (n1 - n0)[ok]
    user = rc['user_id'].astype(np.int64)[ok] if 'user_id' in rc.files else np.arange(ok.sum())
    feed = rc['feed'].astype(np.int64)[ok] if 'feed' in rc.files else np.arange(ok.sum())
    ukey = np.where(user > 0, user, -feed - 1)
    res = {
        'hold_ctl': float(np.nanmean(n0)),
        'hold_x': float(np.nanmean(n1)),
        'hold_diff': float(d.mean()),
        'hold_se': float(d.std() / np.sqrt(len(d))),
    }
    halves = []
    for s in range(3):
        uu = np.unique(ukey)
        side = dict(zip(uu.tolist(), (np.random.default_rng(100 + s).random(len(uu)) < 0.5).tolist()))
        h = np.array([side[u] for u in ukey.tolist()])
        halves += [float(d[h].mean()), float(d[~h].mean())]
    res['hold_halves'] = halves
    if 'ts' in rc.files:
        day = (rc['ts'].astype(np.int64)[ok] + 10800) // 86400
        early = day <= np.median(day)
        res['hold_early_late'] = [float(d[early].mean()), float(d[~early].mean())]
    js0, js1 = json.loads((c / 'scores.json').read_text()), json.loads((x / 'scores.json').read_text())
    for k in ('val_fresh', 'val_k4', 'val_k7'):
        if k in js0 and k in js1:
            res[k] = [js0[k], js1[k], js1[k] - js0[k]]
    print(
        f'hold-out ({len(d)} feeds with a click): ctl {res["hold_ctl"]:.5f}  x {res["hold_x"]:.5f}  x - ctl {res["hold_diff"]:+.5f} +- {res["hold_se"]:.5f}  '
        f'halves > 0: {sum(h > 0 for h in halves)}/6'
        + (
            f'  early / late days {res["hold_early_late"][0]:+.5f} / {res["hold_early_late"][1]:+.5f}'
            if 'hold_early_late' in res
            else ''
        )
    )
    for k in ('val_fresh', 'val_k4', 'val_k7'):
        if k in res:
            print(f'{k}: ctl {res[k][0]:.5f}  x {res[k][1]:.5f}  x - ctl {res[k][2]:+.5f}')
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
