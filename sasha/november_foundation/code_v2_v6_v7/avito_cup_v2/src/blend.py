"""Blend runs: per-feed z-score of each model's scores, non-negative weights fitted on val OOF.

val_oof.npy of a run: late-day part predicted by the model fine-tuned on the early day, early-day part by the model
fine-tuned on the late day. test_ft.npy: model fine-tuned on all val.
"""

import os, sys, json, argparse, hashlib
import numpy as np

try:
    from cup import load_part, ndcg_flat
except ImportError:  # machine without torch
    from cupnp import load_part, ndcg_flat


def znorm(s, off):
    n = len(off) - 1
    M = np.diff(off)
    fid = np.repeat(np.arange(n), M)
    s = s.astype(np.float64)
    mu = np.bincount(fid, s, n) / M
    var = np.bincount(fid, s * s, n) / M - mu**2
    return ((s - mu[fid]) / np.sqrt(np.maximum(var, 1e-12))[fid]).astype(np.float32)


def fit(X, y, off, mask, w0=None, rounds=3, grid=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)):
    k = X.shape[1]
    w = np.ones(k) if w0 is None else w0.copy()
    f = lambda w: ndcg_flat(X @ w.astype(np.float32), y, off)[mask].mean()
    best = f(w)
    for r in range(rounds):
        for j in range(k):
            for g in grid:
                w2 = w.copy()
                w2[j] = g
                if w2.sum() == 0:
                    continue
                v = f(w2)
                if v > best + 1e-6:
                    best, w = v, w2
    return w / w.sum(), best


def caruana(X, y, off, mask, iters=30):
    """greedy ensemble selection with replacement (robust non-negative weights)"""
    k = X.shape[1]
    cnt = np.zeros(k)
    acc = np.zeros(X.shape[0], np.float32)
    best_hist = []
    for it in range(iters):
        vals = [ndcg_flat(acc + X[:, j], y, off)[mask].mean() for j in range(k)]
        j = int(np.argmax(vals))
        cnt[j] += 1
        acc += X[:, j]
        best_hist.append(vals[j])
    return cnt / cnt.sum(), best_hist[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--root', default='./tmp/cup2/data')
    ap.add_argument('--runs_dir', default='./tmp/cup2/runs')
    ap.add_argument('--out', default='')
    ap.add_argument(
        '--sample',
        default=os.path.join(os.path.expanduser(os.environ.get('AVITO_RAW', '.')), 'sample_submission.parquet'),
    )
    ap.add_argument('--equal', action='store_true')
    ap.add_argument('--caruana', action='store_true')
    ap.add_argument('--val_out', default='', help='also write blended val scores (feed_id, item_id, score, target)')
    ap.add_argument(
        '--zs', action='store_true', help='use zero-shot predictions (val_zs/test_zs) instead of fine-tuned ones'
    )
    a = ap.parse_args()
    val = load_part(a.root, 'val')
    test = load_part(a.root, 'test')
    off = val['c_off']
    y = np.asarray(val['c_target'])
    day = (val['ts'].astype(np.int64) + 3 * 3600) // 86400
    early = day <= day.min() + 1
    late = ~early

    # per-run choice: "name" -> zero-shot preds if --zs else fine-tuned; "name:ft" -> fine-tuned (val_oof/test_ft); "name:zs" -> zero-shot
    def files(r):
        nm, _, kind = r.partition(':')
        kind = kind or ('zs' if a.zs else 'ft')
        return nm, (('val_zs.npy', 'test_zs.npy') if kind == 'zs' else ('val_oof.npy', 'test_ft.npy'))

    X = np.stack([znorm(np.load(f'{a.runs_dir}/{files(r)[0]}/{files(r)[1][0]}'), off) for r in a.runs], 1)
    print(f'{"run":28s} early    late     all')
    for j, r in enumerate(a.runs):
        nd = ndcg_flat(X[:, j], y, off)
        print(f'{r:28s} {nd[early].mean():.5f}  {nd[late].mean():.5f}  {nd.mean():.5f}')
    C = np.atleast_2d(np.corrcoef(X.T))
    print('corr of z-scores:\n' + '\n'.join(' '.join(f'{c:.3f}' for c in row) for row in C))
    weq = np.ones(len(a.runs)) / len(a.runs)
    nd = ndcg_flat(X @ weq.astype(np.float32), y, off)
    print(f'{"EQUAL":28s} {nd[early].mean():.5f}  {nd[late].mean():.5f}  {nd.mean():.5f}')
    if a.equal:
        w = weq
    else:
        fit_ = (lambda X, y, off, m: caruana(X, y, off, m)) if a.caruana else fit
        wE, bE = fit_(X, y, off, early)
        ndE = ndcg_flat(X @ wE.astype(np.float32), y, off)
        wL, bL = fit_(X, y, off, late)
        ndL = ndcg_flat(X @ wL.astype(np.float32), y, off)
        print('fit on early', np.round(wE, 3), f'-> early {ndE[early].mean():.5f} late(honest) {ndE[late].mean():.5f}')
        print('fit on late ', np.round(wL, 3), f'-> late {ndL[late].mean():.5f} early(honest) {ndL[early].mean():.5f}')
        w, b = fit_(X, y, off, np.ones(len(early), bool))
        nd = ndcg_flat(X @ w.astype(np.float32), y, off)
        print(
            'fit on all  ',
            np.round(w, 3),
            f'-> early {nd[early].mean():.5f} late {nd[late].mean():.5f} all {nd.mean():.5f}',
        )
    if not a.out:
        return
    import polars as pl

    if a.val_out:
        vfid = np.repeat(val['feed_id'], np.diff(off))
        pl.DataFrame(
            {
                'feed_id': vfid,
                'item_id': np.load(f'{a.root}/val/c_item.npy'),
                'score': (X @ w.astype(np.float32)).astype(np.float32),
                'target': y,
            }
        ).write_parquet(a.val_out, compression='zstd')
        print('WROTE val scores', a.val_out)
    toff = test['c_off']
    T = np.stack([znorm(np.load(f'{a.runs_dir}/{files(r)[0]}/{files(r)[1][1]}'), toff) for r in a.runs], 1)
    sc = (T @ w.astype(np.float32)).astype(np.float32)
    assert np.isfinite(sc).all()
    fid = np.repeat(test['feed_id'], np.diff(toff))
    mine = pl.DataFrame({'feed_id': fid, 'item_id': np.load(f'{a.root}/test/c_item.npy'), 'score': sc})
    mine = mine.with_columns(k=pl.int_range(pl.len()).over(['feed_id', 'item_id']))
    samp = pl.read_parquet(a.sample)
    samp = samp.drop('score').with_columns(k=pl.int_range(pl.len()).over(['feed_id', 'item_id']))
    sub = samp.join(mine, on=['feed_id', 'item_id', 'k'], how='left').drop('k')
    assert len(sub) == len(samp) == len(mine), (len(sub), len(samp), len(mine))
    assert sub['score'].null_count() == 0
    sub = sub.with_columns(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sub.write_parquet(a.out, compression='zstd')
    md5 = hashlib.md5(open(a.out, 'rb').read()).hexdigest()
    json.dump(
        {'runs': a.runs, 'weights': [float(x) for x in w], 'md5': md5, 'rows': len(sub)}, open(a.out + '.json', 'w')
    )
    print('WROTE', a.out, md5, len(sub))


if __name__ == '__main__':
    main()
