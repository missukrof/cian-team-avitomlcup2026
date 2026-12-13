import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

REG = ('fresh', 'k4', 'k7')
SUF = {'fresh': 'val', 'k4': 'val_k4', 'k7': 'val_k7'}


def feed_codes(fid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """rows are contiguous per feed: code per row, start and length per feed"""
    new = np.r_[True, fid[1:] != fid[:-1]]
    code = np.cumsum(new) - 1
    start = np.flatnonzero(new)
    return code, start, np.diff(np.r_[start, len(fid)])


def zfeed(x: np.ndarray, code: np.ndarray, n: np.ndarray) -> np.ndarray:
    mu = np.bincount(code, x) / n
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2) / n, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1.0)


def pct(x: np.ndarray, code: np.ndarray, start: np.ndarray, n: np.ndarray) -> np.ndarray:
    o = np.lexsort((x, code))
    r = np.empty(len(x))
    r[o] = np.arange(len(x)) - start[code[o]]
    return r / np.maximum(n[code] - 1, 1)


def ndcg_feeds(score, y, code, start, n, feeds):
    o = np.lexsort((-score, code))
    rank = np.empty(len(score), np.int64)
    rank[o] = np.arange(len(score)) - start[code[o]]
    dcg = np.bincount(code, y / np.log2(rank + 2), minlength=len(n))
    k = np.bincount(code, y, minlength=len(n)).astype(int)
    cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(int(n.max())) + 2))]
    v = np.where(k > 0, dcg / np.maximum(cs[k], 1e-12), 1.0)
    return float(v[feeds].mean())


def keys(path: Path):
    z = np.load(path)
    return z['feed_id'].astype(np.int64), z['item_id'].astype(np.int64)


def align(df: pl.DataFrame, fid: np.ndarray, iid: np.ndarray, cols: list) -> np.ndarray:
    k = pl.DataFrame({'feed_id': fid, 'item_id': iid}).with_row_index('_r')
    j = k.join(
        df.with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)),
        on=['feed_id', 'item_id'],
        how='left',
    ).sort('_r')
    assert j.height == len(fid) and all(j[c].null_count() == 0 for c in cols), 'keys do not match'
    return np.column_stack([j[c].to_numpy().astype(np.float64) for c in cols])


def main():
    ap = argparse.ArgumentParser()
    for k in ('--feats', '--run', '--alt10', '--data', '--out', '--name'):
        ap.add_argument(k, required=True)
    ap.add_argument('--members', default='t1,t2')
    ap.add_argument('--variant', choices=['full', 'indep'], required=True)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--seed', type=int, default=2027)
    ap.add_argument('--max-rounds', type=int, default=3000)
    ap.add_argument(
        '--init',
        choices=['none', 'alt10', 'ln'],
        default='none',
        help='trees learn a correction on top of c * z(init); c picked per fold on the early-stop users',
    )
    a = ap.parse_args()
    feats, run, out = Path(a.feats), Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = json.loads((feats / 'names.json').read_text())
    members = [m for m in a.members.split(',') if m]
    P = {}
    for part in ('val', 'test'):
        fid, iid = keys(feats / f'rows_{part}.npz')
        f2, i2 = keys(run / f'rows_{part}.npz')
        assert np.array_equal(fid, f2) and np.array_equal(iid, i2), f'{part}: the dump and the member rows differ'
        code, start, n = feed_codes(fid)
        P[part] = dict(fid=fid, iid=iid, code=code, start=start, n=n)

    imp = pl.concat(
        [
            pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'target'])
            for f in sorted((Path(a.data) / 'val' / 'impressions').glob('*.parquet'))
        ]
    )
    lab = imp.select('feed_id', 'item_id', 'target').explode('item_id', 'target')
    V = P['val']
    y = align(lab.with_columns(pl.col('target').cast(pl.Float64)), V['fid'], V['iid'], ['target'])[:, 0]
    fe = imp.select(
        pl.col('feed_id').cast(pl.Int64), pl.col('user_id').cast(pl.Int64), pl.col('timestamp').cast(pl.Int64)
    )
    ffid = V['fid'][V['start']]
    fe = pl.DataFrame({'feed_id': ffid}).join(fe, on='feed_id', how='left')
    uid, ts = fe['user_id'].to_numpy(), fe['timestamp'].to_numpy()
    o = np.lexsort((ts, uid))
    last = np.zeros(len(uid), bool)
    last[o[np.r_[uid[o][1:] != uid[o][:-1], True]]] = True
    scored = np.flatnonzero(last | (uid == 0))
    grp = np.where(uid == 0, -ffid, uid)
    ug = np.unique(grp)
    fold = dict(zip(ug.tolist(), np.random.default_rng(a.seed).integers(0, a.folds, len(ug)).tolist()))
    fold = np.array([fold[g] for g in grp.tolist()])
    inner = dict(zip(ug.tolist(), (np.random.default_rng(a.seed + 1).random(len(ug)) < 0.15).tolist()))
    inner = np.array([inner[g] for g in grp.tolist()])
    has = np.bincount(V['code'], y, minlength=len(V['n'])) > 0

    def ln_pool(part, reg):
        Q = P[part]
        zs = [
            zfeed(
                np.load(run / m / ('test.npy' if part == 'test' else f'val_{reg}.npy')).astype(np.float64),
                Q['code'],
                Q['n'],
            )
            for m in members
        ]
        return zfeed(np.mean(zs, 0), Q['code'], Q['n'])

    def alt10_parts(part, reg):
        Q = P[part]
        cols = [f'{c}_{"test" if part == "test" else reg}' for c in ('b96', 'lay', 'e10j', 'e11j')]
        df = pl.read_parquet(Path(a.alt10) / f'alt10_parts_{part}.parquet')
        b96, lay, e10j, e11j = align(df, Q['fid'], Q['iid'], cols).T
        b96, e10j, e11j = (zfeed(x, Q['code'], Q['n']) for x in (b96, e10j, e11j))
        lay = np.maximum(lay, 0)
        alt = b96 + 0.3 * lay + 0.05 * e10j + 0.2 * (Q['n'][Q['code']] > 120) * e11j
        return [b96, lay, e10j, e11j, zfeed(alt, Q['code'], Q['n']), pct(alt, Q['code'], Q['start'], Q['n'])], alt

    def inputs(part, reg):
        Q = P[part]
        X = np.load(feats / f'X_{part}_{reg if part == "val" else "fresh"}.npy', mmap_mode='r')
        lp = ln_pool(part, reg)
        extra = [lp, pct(lp, Q['code'], Q['start'], Q['n']), Q['n'][Q['code']].astype(np.float64)]
        enames = ['ln_z', 'ln_pct', 'M']
        alt = None
        if a.variant == 'full':
            cols, alt = alt10_parts(part, reg)
            extra += cols
            enames += ['b96_z', 'f5_layer', 'e10j_z', 'e11j_z', 'alt10_z', 'alt10_pct']
        return np.hstack([np.asarray(X, np.float32), np.column_stack(extra).astype(np.float32)]), names + enames, alt

    Xv = {r: inputs('val', r) for r in REG}
    Xt, fn, alt_t = inputs('test', 'fresh')
    fn = Xv['fresh'][1]
    params = dict(
        objective='lambdarank',
        metric='ndcg',
        eval_at=[1000],
        lambdarank_truncation_level=400,
        learning_rate=0.03 if a.init == 'none' else 0.02,
        num_leaves=63 if a.init == 'none' else 15,
        min_data_in_leaf=200 if a.init == 'none' else 400,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=1.0,
        num_threads=a.threads,
        verbose=-1,
        seed=a.seed,
        deterministic=True,
        force_row_wise=True,
    )

    def rows_of(feeds):
        Q = V
        return np.concatenate([np.arange(Q['start'][f], Q['start'][f] + Q['n'][f]) for f in feeds])

    oof = {r: np.zeros(len(y)) for r in REG}
    test = np.zeros(len(P['test']['fid']))
    imp_gain = np.zeros(len(fn))
    rounds = []
    col = {'alt10': 'alt10_z', 'ln': 'ln_z'}.get(a.init)
    base = {r: (Xv[r][0][:, fn.index(col)].astype(np.float64) if col else np.zeros(len(y))) for r in REG}
    base_t = Xt[:, fn.index(col)].astype(np.float64) if col else np.zeros(len(Xt))
    cs = []
    for k in range(a.folds):
        trf = np.flatnonzero((fold != k) & has & ~inner)
        esf = np.flatnonzero((fold != k) & has & inner)
        hof = np.flatnonzero(fold == k)
        rt, re_, rh = rows_of(trf), rows_of(esf), rows_of(hof)
        X0 = Xv['fresh'][0]
        best = None
        for c in (1.0, 2.0, 4.0) if col else (0.0,):
            dtr = lgb.Dataset(
                X0[rt], y[rt], group=V['n'][trf], feature_name=fn, init_score=c * base['fresh'][rt], free_raw_data=False
            )
            des = lgb.Dataset(X0[re_], y[re_], group=V['n'][esf], init_score=c * base['fresh'][re_], reference=dtr)
            bst = lgb.train(
                params, dtr, a.max_rounds, valid_sets=[des], callbacks=[lgb.early_stopping(150, verbose=False)]
            )
            sc = bst.best_score['valid_0']['ndcg@1000']
            print(f'fold {k}: c {c} early-stop ndcg {sc:.5f} round {bst.best_iteration}', flush=True)
            if best is None or sc > best[0]:
                best = (sc, c, bst)
        _, c, bst = best
        cs.append(c)
        rounds.append(bst.best_iteration)
        imp_gain += bst.feature_importance('gain', iteration=bst.best_iteration)
        for r in REG:
            oof[r][rh] = c * base[r][rh] + bst.predict(Xv[r][0][rh], num_iteration=bst.best_iteration)
        test += (c * base_t + bst.predict(Xt, num_iteration=bst.best_iteration)) / a.folds
        print(
            f'fold {k}: train feeds {len(trf)}, early-stop feeds {len(esf)}, held feeds {len(hof)}, c {c}, best round {bst.best_iteration}',
            flush=True,
        )
    rep = dict(variant=a.variant, init=a.init, members=members, rounds=rounds, c=cs if col else None)
    for r in REG:
        rep[f'oof_{r}'] = ndcg_feeds(oof[r], y, V['code'], V['start'], V['n'], scored)
        rep[f'ln_pool_{r}'] = ndcg_feeds(
            Xv[r][0][:, fn.index('ln_z')].astype(np.float64), y, V['code'], V['start'], V['n'], scored
        )
        if a.variant == 'full':
            rep[f'alt10_{r}'] = ndcg_feeds(
                Xv[r][0][:, fn.index('alt10_z')].astype(np.float64), y, V['code'], V['start'], V['n'], scored
            )
    top = np.argsort(-imp_gain)[:25]
    rep['importance_top25'] = [(fn[i], round(float(imp_gain[i] / imp_gain.sum()), 4)) for i in top]
    print(json.dumps(rep, indent=1), flush=True)
    (out / f'{a.name}_report.json').write_text(json.dumps(rep, indent=1))
    for suf, s, Q in [(SUF[r], oof[r], V) for r in REG] + [('test', test, P['test'])]:
        d = pl.DataFrame({'feed_id': Q['fid'], 'item_id': Q['iid'], 'score': s.astype(np.float32)})
        assert d['score'].is_finite().all()
        d.write_parquet(out / f'{a.name}_{suf}.parquet', compression='zstd')
    print('written', out, flush=True)


if __name__ == '__main__':
    main()
