"""sameuser: итоговое правило + мягкий сигнал, один код для проверки на val (OOF LightGBM) и для применения к сабмиту test.

1) LINK-правило (жёсткое, наверх): кандидат X ленты A есть в истории более поздней (timestamp строго больше) ленты B «того же человека»,
   X нет в истории A. «Тот же человек» = одинаковый user_id > 0 (как cup/leak_sub.py) ИЛИ c(A,B) >= 20, где c — число общих различных
   item_id в историях A и B (связка по истории; точность по user_id без меток: c>=40 — 99.5% тот же user_id, 20–39 — 47%).
2) CF-LATER (мягкий, +w·f): X есть в истории более поздней ленты B ДРУГОГО человека, похожего на A: B среди 20 ближайших к A по cos
   user_embedding (или A среди ближайших к B) и/или c(A,B) >= 1. f = max_B 10·(cos−0.6)+ + max_B log1p(c). Только строки вне LINK.
   Ранние ленты (B раньше A) сигнала не дают — сигнал направлен во времени.
Скор: z-норма исходного скора внутри ленты + w·f + 1e4·LINK; порядок внутри поднятых — по исходному скору.

val:  python sameuser_sub.py val                      — CV веса w по фолдам feed_id % 5 на z(OOF LightGBM), приросты с ДИ
test: python sameuser_sub.py test --sub S.parquet --out O.parquet --w 0.1   — применение к сабмиту (feed_id, item_id, score)
"""

import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np, polars as pl

RAW = Path(os.environ.get('AVITO_RAW', str(Path.home() / 'shared/sasha/avito_cup/data/competition')))
XF = Path(os.environ.get('AVITO_XFER', str(Path.home() / 'shared/sasha/avito_cup/xfer')))
K = 20
C_LINK = 20


def load_raw():
    cols = ['feed_id', 'timestamp', 'user_id', 'item_id', 'history__item_id', 'user_embedding']
    return pl.concat(
        [
            pl.concat(
                [pl.read_parquet(p, columns=cols) for p in sorted((RAW / s / 'impressions').glob('*.parquet'))]
            ).with_columns(pl.lit(s).alias('split'))
            for s in ('val', 'test')
        ]
    )


def knn_pairs(F):
    fid = F['feed_id'].to_numpy()
    ue = (
        np.stack(F['user_embedding'].to_numpy()).astype(np.float32)
        if False
        else np.array(F['user_embedding'].to_list(), dtype=np.float32)
    )
    ue /= np.maximum(np.linalg.norm(ue, axis=1, keepdims=True), 1e-6)
    N = len(fid)
    nb = np.zeros((N, K), np.int64)
    cs = np.zeros((N, K), np.float32)
    for s in range(0, N, 2000):
        S = ue[s : s + 2000] @ ue.T
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -9
        idx = np.argpartition(-S, K, axis=1)[:, :K]
        nb[s : s + 2000] = idx
        cs[s : s + 2000] = np.take_along_axis(S, idx, 1)
        del S
    E = pl.DataFrame({'feed_id': np.repeat(fid, K), 'fb': fid[nb.ravel()], 'cos': cs.ravel()})
    E = (
        pl.concat([E, E.select(pl.col('fb').alias('feed_id'), pl.col('feed_id').alias('fb'), 'cos')])
        .group_by('feed_id', 'fb')
        .agg(pl.col('cos').max())
    )
    return E


def build(F):
    """строки-флаги (feed_id, x): link (0/1), f (CF-later)"""
    meta = F.select('feed_id', 'split', 'user_id', 'timestamp')
    hh = F.select('feed_id', pl.col('history__item_id').alias('x')).explode('x').filter(pl.col('x') > 0).unique()
    cand = F.select('feed_id', pl.col('item_id').alias('x')).explode('x')
    fl = cand.join(hh.rename({'feed_id': 'fb'}), on='x').filter(pl.col('feed_id') != pl.col('fb'))
    fl = (
        fl.join(hh.with_columns(pl.lit(True).alias('own')), on=['feed_id', 'x'], how='left')
        .filter(pl.col('own').is_null())
        .drop('own')
    )
    fl = fl.join(meta, on='feed_id').join(
        meta.select(pl.col('feed_id').alias('fb'), pl.col('user_id').alias('ub'), pl.col('timestamp').alias('tb')),
        on='fb',
    )
    fl = fl.filter(pl.col('tb') > pl.col('timestamp'))  # только более поздние B
    pc = (
        hh.join(hh.rename({'feed_id': 'fb'}), on='x')
        .filter(pl.col('feed_id') != pl.col('fb'))
        .group_by('feed_id', 'fb')
        .agg(pl.len().alias('c'))
    )
    fl = (
        fl.join(pc, on=['feed_id', 'fb'], how='left')
        .join(knn_pairs(F), on=['feed_id', 'fb'], how='left')
        .with_columns(pl.col('c').fill_null(0))
    )
    same = (pl.col('user_id') > 0) & (pl.col('user_id') == pl.col('ub'))
    fl = fl.with_columns((same | (pl.col('c') >= C_LINK)).alias('link'))
    lk = fl.filter(pl.col('link')).select('feed_id', 'x').unique().with_columns(pl.lit(1, pl.Int8).alias('link'))
    lk_uid = fl.filter(same).select('feed_id', 'x').unique().with_columns(pl.lit(1, pl.Int8).alias('link_uid'))
    cf = (
        fl.filter(~same & ((pl.col('c') >= 1) | pl.col('cos').is_not_null()))
        .with_columns(
            ((pl.col('cos').fill_null(0.6) - 0.6).clip(0, None) * 10).alias('u'), pl.col('c').log1p().alias('lc')
        )
        .group_by('feed_id', 'x')
        .agg((pl.col('u').max() + pl.col('lc').max()).alias('f'))
    )
    return (
        lk.join(lk_uid, on=['feed_id', 'x'], how='full', coalesce=True)
        .join(cf, on=['feed_id', 'x'], how='full', coalesce=True)
        .with_columns(pl.col('link').fill_null(0), pl.col('link_uid').fill_null(0), pl.col('f').fill_null(0.0))
    )


def attach(keys, fl):
    j = keys.with_row_index('r').join(fl.rename({'x': 'item_id'}), on=['feed_id', 'item_id'], how='left').sort('r')
    link = j['link'].fill_null(0).to_numpy()
    f = j['f'].fill_null(0.0).to_numpy() * (link == 0)
    return link, j['link_uid'].fill_null(0).to_numpy(), f


def zfeed(g, s):
    d = pl.DataFrame({'g': g, 's': s})
    return (
        d.select((pl.col('s') - pl.col('s').mean().over('g')) / (pl.col('s').std().over('g').fill_null(0.0) + 1e-6))
        .to_series()
        .to_numpy()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['val', 'test'])
    ap.add_argument('--sub')
    ap.add_argument('--out')
    ap.add_argument('--w', type=float, default=None)
    ap.add_argument(
        '--base',
        choices=['lgb', 'blend'],
        default='lgb',
        help='val: OOF LightGBM (база задачи) или m_blend из xfer/stack/stack_val.parquet',
    )
    a = ap.parse_args()
    F = load_raw()
    fl = build(F)
    if a.mode == 'val':
        sys.path.insert(0, str(Path.home() / 'avito_cup_audit/cup'))
        from metric import ndcg_per_feed

        keys = pl.concat(
            [
                pl.read_parquet(q, columns=['feed_id', 'item_id'])
                for q in sorted((XF / 'feats_v1/val').glob('*.parquet'))
            ]
        )
        y = (np.load('./tmp/akr/settf9F_vt/val_y.npy') > 0).astype(float)
        g = keys['feed_id'].to_numpy()
        oof = np.load(XF / 'out/valfinal/oof_lgb_big_bi__rf0.7_lr0.02_l31_K25.npy').astype(np.float64)
        if a.base == 'blend':
            st = pl.read_parquet(XF / 'stack/stack_val.parquet', columns=['feed_id', 'target', 'm_blend'])
            assert (st['feed_id'].to_numpy() == g).all() and ((st['target'].to_numpy() > 0) == (y > 0)).all(), (
                'порядок stack_val != feats_v1'
            )
            oof = st['m_blend'].to_numpy().astype(np.float64)
        link, link_uid, f = attach(keys, fl)
        z = zfeed(g, oof) + 1e-9 * np.random.default_rng(0).random(len(y))

        def nd(s):
            return ndcg_per_feed(g, y, s, cutoffs=(None,))

        gid, n0 = nd(z)
        n0 = n0['ndcg']
        nu = nd(z + 1e4 * link_uid)[1]['ndcg']
        nl = nd(z + 1e4 * link)[1]['ndcg']

        def ci(d):
            bs = np.random.default_rng(0).integers(0, len(d), (1000, len(d)))
            q = np.quantile(d[bs].mean(1), [0.025, 0.975])
            return [round(float(d.mean()), 6), round(float(q[0]), 6), round(float(q[1]), 6)]

        grid = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
        fold = gid % 5

        def cv(base):
            per = {w: nd(base + w * f)[1]['ndcg'] for w in grid}
            out = np.empty(len(gid))
            ws = []
            for k in range(5):
                best = max(grid, key=lambda w: per[w][fold != k].mean())
                ws.append(best)
                out[fold == k] = per[best][fold == k]
            return out, ws, {str(w): round(float((per[w] - per[0.0]).mean()), 6) for w in grid}

        cv0, ws0, ins0 = cv(z)  # CF-later без правила
        cvl, wsl, insl = cv(z + 1e4 * link)  # CF-later поверх LINK
        res = {
            'ndcg_base_z': float(n0.mean()),
            'rule_uid_gain': ci(nu - n0),
            'link_gain_vs_base': ci(nl - n0),
            'link_incr_vs_uid': ci(nl - nu),
            'link_rows': int(link.sum()),
            'link_uid_rows': int(link_uid.sum()),
            'link_new_rows': int(((link == 1) & (link_uid == 0)).sum()),
            'link_new_feeds': int(len(np.unique(g[(link == 1) & (link_uid == 0)]))),
            'link_new_ctr': float(y[(link == 1) & (link_uid == 0)].mean())
            if ((link == 1) & (link_uid == 0)).any()
            else None,
            'cf_rows': int((f != 0).sum()),
            'cf_feeds': int(len(np.unique(g[f != 0]))),
            'cf_ctr': float(y[f != 0].mean()),
            'cf_cv_gain_vs_base': ci(cv0 - n0),
            'cf_cv_w_vs_base': ws0,
            'cf_insample_vs_base': ins0,
            'cf_cv_incr_vs_link': ci(cvl - nl),
            'cf_cv_w_vs_link': wsl,
            'cf_insample_vs_link': insl,
            'all_cv_vs_uid_rule': ci(cvl - nu),
        }
        if a.w is not None:
            res[f'fixed_w{a.w}_vs_link'] = ci(nd(z + 1e4 * link + a.w * f)[1]['ndcg'] - nl)
        print(json.dumps(res, indent=1))
        json.dump(res, open(f'./tmp/akr/audit/sameuser/sameuser_sub_val_{a.base}.json', 'w'), indent=1)
        return
    s = pl.read_parquet(a.sub)
    link, link_uid, f = attach(s.select('feed_id', 'item_id'), fl)
    g = s['feed_id'].to_numpy()
    new = zfeed(g, s['score'].to_numpy().astype(np.float64)) + a.w * f + 1e4 * link
    out = (
        s.select('feed_id', 'item_id')
        .with_columns(pl.Series('new', new))
        .with_columns(pl.col('new').rank('ordinal').over('feed_id').cast(pl.Float32).alias('score'))
        .select('feed_id', 'item_id', 'score')
    )
    ss = pl.read_parquet(RAW / 'sample_submission.parquet')
    assert out.height == ss.height and out['score'].null_count() == 0
    assert (
        out.select('feed_id', 'item_id')
        .sort('feed_id', 'item_id')
        .equals(ss.select('feed_id', 'item_id').sort('feed_id', 'item_id'))
    )
    out.write_parquet(a.out, compression='zstd')
    ts = F.filter(pl.col('split') == 'test').select('feed_id', 'timestamp').sort('timestamp')
    pub = set(ts['feed_id'][: int(round(0.3 * ts.height))].to_list())
    lf = set(g[link == 1].tolist())
    cf = set(g[f != 0].tolist())
    print(
        json.dumps(
            {
                'rows': out.height,
                'link_rows': int(link.sum()),
                'link_feeds': len(lf),
                'link_feeds_public': len(lf & pub),
                'link_new_rows_vs_uid': int(((link == 1) & (link_uid == 0)).sum()),
                'cf_rows': int((f != 0).sum()),
                'cf_feeds': len(cf),
                'cf_feeds_public': len(cf & pub),
                'w': a.w,
                'md5': hashlib.md5(Path(a.out).read_bytes()).hexdigest(),
            }
        )
    )


if __name__ == '__main__':
    main()
