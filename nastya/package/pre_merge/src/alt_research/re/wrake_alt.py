import glob
import numpy as np, polars as pl


def _hl(split):
    fs = sorted(glob.glob(f'data/{split}/impressions/*.parquet'))
    return pl.concat([pl.read_parquet(f, columns=['feed_id', 'history__item_id']) for f in fs]).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('history__item_id').list.len().alias('H')
    )


def install(sj, passes=50):
    keep = sj.keep
    vh = pl.DataFrame({'feed_id': sj.fid.astype(np.int64)}).join(_hl('val'), on='feed_id', how='left')['H'].to_numpy()
    te = pl.concat(
        [
            pl.read_parquet(x, columns=['feed_id', 'user_id', 'timestamp', 'item_id'])
            for x in sorted(glob.glob('data/test/impressions/*.parquet'))
        ]
    )
    last = te.filter(pl.col('user_id') != 0).sort('timestamp').group_by('user_id').last()['feed_id']
    te = te.filter((pl.col('user_id') == 0) | pl.col('feed_id').is_in(last)).select(
        pl.col('feed_id').cast(pl.Int64),
        'timestamp',
        (pl.col('user_id') == 0).alias('anon'),
        pl.col('item_id').list.len().alias('M'),
    )
    te = te.join(sj.te.select('feed_id', 'cs'), on='feed_id').join(_hl('test'), on='feed_id')
    cats = lambda cs, M, anon, H: {
        'cs': np.digitize(cs, sj.EDGES),
        'M': np.digitize(M, (21, 41, 81, 121)),
        'anon': anon.astype(int),
        'H': np.digitize(H, (1, 21, 101)),
    }
    cv = cats(sj.vcs[keep], sj.Mf[keep], (sj.uid == 0)[keep], vh[keep])
    kish = {}
    for name, sel in (('pub', pl.col('timestamp') <= 1790497920), ('priv', pl.col('timestamp') > 1790497920)):
        t = te.filter(sel)
        ct = cats(t['cs'].to_numpy(), t['M'].to_numpy(), t['anon'].to_numpy(), t['H'].to_numpy())
        w = np.ones(int(keep.sum()))
        for _ in range(passes):
            for k in cv:
                m = int(max(cv[k].max(), ct[k].max())) + 1
                pt = np.bincount(ct[k], minlength=m) / len(ct[k])
                pv = np.bincount(cv[k], weights=w, minlength=m) / w.sum()
                w = w * np.where(pv[cv[k]] > 0, pt[cv[k]] / np.maximum(pv[cv[k]], 1e-12), 1.0)
        full = np.zeros(len(keep))
        full[keep] = w * len(w) / w.sum()
        sj.W[name] = full
        kish[name] = float(w.sum() ** 2 / (w**2).sum())
    return kish
