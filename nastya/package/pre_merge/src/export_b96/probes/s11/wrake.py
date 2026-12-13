from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]


def _desc(split, cold_share):
    fs = sorted(glob.glob(str(ROOT / f'files/competition/{split}/impressions/*.parquet')))
    d = pl.concat(
        [pl.read_parquet(f, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'history__item_id']) for f in fs]
    )
    d = d.select(
        pl.col('feed_id').cast(pl.Int64),
        'timestamp',
        (pl.col('user_id') == 0).alias('anon'),
        pl.col('item_id').list.len().alias('M'),
        pl.col('history__item_id').list.len().alias('H'),
    )
    return d.join(cold_share(split), on='feed_id')


def raked(fid):
    sys.path.insert(0, str(ROOT / 'solution/probes'))
    from priv_judge import PUB_END, cold_share, scored_feeds

    V = pl.DataFrame({'feed_id': fid}).join(_desc('val', cold_share), on='feed_id', how='left')
    T = scored_feeds('test').select('feed_id').join(_desc('test', cold_share), on='feed_id')
    assert V['cs'].null_count() == 0
    edges = np.quantile(V['cs'].to_numpy(), np.linspace(0, 1, 11)[1:-1])

    def cats(d):
        return {
            'cs': np.digitize(d['cs'].to_numpy(), edges),
            'M': np.digitize(d['M'].to_numpy(), (21, 41, 81, 121)),
            'anon': d['anon'].to_numpy().astype(int),
            'H': np.digitize(d['H'].to_numpy(), (1, 21, 101)),
        }

    cv = cats(V)
    out = {}
    for name, tgt in (
        ('pub', T.filter(pl.col('timestamp') <= PUB_END)),
        ('priv', T.filter(pl.col('timestamp') > PUB_END)),
    ):
        ct, w = cats(tgt), np.ones(V.height)
        for _ in range(50):
            for k in cv:
                n = int(max(cv[k].max(), ct[k].max())) + 1
                pt = np.bincount(ct[k], minlength=n) / len(ct[k])
                pv = np.bincount(cv[k], weights=w, minlength=n) / w.sum()
                w = w * np.where(pv[cv[k]] > 0, pt[cv[k]] / np.maximum(pv[cv[k]], 1e-12), 1.0)
        out[name] = w * len(w) / w.sum()
    return out


def install(pd):
    if os.environ.get('JUDGE_W') != 'rake' or getattr(pd.Judge, '_wrake', False):
        return
    init = pd.Judge.__init__

    def __init__(self, *a, **k):
        init(self, *a, **k)
        w = raked(self.fid)
        for rg in ('pub', 'priv'):
            self.w[rg] = w[rg]
        kish = {rg: float(w[rg][self.keep].sum() ** 2 / (w[rg][self.keep] ** 2).sum()) for rg in ('pub', 'priv')}
        print(
            f'JUDGE v2 (raked weights, I642): Kish n pub {kish["pub"]:.0f} / priv {kish["priv"]:.0f} of {int(self.keep.sum())}',
            flush=True,
        )

    pd.Judge.__init__ = __init__
    pd.Judge._wrake = True
