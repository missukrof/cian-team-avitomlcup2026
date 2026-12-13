import sys

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np
import polars as pl
import r66lib as L

R = Path(sys.argv[1])
TAGS = sys.argv[2:]
log = lambda *a: L.say(*a, fh=R / 'r77_inst.log')


def feed_ndcg(df):
    d = df.sort(['feed_id', 'score', 'target'], descending=[False, True, False])
    d = d.with_columns((pl.int_range(pl.len()).over('feed_id') + 1).alias('r'))
    d = d.with_columns((pl.col('target').cast(pl.Float64) / (pl.col('r') + 1).cast(pl.Float64).log(2)).alias('g'))
    a = (
        d.group_by('feed_id')
        .agg(
            pl.col('g').sum().alias('dcg'),
            pl.col('target').sum().alias('P'),
            pl.col('user_id').first() if 'user_id' in d.columns else pl.lit(0).alias('user_id'),
        )
        .filter(pl.col('P') > 0)
    )
    P = a['P'].to_numpy().astype(int)
    ideal = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, P.max() + 1) + 1))]
    return a.with_columns(pl.Series('ndcg', a['dcg'].to_numpy() / ideal[P])).select('feed_id', 'ndcg')


tw = feed_ndcg(pl.read_parquet(R / 'e5_e11_s82_hold.parquet'))
META = pl.read_parquet(R / 'x2cand_x2_hold.parquet', columns=['feed_id', 'user_id'])
J = L.Judge(log)
sj = J.sj
for t in TAGS:
    x = feed_ndcg(pl.read_parquet(R / f'e5_{t}_hold.parquet'))
    j = x.join(tw, on='feed_id', suffix='_t').join(META, on='feed_id', how='left')
    assert j['user_id'].null_count() == 0, f'{t}: hold-out feeds missing from the meta'
    d = (j['ndcg'] - j['ndcg_t']).to_numpy()
    f = j['feed_id'].to_numpy()
    uid = j['user_id'].to_numpy()
    u = np.where(uid > 0, uid, -f)
    uu, inv = np.unique(u, return_inverse=True)
    halves = []
    for s in range(3):
        side = (np.random.default_rng(100 + s).random(len(uu)) < 0.5)[inv]
        halves += [d[side].mean(), d[~side].mean()]
    z = sj.member(str(R / f'e5_{t}_{{}}.parquet'))
    single = {rg: sj.wm(J.fn(z[rg]), rg) for rg in sj.RG}
    ok = single['fresh'] >= 0.3965 and d.mean() >= 0
    log(
        f'{t}: val single fresh {single["fresh"]:.5f} pub {single["pub"]:.5f} priv {single["priv"]:.5f}; hold-out - E11 s82 {d.mean():+.5f} +- '
        f'{d.std() / np.sqrt(len(d)):.5f} ({sum(h > 0 for h in halves)}/6, {len(d)} feeds) -> fit {"YES" if ok else "NO"}'
    )
