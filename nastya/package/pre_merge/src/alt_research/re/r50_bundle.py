import sys, numpy as np, polars as pl

sys.path.insert(0, 're')
from stackjudge import *

MEM = {
    'e8kd': 'e8kd_results/x/e5_e8kd_s80',
    'e8kdj': 'e8kd_results/x/e5j_e8kd_s80',
    'e8': 'e8_results_2026-11-24/x/e5_e8_s80',
    'e10': 'e10_results/x/e5_e10_s80',
    'e11': 'e11_results/x/e5_e11_s82',
    'sf': 'sf_results/x/e5_sf398_s91',
    'sfj': 'sf_results/x/e5j_sf398_s91',
    's9': 's9_results_2026-11-21/x/e4_s9_s60',
    'boost': 'boost_results/x/e4_boost_cal_s66',
    'wb': 'wb_results/x/e4_sc_long_s74',
    'e9j': 'e9_results_2026-11-24/x/e5j_e9_s29',
    'e9c': 'e9_results_2026-11-24/x/e5c_e9_s29',
    'mw': 'a100_day_2026-11-21/mw/e4_stats_calibrated_mw_s33',
}
out = {}
for k, p in MEM.items():
    for rg in RG:
        out[f'{k}_{rg}'] = zf(col(f'{H}{p}_{SUF[rg]}.parquet')).astype(np.float16)
for k, p in {'lnpool': 'deliveries/ln_t123s1/ln_t123s1', 'lns1ft': 'deliveries/ln_s1ft/ln_s1ft'}.items():
    for rg in RG:
        out[f'{k}_{rg}'] = zf(col(f'{p}_{SUF[rg]}.parquet')).astype(np.float16)
pf = pl.read_parquet(PER.format('val'), columns=['feed_id', 'item_id', 'cold_train']).select(
    pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('cold_train').cast(pl.Float64).alias('x')
)
j = K.join(pf, on=['feed_id', 'item_id'], how='left').sort('_r')
out['cold'] = j['x'].fill_null(-1).to_numpy().astype(np.int8)
np.savez_compressed(sys.argv[1], **out)
print('ok', len(out), 'cols; cold null', int((out['cold'] < 0).sum()))
