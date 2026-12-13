"""Rebuild the December float64 blocks used by ALL11_PRELEAK from the individual model predictions of the package and compare.
  - y_GEMINI_ALL11_3FAM_test: STEP 1 of package/pre_merge/scripts/build_all11_pe6_w490_sub.sh (zfeed = population std, sd <= 1e-12 -> 1),
    there from runs_*/<model>/test_zs.npy, here from package/model_submissions/pre_merge/individual_models/*_test.parquet;
  - y_GEMINI_F7V2V3top3x4_test: sasha/avito_cup_gemini/fable_1202/code/build_n1.sh (control block 12:3:4,
    zfeed = polars std(ddof=0) + 1e-12), F7E / V2 from their float64 stack files, V3 from the 3 individual models.
Rows of the stack files are in the cup3 data order (legacy_foundation_blocks/keys_cup3_test_dataorder.parquet).
Run: python -I check_december_blocks.py [out_dir]   (out_dir: also write the rebuilt blocks there, same format as the originals,
     plus links to the unchanged V7N3 / F7L1x3 files — usable as DEC_DIR of rebuild_preleak.sh)"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / 'package/model_submissions/pre_merge'
IND = PKG / 'individual_models'
D = HERE / 'december_stack_float64'
keys = pl.read_parquet(
    PKG / 'legacy_foundation_blocks/keys_cup3_test_dataorder.parquet', columns=['feed_id', 'item_id']
).with_columns(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
fids = keys['feed_id'].to_numpy()
kr = keys.with_row_index('r')


def ind(name):  # individual model score in the cup3 row order
    d = pl.read_parquet(IND / f'{name}_test.parquet').select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64)
    )
    v = kr.join(d, on=['feed_id', 'item_id'], how='left').sort('r')['score'].to_numpy()
    assert not np.isnan(v).any(), name
    return v


# --- STEP 1 of build_all11_pe6_w490_sub.sh ---
nF = int(np.unique(fids).size)
_, fid_row = np.unique(fids, return_inverse=True)
cnt = np.bincount(fid_row).astype(np.float64)


def zfeed(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    s1 = np.bincount(fid_row, weights=x, minlength=nF)
    mu = s1 / cnt
    d = x - mu[fid_row]
    s2 = np.bincount(fid_row, weights=d * d, minlength=nF)
    sd = np.sqrt(s2 / cnt)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return d / sd[fid_row]


ld = lambda n: zfeed(ind(n))
pe6 = zfeed(
    0.18 * ld('pe6_pairedge_v4__pe_v4_d320_all315_pop6_cf24_s1601')
    + 0.10 * ld('pe6_pairedge_v4__pe_v4_d384_all315_pop6_cf24_had_s1603')
    + 0.14 * ld('pe6_pairedge_v4__pe_v4_d320_all315_pop6_cf24_s1604')
    + 0.18 * ld('pe6_pairedge_v4__pe_v4_d320_all315_pop6_cf24_ep3_s1605')
    + 0.20 * ld('pe6_pairedge_v4__pe_v4_d384_all315_pop6_cf24_ep3_s1606')
    + 0.20 * ld('pe6_pairedge_v4__pe_v4_ld5_d320_all315_pop6_cf24_ep3_s1607')
)
cunet3 = zfeed(
    0.40 * ld('cunet_dcn__cunet_dcn_d320_all315_pop6_cf24_s1901')
    + 0.40 * ld('cunet_dcn__cunet_dcn_d384_all315_pop6_cf24_had_s1902')
    + 0.20 * ld('cunet_dcn__cunet_dcn_d256_all315_pop6_cf18_had_s1904')
)
pareto2 = zfeed(
    0.70 * ld('pareto_flow__pareto_d384_all315_pop6_cf24_had_s2002')
    + 0.30 * ld('pareto_flow__pareto_d256_all315_pop6_cf18_ep3_s2005')
)
all11 = zfeed(0.55 * pe6 + 0.27 * cunet3 + 0.18 * pareto2)


# --- build_n1.sh control block 12:3:4 ---
def zfeed_pl(fids_, arr):
    df = pl.DataFrame({'f': fids_, 's': arr.astype(np.float64)})
    return df.select(
        ((pl.col('s') - pl.col('s').mean().over('f')) / (pl.col('s').std(ddof=0).over('f') + 1e-12))
        .fill_nan(0.0)
        .alias('z')
    )['z'].to_numpy()


f7e = pl.read_parquet(D / 'y_GEMINI_F7E_test.parquet')['score'].to_numpy().astype(np.float64)
v2 = pl.read_parquet(D / 'y_GEMINI_V2_test.parquet')['score'].to_numpy().astype(np.float64)
v3 = [
    zfeed_pl(fids, ind(f'v3_pop6_cf24__{nm}'))
    for nm in ('gemini_v3_d320_pop6_cf24_s801', 'gemini_v3_d384_pop6_cf24_s802', 'gemini_v3_d320_pop6_cf24_tfeat_s803')
]
v3_top3 = zfeed_pl(fids, sum(v3) / 3)
ctrl = zfeed_pl(fids, 12.0 * f7e + 3.0 * v2 + 4.0 * v3_top3)

rep = {}
for name, x in (('y_GEMINI_ALL11_3FAM_test', all11), ('y_GEMINI_F7V2V3top3x4_test', ctrl)):
    ref = pl.read_parquet(D / f'{name}.parquet')
    assert np.array_equal(ref['feed_id'].to_numpy().astype(np.int64), fids)
    r = ref['score'].to_numpy().astype(np.float64)
    rep[name] = {'max_abs_diff': float(np.abs(x - r).max())}
print(json.dumps(rep, indent=1))
if len(sys.argv) > 1:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, x in (('y_GEMINI_ALL11_3FAM_test', all11), ('y_GEMINI_F7V2V3top3x4_test', ctrl)):
        keys.with_columns(pl.Series('score', x)).write_parquet(out / f'{name}.parquet', compression='zstd')
    for name in ('y_GEMINI_V7N3_test', 'y_GEMINI_F7L1x3_test'):
        if not (out / f'{name}.parquet').exists():
            os.symlink(D / f'{name}.parquet', out / f'{name}.parquet')
