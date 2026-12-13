#!/bin/bash
set -euo pipefail
export POLARS_MAX_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY="${PY:-python3}"
S=.
Q=$S/avito_cup_v6/stack
SG=$S/avito_cup_gemini
V8=$S/avito_cup_v2/submissions/v2_08_groups.parquet
COV=$S/avito_cup/FREEZE_1112/b5_inputs/covis/covis_test_w10_h256.parquet

echo "=== STEP 1: Build aligned y_GEMINI_ALL11_3FAM_test.parquet (6xPE-V4 + 3xConvUNet + 2xParetoFlow) ==="
$PY -u - <<"EOF"
import numpy as np, polars as pl

Q = "./model_submissions/pre_merge/legacy_foundation_blocks"
SG = "."
keys = pl.read_parquet(f"{Q}/keys_cup3_test_dataorder.parquet", columns=["feed_id", "item_id"]).with_columns(
    pl.col("feed_id").cast(pl.Int64), pl.col("item_id").cast(pl.Int64)
)
td = "./data/cup3/test"
t_fid = np.load(f"{td}/feed_id.npy").astype(np.int64)
t_cl = np.load(f"{td}/c_len.npy").astype(np.int64)
t_ci = np.load(f"{td}/c_item.npy").astype(np.int64)
fids = np.repeat(t_fid, t_cl)
assert np.array_equal(fids, keys["feed_id"].to_numpy()), "feed_id mismatch!"
assert np.array_equal(t_ci, keys["item_id"].to_numpy()), "item_id mismatch!"
print(f"ALIGNMENT 100% VERIFIED: {len(t_ci):,} rows, {len(t_fid):,} feeds")

nF = len(t_fid)
fid_row = np.repeat(np.arange(nF, dtype=np.int64), t_cl)
cnt = t_cl.astype(np.float64)
def zfeed(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    assert len(x) == len(t_ci) and np.isfinite(x).all(), (len(x), np.isfinite(x).all())
    s1 = np.bincount(fid_row, weights=x, minlength=nF)
    mu = s1 / cnt
    d = x - mu[fid_row]
    s2 = np.bincount(fid_row, weights=d * d, minlength=nF)
    sd = np.sqrt(s2 / cnt)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return d / sd[fid_row]

def ld(rel):
    p = f"{SG}/{rel}"
    arr = np.load(p)
    z = zfeed(arr)
    print(f"  LOADED {rel}: raw_std={arr.std():.4f}, z_std={z.std():.4f}")
    return z

pe6 = zfeed(
    0.18 * ld("runs_pe/pe_v4_d320_all315_pop6_cf24_s1601/test_zs.npy") +
    0.10 * ld("runs_pe/pe_v4_d384_all315_pop6_cf24_had_s1603/test_zs.npy") +
    0.14 * ld("runs_pe/pe_v4_d320_all315_pop6_cf24_s1604/test_zs.npy") +
    0.18 * ld("runs_pe/pe_v4_d320_all315_pop6_cf24_ep3_s1605/test_zs.npy") +
    0.20 * ld("runs_pe/pe_v4_d384_all315_pop6_cf24_ep3_s1606/test_zs.npy") +
    0.20 * ld("runs_pe/pe_v4_ld5_d320_all315_pop6_cf24_ep3_s1607/test_zs.npy")
)
cunet3 = zfeed(
    0.40 * ld("runs_cunet/cunet_dcn_d320_all315_pop6_cf24_s1901/test_zs.npy") +
    0.40 * ld("runs_cunet/cunet_dcn_d384_all315_pop6_cf24_had_s1902/test_zs.npy") +
    0.20 * ld("runs_cunet/cunet_dcn_d256_all315_pop6_cf18_had_s1904/test_zs.npy")
)
pareto2 = zfeed(
    0.70 * ld("runs_pareto/pareto_d384_all315_pop6_cf24_had_s2002/test_zs.npy") +
    0.30 * ld("runs_pareto/pareto_d256_all315_pop6_cf18_ep3_s2005/test_zs.npy")
)

all11 = zfeed(0.55 * pe6 + 0.27 * cunet3 + 0.18 * pareto2)
print(f"TEST CORRS: r(pe6, cunet3)={np.corrcoef(pe6, cunet3)[0,1]:.4f}, r(pe6, pareto2)={np.corrcoef(pe6, pareto2)[0,1]:.4f}")
outp = f"{SG}/stack/y_GEMINI_ALL11_3FAM_test.parquet"
keys.with_columns(pl.Series("score", all11)).write_parquet(outp, compression="zstd")
print(f"WROTE {outp}: std={all11.std():.4f}, min={all11.min():.4f}, max={all11.max():.4f}")
EOF

echo "=== STEP 2: Build final submission parquet via untouched build_x2_file_ext.py ==="
# Uses pre_merge/src/stack/build_x2_file_ext.py
OLD="--g 0.56:sF@x2trt2 --g 0.20:B_U1__x2trt2n0+U1_e6s0__x2trt2n0 --m1k 0.67 --f5-k 0 --cold-hist 1.005 --covis-lift 1.675 --covis-test $COV --ext-add 0.30:$V8 --ext-add 0.80:$Q/y_V6U10ZS_test.parquet --ext-add 0.25:$Q/y_V6G6ZS_test.parquet --ext-add 1.75:$Q/y_V6K16ZS_test.parquet --ext-add 0.50:$Q/y_V6RS2ZS_test.parquet --ext-add 0.30:$Q/y_V6CB1ZS_test.parquet"

TAG=GEMINI_CB1_V7N3x20_F7V2V3top3x4_140_F7L1x3_w025_ALL11_3FAM_w490
$PY ./pre_merge/src/stack/build_x2_file_ext.py --name $TAG $OLD \
    --ext-add 2.00:$SG/stack/y_GEMINI_V7N3_test.parquet \
    --ext-add 14.00:$SG/stack/y_GEMINI_F7V2V3top3x4_test.parquet \
    --ext-add 0.25:$SG/stack/y_GEMINI_F7L1x3_test.parquet \
    --ext-add 4.90:$SG/stack/y_GEMINI_ALL11_3FAM_test.parquet

F=final_${TAG}_f5_leak_link20.parquet
cp -f submissions/$F $SG/submissions/$F
ls -lh $SG/submissions/$F
md5sum $SG/submissions/$F
