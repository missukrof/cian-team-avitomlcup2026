#!/usr/bin/env python3
"""Build clean, 100% aligned (feed_id, item_id, score) val AND test handoff parquets for Kirill merge on NFS!
Writes into ./model_submissions/pre_merge/family_blends/ with a+rX permissions.
"""

import os, hashlib, json
from pathlib import Path
import numpy as np
import polars as pl

Q = Path('./model_submissions/pre_merge/legacy_foundation_blocks')
SG = Path('.')
OUT = SG / 'stack/handoff_1206'
OUT.mkdir(parents=True, exist_ok=True)

VD = Path(os.path.expanduser('./cup3/data/val'))
TD = Path(os.path.expanduser('./cup3/data/test'))

# Load val keys
v_fid = np.load(VD / 'feed_id.npy').astype(np.int64)
v_cl = np.load(VD / 'c_len.npy').astype(np.int64)
v_ci = np.load(VD / 'c_item.npy').astype(np.int64)
v_y = np.load(VD / 'c_y.npy').astype(np.float64)
v_ts = np.load(VD / 'ts.npy').astype(np.int64)
v_fids = np.repeat(v_fid, v_cl)
v_keys = pl.DataFrame({'feed_id': v_fids, 'item_id': v_ci})
v_nF = len(v_fid)
v_frow = np.repeat(np.arange(v_nF, dtype=np.int64), v_cl)
v_cnt = v_cl.astype(np.float64)

# Load test keys & verify exact alignment with cup3 test order
t_keys = pl.read_parquet(Q / 'keys_cup3_test_dataorder.parquet', columns=['feed_id', 'item_id']).with_columns(
    pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)
)
t_fid = np.load(TD / 'feed_id.npy').astype(np.int64)
t_cl = np.load(TD / 'c_len.npy').astype(np.int64)
t_ci = np.load(TD / 'c_item.npy').astype(np.int64)
assert np.array_equal(np.repeat(t_fid, t_cl), t_keys['feed_id'].to_numpy())
assert np.array_equal(t_ci, t_keys['item_id'].to_numpy())
t_nF = len(t_fid)
t_frow = np.repeat(np.arange(t_nF, dtype=np.int64), t_cl)
t_cnt = t_cl.astype(np.float64)
print(f'VERIFIED ALIGNMENT: val={len(v_ci):,} rows ({v_nF:,} feeds) | test={len(t_ci):,} rows ({t_nF:,} feeds)')


def zfeed(x, frow, cnt, nF):
    x = np.asarray(x, dtype=np.float64).ravel()
    assert np.isfinite(x).all()
    mu = np.bincount(frow, weights=x, minlength=nF) / cnt
    d = x - mu[frow]
    sd = np.sqrt(np.bincount(frow, weights=d * d, minlength=nF) / cnt)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return d / sd[frow]


def ld(rel, split):
    arr = np.load(SG / f'{rel}/{split}_zs.npy')
    if split == 'val':
        return zfeed(arr, v_frow, v_cnt, v_nF)
    return zfeed(arr, t_frow, t_cnt, t_nF)


def build_families(split):
    zf = (lambda x: zfeed(x, v_frow, v_cnt, v_nF)) if split == 'val' else (lambda x: zfeed(x, t_frow, t_cnt, t_nF))
    F7e = zf(
        sum(
            ld(f'runs/{nm}', split)
            for nm in [
                'gemini_v6cf_cb2_s201',
                'gemini_v6cf_priv_s202',
                'gemini_v6cf_cb2_s203',
                'gemini_v6cf_priv_d320_s213',
                'gemini_v6cf_priv_s214',
                'gemini_v6cf_priv_d320_s215',
                'gemini_v6cf_priv_d320_e3_s216',
            ]
        )
        / 7.0
    )
    V2 = zf(
        sum(
            ld(f'runs_v2/{nm}', split)
            for nm in [
                'gemini_v6cf_v2_s214_d1113',
                'gemini_v6cf_v2_s213_d320_d1113',
                'gemini_v6cf_v2_s215_d320_d1113',
            ]
        )
        / 3.0
    )
    V3 = zf(
        sum(
            ld(f'runs_v3_pop6_cf24/{nm}', split)
            for nm in [
                'gemini_v3_d320_pop6_cf24_s801',
                'gemini_v3_d384_pop6_cf24_s802',
                'gemini_v3_d320_pop6_cf24_tfeat_s803',
            ]
        )
        / 3.0
    )
    F_CUR = zf(12.0 * F7e + 3.0 * V2 + 4.0 * V3)

    pe1 = ld('runs_pe/pe_v4_d320_all315_pop6_cf24_s1601', split)
    pe3 = ld('runs_pe/pe_v4_d384_all315_pop6_cf24_had_s1603', split)
    pe4 = ld('runs_pe/pe_v4_d320_all315_pop6_cf24_s1604', split)
    pe5 = ld('runs_pe/pe_v4_d320_all315_pop6_cf24_ep3_s1605', split)
    pe6 = ld('runs_pe/pe_v4_d384_all315_pop6_cf24_ep3_s1606', split)
    pe7 = ld('runs_pe/pe_v4_ld5_d320_all315_pop6_cf24_ep3_s1607', split)
    PE4 = zf(0.30 * pe1 + 0.18 * pe3 + 0.24 * pe4 + 0.28 * pe5)
    PE6 = zf(0.18 * pe1 + 0.10 * pe3 + 0.14 * pe4 + 0.18 * pe5 + 0.20 * pe6 + 0.20 * pe7)

    cu1 = ld('runs_cunet/cunet_dcn_d320_all315_pop6_cf24_s1901', split)
    cu2 = ld('runs_cunet/cunet_dcn_d384_all315_pop6_cf24_had_s1902', split)
    cu4 = ld('runs_cunet/cunet_dcn_d256_all315_pop6_cf18_had_s1904', split)
    cu5 = ld('runs_cunet/cunet_dcn_d384_all315_pop6_cf24_s1905', split)
    CU3 = zf(0.40 * cu1 + 0.40 * cu2 + 0.20 * cu4)
    CU4 = zf(0.30 * cu1 + 0.30 * cu2 + 0.10 * cu4 + 0.30 * cu5)

    pa1 = ld('runs_pareto/pareto_d320_all315_pop6_cf24_s2001', split)
    pa2 = ld('runs_pareto/pareto_d384_all315_pop6_cf24_had_s2002', split)
    pa5 = ld('runs_pareto/pareto_d256_all315_pop6_cf18_ep3_s2005', split)
    PA2 = zf(0.70 * pa2 + 0.30 * pa5)
    PA3 = zf(0.35 * pa1 + 0.45 * pa2 + 0.20 * pa5)

    ms1 = ld('runs_mssm/mssm_d320_all315_pop6_cf24_ep3_s2101', split)
    ms2 = ld('runs_mssm/mssm_d384_all315_pop6_cf24_had_ep3_s2102', split)
    ms3 = ld('runs_mssm/mssm_d320_all315_pop6_cf24_had_ep3_s2103', split)
    ms5 = ld('runs_mssm/mssm_d320_all315_pop6_cf24_ep3_s2105', split)
    m2_1 = ld('runs_mssm2/mssm2_d320_all315_pop6_cf24_ep3_s2201', split)
    MSSM5 = zf(0.25 * ms1 + 0.15 * ms2 + 0.15 * ms3 + 0.15 * ms5 + 0.30 * m2_1)

    ALL9 = zf(0.50 * PE4 + 0.30 * CU3 + 0.20 * PA2)
    ALL11 = zf(0.55 * PE6 + 0.27 * CU3 + 0.18 * PA2)
    SOLO_CUR = zf(14.0 * F_CUR + 4.90 * ALL11)

    return {
        'F_CUR': F_CUR,
        'PE4': PE4,
        'PE6': PE6,
        'CUNET3': CU3,
        'CUNET4': CU4,
        'PARETO2': PA2,
        'PARETO3': PA3,
        'MSSM5': MSSM5,
        'MSSM2_s2201': m2_1,
        'ALL9_3FAM': ALL9,
        'ALL11_3FAM': ALL11,
        'SOLO_NEURAL_ALL11': SOLO_CUR,
    }


manifest = {}
for split, keys in [('val', v_keys), ('test', t_keys)]:
    fams = build_families(split)
    for nm, sc in fams.items():
        p = OUT / f'sasha_{nm}_{split}.parquet'
        keys.with_columns(pl.Series('score', sc.astype(np.float32))).write_parquet(p, compression='zstd')
        md = hashlib.md5(p.read_bytes()).hexdigest()
        manifest[p.name] = {'rows': len(sc), 'md5': md, 'std': round(float(sc.std()), 4)}
        print(f'  WROTE {p.name:38s} | rows={len(sc):,} | md5={md}')

# Also copy our #1 (ALL9_w420 = 0.403467854 LB) and latest (ALL11_w490) PRE-LEAK (_f5) & FINAL submissions into handoff_1206!
import shutil

for src_p, dst_name in [
    (
        './tmp/cup3_build_1116/avito_cup/submissions/GEMINI_CB1_V7N3x20_F7V2V3top3x4_140_F7L1x3_w025_ALL9_3FAM_w420_f5.parquet',
        'sasha_FULL_ALL9_w420_PRELEAK_test.parquet',
    ),
    (
        str(
            SG
            / 'submissions/final_GEMINI_CB1_V7N3x20_F7V2V3top3x4_140_F7L1x3_w025_ALL9_3FAM_w420_f5_leak_link20.parquet'
        ),
        'sasha_FULL_ALL9_w420_FINAL_0403468_test.parquet',
    ),
    (
        './tmp/cup3_build_1116/avito_cup/submissions/GEMINI_CB1_V7N3x20_F7V2V3top3x4_140_F7L1x3_w025_ALL11_3FAM_w490_f5.parquet',
        'sasha_FULL_ALL11_w490_PRELEAK_test.parquet',
    ),
    (
        str(
            SG
            / 'submissions/final_GEMINI_CB1_V7N3x20_F7V2V3top3x4_140_F7L1x3_w025_ALL11_3FAM_w490_f5_leak_link20.parquet'
        ),
        'sasha_FULL_ALL11_w490_FINAL_test.parquet',
    ),
]:
    if os.path.exists(src_p):
        dst = OUT / dst_name
        shutil.copy2(src_p, dst)
        md = hashlib.md5(dst.read_bytes()).hexdigest()
        manifest[dst_name] = {'md5': md, 'size_mb': round(dst.stat().st_size / 1e6, 2)}
        print(f'  COPIED {dst_name:48s} | md5={md}')

(OUT / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2))
print('HANDOFF_1206 COMPLETE!')
