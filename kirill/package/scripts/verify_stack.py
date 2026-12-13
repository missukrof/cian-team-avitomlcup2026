"""Autonomous CPU verification of Kirill's solution package (no external mounts)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ZERO_P9_MEMBERS = [
    'zero_tabr_v33_s3_w1c',
    'zero_tabr_v33_s4_w1c',
    'zero_tabr_v33_s5_w1c',
    'zero_unet_v3_s1_w1c',
    'zero_unet_v3_s2_w1c',
    'zero_unet_v3_s3_w1c',
    'zero_pairgraph_v33_s2_w1c',
    'zero_pairgraph_v33_s3_w1c',
    'zero_pairgraph_v33_s4_w1c',
]
C46A_MEMBERS = [
    ('tabr_conv_v2_k3', 0.5),
    ('cadg_v1_k3', 0.5),
]
Z_EPS = 1e-6


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_sub(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tbl = pq.read_table(path, columns=['feed_id', 'item_id', 'score'])
    return (
        tbl['feed_id'].to_numpy().astype(np.int32),
        tbl['item_id'].to_numpy().astype(np.int32),
        tbl['score'].to_numpy().astype(np.float64),
    )


def align_scores(
    path: Path,
    ref_fid: np.ndarray,
    ref_iid: np.ndarray,
    ref_key: np.ndarray,
) -> np.ndarray:
    fid, iid, score = read_sub(path)
    if np.array_equal(fid, ref_fid) and np.array_equal(iid, ref_iid):
        return score
    keys = fid.astype(np.int64) * (1 << 32) + iid.astype(np.int64)
    order = np.argsort(keys)
    pos = order[np.searchsorted(keys[order], ref_key)]
    if not np.array_equal(keys[pos], ref_key):
        raise ValueError(f'Key mismatch in {path}')
    return score[pos]


def build_feed_index(ref_fid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, inv, counts = np.unique(ref_fid, return_inverse=True, return_counts=True)
    return inv, counts


def z_clamped(
    values: np.ndarray,
    inv: np.ndarray,
    counts: np.ndarray,
    eps: float = Z_EPS,
) -> np.ndarray:
    n_feeds = len(counts)
    means = np.bincount(inv, weights=values, minlength=n_feeds) / counts
    diff = values - means[inv]
    var = np.bincount(inv, weights=diff * diff, minlength=n_feeds) / counts
    sd = np.maximum(np.sqrt(np.maximum(var, 0.0)), eps)
    return diff / sd[inv]


def write_parquet(
    out_path: Path,
    fid: np.ndarray,
    iid: np.ndarray,
    score: np.ndarray,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            'feed_id': pa.array(fid, type=pa.int32()),
            'item_id': pa.array(iid, type=pa.int32()),
            'score': pa.array(score.astype(np.float32), type=pa.float32()),
        }
    )
    pq.write_table(table, out_path, compression='zstd')


def verify_weights(root: Path, code_root: Path) -> int:
    csv_path = code_root / 'weights' / 'WEIGHTS_INVENTORY.csv'
    if not csv_path.is_file():
        csv_path = root / 'weights' / 'WEIGHTS_INVENTORY.csv'
    if not csv_path.is_file():
        raise FileNotFoundError(f'Missing {csv_path}')
    checked = 0
    with csv_path.open('r', encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            if row['weight_status'] != 'PRESENT':
                continue
            w_path = root / row['weight_path']
            if not w_path.is_file():
                raise FileNotFoundError(f'Missing weight file: {w_path}')
            got_md5 = md5_file(w_path)
            if got_md5 != row['weight_md5']:
                raise ValueError(
                    f'Weight MD5 mismatch for {row["weight_path"]}: got {got_md5}, expected {row["weight_md5"]}'
                )
            checked += 1
    print(f'[1/5] Weights MD5 verified: {checked}/{checked} PRESENT files OK')
    return checked


def verify_rebuilds(root: Path, out_dir: Path) -> None:
    sub_root = root / 'model_submissions' / 'pre_merge'
    indiv = sub_root / 'individual_models'
    blends = sub_root / 'family_blends'
    full_subs = sub_root / 'full_solo_submissions'
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_c51b_path = full_subs / 'c51b_warmC_p9_v33_a45_fut116.parquet'
    ref_fid, ref_iid, ref_c51b = read_sub(ref_c51b_path)
    ref_key = ref_fid.astype(np.int64) * (1 << 32) + ref_iid.astype(np.int64)
    inv, counts = build_feed_index(ref_fid)
    print(f'[2/5] Reference loaded: {len(ref_fid):,} rows, {len(counts):,} feeds')

    # Rebuild zero_p9_v33 from 9 individual models
    z9_sum = np.zeros(len(ref_fid), dtype=np.float64)
    for member in ZERO_P9_MEMBERS:
        p = indiv / f'zero_p9_v33__{member}_test.parquet'
        s = align_scores(p, ref_fid, ref_iid, ref_key)
        z9_sum += z_clamped(s, inv, counts)
    zero_p9_rebuilt = z_clamped(z9_sum / len(ZERO_P9_MEMBERS), inv, counts)
    zero_p9_ref = align_scores(blends / 'zero_p9_v33_test.parquet', ref_fid, ref_iid, ref_key)
    z9_diff = float(np.max(np.abs(zero_p9_rebuilt - zero_p9_ref)))
    assert z9_diff <= 1e-5, f'zero_p9_v33 rebuild diff too high: {z9_diff}'
    print(f'  - zero_p9_v33 rebuilt from 9 individual models: max|diff|={z9_diff:.3e} PASS')

    # Rebuild ens_k3 from 2 individual models (if present) and verify c46a
    c46a_paths = [indiv / f'c46a__{name}_test.parquet' for name, _ in C46A_MEMBERS]
    if all(p.is_file() for p in c46a_paths):
        ens_sum = np.zeros(len(ref_fid), dtype=np.float64)
        for (name, w), p in zip(C46A_MEMBERS, c46a_paths):
            s = align_scores(p, ref_fid, ref_iid, ref_key)
            ens_sum += w * z_clamped(s, inv, counts)
        ens_k3_rebuilt = z_clamped(ens_sum, inv, counts)
        ens_k3_ref = align_scores(blends / 'ens_k3_test.parquet', ref_fid, ref_iid, ref_key)
        ens_diff = float(np.max(np.abs(ens_k3_rebuilt - ens_k3_ref)))
        assert ens_diff <= 1e-5, f'ens_k3 rebuild diff too high: {ens_diff}'
        print(f'  - ens_k3 rebuilt from 2 individual models: max|diff|={ens_diff:.3e} PASS')
    else:
        ens_k3_rebuilt = align_scores(blends / 'ens_k3_test.parquet', ref_fid, ref_iid, ref_key)

    c36_main = align_scores(blends / 'c36_main_test.parquet', ref_fid, ref_iid, ref_key)
    fut_mask = align_scores(blends / 'rule_future_feed_test.parquet', ref_fid, ref_iid, ref_key) > 0.5
    fut_override = align_scores(blends / 'rule_c36_future_override_test.parquet', ref_fid, ref_iid, ref_key)
    assert int(fut_mask.sum()) == 13081, f'Expected 13081 fut116 rows, got {int(fut_mask.sum())}'

    c46a_pre = c36_main + 0.06 * ens_k3_rebuilt
    c46a_main_ref = align_scores(blends / 'c46a_main_test.parquet', ref_fid, ref_iid, ref_key)
    c46a_pre_diff = float(np.max(np.abs(c46a_pre[~fut_mask] - c46a_main_ref[~fut_mask])))
    assert c46a_pre_diff <= 1e-5, f'c46a_main diff too high: {c46a_pre_diff}'
    c46a_full = np.where(fut_mask, fut_override, c46a_pre).astype(np.float32)
    c46a_sub_ref = align_scores(full_subs / 'c46a_ensk3_pure_add06.parquet', ref_fid, ref_iid, ref_key)
    c46a_sub_diff = float(np.max(np.abs(c46a_full.astype(np.float64) - c46a_sub_ref)))
    assert c46a_sub_diff <= 1e-5, f'c46a submission diff too high: {c46a_sub_diff}'
    write_parquet(out_dir / 'c46a_ensk3_pure_add06.parquet', ref_fid, ref_iid, c46a_full)
    print(f'  - c46a_ensk3_pure_add06 rebuilt: max|diff|={c46a_sub_diff:.3e} PASS')

    # Rebuild c51b_warmC_p9_v33_a45_fut116 (0.4042396924 LB)
    c46a_base = c46a_full.astype(np.float64)
    c51b_pre = 0.55 * z_clamped(c46a_base, inv, counts) + 0.45 * zero_p9_rebuilt
    c51b_fut116 = np.where(fut_mask, c46a_base, c51b_pre).astype(np.float32)
    diff_all = float(np.max(np.abs(c51b_fut116.astype(np.float64) - ref_c51b)))
    diff_fut = float(np.max(np.abs(c51b_fut116[fut_mask].astype(np.float64) - ref_c51b[fut_mask])))
    assert np.isfinite(c51b_fut116).all(), 'Non-finite values in c51b_fut116'
    assert diff_all <= 1e-5, f'c51b_fut116 diff too high: {diff_all}'
    assert diff_fut <= 1e-6, f'c51b_fut116 fut116 diff too high: {diff_fut}'

    # Verify zero constant feeds
    f_std = np.sqrt(
        np.maximum(
            np.bincount(
                inv,
                weights=(c51b_fut116 - (np.bincount(inv, weights=c51b_fut116, minlength=len(counts)) / counts)[inv])
                ** 2,
                minlength=len(counts),
            )
            / counts,
            0.0,
        )
    )
    const_feeds = int((f_std <= 1e-12).sum())
    assert const_feeds == 0, f'Found {const_feeds} constant feeds'
    out_c51b = out_dir / 'c51b_warmC_p9_v33_a45_fut116.parquet'
    write_parquet(out_c51b, ref_fid, ref_iid, c51b_fut116)
    print(
        f'[3/5] c51b_warmC_p9_v33_a45_fut116 rebuilt to {out_c51b}: '
        f'max|diff|={diff_all:.3e}, fut116_diff={diff_fut:.3e}, const_feeds=0 PASS'
    )

    # Rebuild 0% val-FT c51b_zs_fut116
    c46a_zs = align_scores(blends / 'c46a_zs_test.parquet', ref_fid, ref_iid, ref_key)
    c51b_zs_pre = 0.55 * z_clamped(c46a_zs, inv, counts) + 0.45 * zero_p9_rebuilt
    c51b_zs_fut = np.where(fut_mask, fut_override, c51b_zs_pre).astype(np.float32)
    zs_ref = align_scores(full_subs / 'c51b_zs_fut116_test.parquet', ref_fid, ref_iid, ref_key)
    zs_diff = float(np.max(np.abs(c51b_zs_fut.astype(np.float64) - zs_ref)))
    assert zs_diff <= 1e-5, f'c51b_zs_fut116 diff too high: {zs_diff}'
    write_parquet(out_dir / 'c51b_zs_fut116_test.parquet', ref_fid, ref_iid, c51b_zs_fut)
    print(f'  - c51b_zs_fut116 rebuilt (0% val-FT): max|diff|={zs_diff:.3e} PASS')


def verify_manifest(root: Path, code_root: Path) -> None:
    manifest_path = code_root / 'STACK_MANIFEST.json'
    if not manifest_path.is_file():
        manifest_path = root / 'STACK_MANIFEST.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Missing {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    key_files = manifest.get('key_checksums', {})
    for rel_path, expected_md5 in key_files.items():
        p = root / rel_path
        if not p.is_file():
            raise FileNotFoundError(f'Missing manifest key file: {p}')
        got = md5_file(p)
        if got != expected_md5:
            raise ValueError(f'MD5 mismatch for {rel_path}: got {got}, expected {expected_md5}')
    print(f'[4/5] STACK_MANIFEST key checksums verified: {len(key_files)}/{len(key_files)} OK')


def verify_stage_graph(code_pkg_root: Path) -> None:
    code_root = code_pkg_root / 'pre_merge' if (code_pkg_root / 'pre_merge' / 'src').is_dir() else code_pkg_root
    src_dir = code_root / 'src'
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from avito_repro.stages import table  # noqa: PLC0415

    mix = code_root / 'configs' / 'final' / 'c51b_warmC_p9_v33_a45_fut116.json'
    stages = table.build(mix)
    issues = table.check(stages)
    if issues:
        raise RuntimeError(f'Stage graph check failed: {issues[:5]}')
    n_total = len(stages)
    n_gpu = sum(1 for s in stages if s.get('device') == 'gpu')
    assert n_total == 328, f'Expected 328 stages, got {n_total}'
    print(
        f'[5/5] Raw-data stage graph verified: {n_total} stages '
        f'({n_gpu} GPU, {n_total - n_gpu} CPU, 0 dangling inputs) PASS'
    )


def main() -> None:
    default_code_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--root',
        type=Path,
        default=default_code_root,
        help='Root directory of the solution package artifacts (model_submissions, weights, STACK_MANIFEST.json)',
    )
    parser.add_argument(
        '--code-root',
        type=Path,
        default=default_code_root,
        help='Root directory of the code package (containing pre_merge/src and pre_merge/configs)',
    )
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=None,
        help='Output directory for rebuilt parquets (default: <code-root>/_repro_verified_out)',
    )
    args = parser.parse_args()
    root = args.root.resolve()
    code_root = args.code_root.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir is not None else (code_root / '_repro_verified_out')
    t0 = time.time()
    verify_weights(root, code_root)
    verify_rebuilds(root, out_dir)
    verify_manifest(root, code_root)
    verify_stage_graph(code_root)
    print(f'VERIFY_STACK_PASS root={root} out={out_dir} elapsed_s={time.time() - t0:.1f}')


if __name__ == '__main__':
    main()
