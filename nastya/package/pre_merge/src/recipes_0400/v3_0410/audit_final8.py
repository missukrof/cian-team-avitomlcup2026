import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from recipes_0400.v3_0410.forecast_final67 import Split, SUB_DIR, R6, weights, moscow_day
from recipes_0400.common.metrics import break_ties_fp32, verify_submission_frame, zfeed, ndcg_pessimistic_per_feed
from recipes_0400.v2_0406.build_final6_trust_region import _load_split, _load_col
from recipes_0400.v3_0410.dup_group_dedup import (
    apply_greedy_dup_group_dedup,
    compute_same_uid_earlier_mask,
    _reproduce_real_final6,
)
from recipes_0400.v3_0410.full_list_temporal import REGIMES


def reorder(d, score):
    item = d.keys['item_id'].to_numpy()
    seen = compute_same_uid_earlier_mask(d.fid, d.uid, d.ts, d.off, item)
    s = apply_greedy_dup_group_dedup(
        d.off,
        d.cat,
        d.f[:, 3],
        zfeed(d.code, score),
        seen,
        tol_f4=0.003,
        dup_penalty=0.8,
        lam_same_u=1.5,
        top_k=30,
        mode='greedy_count',
    )
    return break_ties_fp32(d.fid[d.code], item, s)


def main():
    torch.set_num_threads(3)
    v, t = Split('val'), Split('test')
    names = {'fresh': 'val', **REGIMES}
    f8 = np.load(ROOT / 'submissions/final8_bag_coh_skm_val.npz')
    for k in ('feed_id', 'item_id'):
        np.testing.assert_array_equal(f8[k], v.keys[k].to_numpy())
    ref = np.load(SUB_DIR / 'final67_feed_metrics.npz')
    np.testing.assert_array_equal(ref['feed_id'], v.fid)
    y = v.y.numpy()
    seg, m, h = v.seg[v.code], v.m[v.code], v.h[v.code]
    views = {r: _load_split(v.keys, v.code, m, seg, suf) for r, suf in names.items()}
    models = _reproduce_real_final6(
        views, v.fid, v.uid, v.ts, v.off, v.m, v.h, v.code, m, h, (v.uid[v.code] == 0).astype('float32'), v.seg, seg, y
    )
    del views
    late = moscow_day(v.ts) >= min(moscow_day(v.ts)) + 2
    cut = json.loads((SUB_DIR / 'forecast_final67.json').read_text())['cut_ts']
    report = {}
    metrics = {}
    for r in names:
        base = ndcg_pessimistic_per_feed(v.code, y, models[r])
        np.testing.assert_allclose(base, ref['f6_' + r], atol=1e-8)
        raw = ndcg_pessimistic_per_feed(v.code, y, f8[r])
        pack6 = ndcg_pessimistic_per_feed(v.code, y, reorder(v, models[r]))
        pack8 = ndcg_pessimistic_per_feed(v.code, y, reorder(v, f8[r]))
        mid = np.where(v.seg == 1, pack8, pack6)
        w = weights(v, t, t.keep & ((t.ts <= cut) if r == 'pub_k4' else (t.ts > cut)), True)

        def paired(a, b):
            diff = a - b
            return dict(
                ndcg=a[v.keep].mean(),
                delta=diff[v.keep].mean(),
                all_feeds=diff.mean(),
                se=diff[v.keep].std(ddof=1) / np.sqrt(v.keep.sum()),
                adjusted=w @ diff,
                early=diff[v.keep & ~late].mean(),
                late=diff[v.keep & late].mean(),
                by_segment=[diff[v.keep & (v.seg == i)].mean() for i in range(4)],
            )

        report[r] = dict(
            raw=paired(raw, base),
            sp=paired(pack8, base),
            mid=paired(mid, base),
            mid_vs_sp6=paired(mid, pack6),
            pack_increment=paired(pack8, raw),
            oracle_6_8=paired(np.maximum(base, raw), base),
        )
        metrics.update({f'raw_{r}': raw, f'sp_{r}': pack8, f'sp6_{r}': pack6, f'mid_{r}': mid})
    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    raw_path = ROOT / 'submissions/final8_bag_coh_skm.parquet'
    report['original'] = verify_submission_frame(pl.read_parquet(raw_path), sample)

    passed = all(
        min(report[r][key][time] for time in ('early', 'late')) > 0
        for r in ('pub_k4', 'priv_k7')
        for key in ('mid', 'mid_vs_sp6')
    )
    report['mid_passed'] = passed = bool(passed)
    if passed:
        joined = _load_col(SUB_DIR / 'final6_sp_dedup_verified.parquet', t.keys)
        s = np.where(t.seg[t.code] == 1, reorder(t, _load_col(raw_path, t.keys)), joined)
        frame = t.keys.drop('_r').with_columns(pl.Series('score', s.astype('float32')))
        sub = (
            sample.with_row_index('_i').join(frame, on=sample.columns, how='left', validate='1:1').sort('_i').drop('_i')
        )
        path = SUB_DIR / 'final68_mid_sp.parquet'
        temp = path.with_suffix('.tmp')
        sub.write_parquet(temp)
        report['file'] = verify_submission_frame(pl.read_parquet(temp), sample)
        temp.replace(path)
        report['file']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    np.savez_compressed(SUB_DIR / 'final68_metrics.npz', feed_id=v.fid, **metrics)
    (SUB_DIR / 'final8_vs_actual_final6.json').write_text(json.dumps(report, indent=2))
    print('mid_passed', passed)


if __name__ == '__main__':
    main()
