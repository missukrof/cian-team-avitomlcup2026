from pathlib import Path
import json
import sys

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recipes_0400.v3_0410.full_list_temporal import Split, SUB_DIR, R6
from recipes_0400.common.metrics import verify_submission_frame
from recipes_0400.common.constants import moscow_day

PUBLIC6 = 0.39924181


def bands(d, history):
    m = np.digitize(d.m, [11, 21, 31, 41, 61, 79, 101, 121, 161, 201, 241])
    if not history:
        return m
    h = np.digitize(d.h, [17, 65, 129, 256]) + 1
    h[d.seg == 3] = 0
    return 6 * m + h


def weights(v, t, mask, history):
    val, test = bands(v, history), bands(t, history)
    nv = np.bincount(val[v.keep], minlength=72)
    nt = np.bincount(test[mask], minlength=72)
    if np.any((nv == 0) & (nt > 0)):
        raise ValueError('Empty validation band for populated test stratum')
    return v.keep * (nt / np.maximum(nv, 1))[val] / nt.sum()


def main():
    v, t = Split('val'), Split('test')
    times, n = np.unique(t.ts, return_counts=True)
    cut = times[np.argmin(abs(n.cumsum() - 0.30 * len(t.ts)))]
    pub = t.ts <= cut
    pred = np.load(SUB_DIR / 'final67_feed_metrics.npz')
    np.testing.assert_array_equal(pred['feed_id'], v.fid)
    sample = pl.read_parquet(R6 / 'sample_submission.parquet')
    result = {'cut_ts': int(cut), 'public_anchor': PUBLIC6, 'files': {}, 'mix': {}}
    for name in ['final6_v2_record_verified', 'final7_v3_record_verified']:
        df = pl.read_parquet(SUB_DIR / (name + '.parquet'))
        result['files'][name] = verify_submission_frame(df, sample)
    for split, d, mask in [('val', v, v.keep), ('public', t, pub & t.keep), ('private', t, ~pub & t.keep)]:
        result['mix'][split] = dict(
            feeds=int(mask.sum()),
            mean_length=d.m[mask].mean(),
            segments=(np.bincount(d.seg[mask], minlength=4) / mask.sum()).tolist(),
        )
    for history in (False, True):
        p = weights(v, t, pub & t.keep, history)
        q = weights(v, t, ~pub & t.keep, history)
        p6 = p @ pred['f6_pub_k4']
        q6 = q @ pred['f6_priv_k7']
        bias = PUBLIC6 - p6
        result['length_history' if history else 'length'] = {
            'raw_public6': p6,
            'raw_private6': q6,
            'public6_residual': bias,
            'anchored_public7': p @ pred['f7_pub_k4'] + bias,
            'anchored_private6': q6 + bias,
            'anchored_private7': q @ pred['f7_priv_k7'] + bias,
            'unanchored_private7': q @ pred['f7_priv_k7'],
            'effective_feeds': [1 / (p @ p), 1 / (q @ q)],
        }
    result['diagnostics'] = {}
    late = moscow_day(v.ts) >= min(moscow_day(v.ts)) + 2
    for r in ('pub_k4', 'priv_k7'):
        diff = pred['f7_' + r] - pred['f6_' + r]
        result['diagnostics'][r] = dict(
            all_feeds=diff.mean(),
            early=diff[v.keep & ~late].mean(),
            late=diff[v.keep & late].mean(),
            paired_sd=diff[v.keep].std(ddof=1),
            absolute_sd=pred['f6_' + r][v.keep].std(ddof=1),
        )
    result['diagnostics']['k4_k7_correlation'] = np.corrcoef(
        pred['f7_pub_k4'] - pred['f6_pub_k4'], pred['f7_priv_k7'] - pred['f6_priv_k7']
    )[0, 1]
    print(json.dumps(result, indent=2))
    (SUB_DIR / 'forecast_final67.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
