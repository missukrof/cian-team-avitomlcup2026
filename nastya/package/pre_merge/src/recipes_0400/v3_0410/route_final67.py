from pathlib import Path
import sys
import json
import hashlib

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recipes_0400.v3_0410.forecast_final67 import Split, SUB_DIR, R6, moscow_day, weights, PUBLIC6
from recipes_0400.common.metrics import verify_submission_frame


def main():
    v, t = Split('val'), Split('test')
    metric = np.load(SUB_DIR / 'final67_feed_metrics.npz')
    np.testing.assert_array_equal(metric['feed_id'], v.fid)
    late = moscow_day(v.ts) >= min(moscow_day(v.ts)) + 2
    regimes = ['pub_k4', 'priv_k7']
    delta = np.array([metric['f7_' + r] - metric['f6_' + r] for r in regimes])
    report = {'exploratory': True}
    route = np.zeros_like(v.keep)
    for name, held in [('forward', late), ('reverse', ~late)]:
        fit = v.keep & ~held
        gains = np.stack([delta[:, fit & (v.seg == s)].mean(axis=1) for s in range(3)])
        chosen = np.flatnonzero(gains.min(axis=1) > 0)
        route[held] = np.isin(v.seg[held], chosen)
        report[name] = dict(
            selected_segments=chosen.tolist(),
            fit_gains=gains.tolist(),
            held_gains=(delta * route)[:, held & v.keep].mean(axis=1).tolist(),
        )
    report['routed_holdout_delta'] = (delta * route)[:, v.keep].mean(axis=1).tolist()
    mid = v.seg == 1
    times, n = np.unique(t.ts, return_counts=True)
    public = t.ts <= times[np.argmin(abs(n.cumsum() - len(t.ts) * 0.30))]
    for i, r in enumerate(regimes):
        diff = mid * delta[i]
        w = weights(v, t, t.keep & (public if i == 0 else ~public), history=True)
        report[r] = dict(
            mid_only_delta=diff[v.keep].mean(),
            se=diff[v.keep].std(ddof=1) / np.sqrt(v.keep.sum()),
            standardized_delta=w @ diff,
            early=diff[v.keep & ~late].mean(),
            late=diff[v.keep & late].mean(),
        )
    if all(min(report[r]['early'], report[r]['late']) > 0 for r in regimes):
        sample = pl.read_parquet(R6 / 'sample_submission.parquet')
        f6 = pl.read_parquet(SUB_DIR / 'final6_v2_record_verified.parquet')
        f7 = pl.read_parquet(SUB_DIR / 'final7_v3_record_verified.parquet')
        for f in [f6, f7]:
            if not sample.select('feed_id', 'item_id').equals(f.select('feed_id', 'item_id')):
                raise ValueError('Submission rows differ from template')
        use_f7 = np.isin(sample['feed_id'].to_numpy(), t.fid[t.seg == 1])
        output = sample.with_columns(pl.Series('score', np.where(use_f7, f7['score'], f6['score'])))
        path = SUB_DIR / 'final67_mid_exploratory.parquet'
        temp = path.with_suffix('.tmp')
        output.write_parquet(temp)
        report['verification'] = verify_submission_frame(pl.read_parquet(temp), sample)
        temp.replace(path)
        report['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        report['feeds_from_final7'] = int((t.seg == 1).sum())
        report['anchored_public'] = PUBLIC6 + report['pub_k4']['standardized_delta']
    print(json.dumps(report, indent=2))
    (SUB_DIR / 'final67_mid_audit.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
