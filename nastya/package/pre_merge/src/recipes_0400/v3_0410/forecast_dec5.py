import sys
from pathlib import Path
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recipes_0400.v3_0410.audit_final8 import ROOT, SUB_DIR, Split, weights, ndcg_pessimistic_per_feed, moscow_day

PUB6, PUB8 = 0.39924181, 0.39902


def main():
    v, t = Split('val'), Split('test')
    cut = json.loads((SUB_DIR / 'forecast_final67.json').read_text())['cut_ts']
    p = weights(v, t, t.keep & (t.ts <= cut), True)
    q = weights(v, t, t.keep & (t.ts > cut), True)
    d = np.load(SUB_DIR / 'final67_feed_metrics.npz')
    e = np.load(SUB_DIR / 'final68_metrics.npz')
    for file in (d, e):
        np.testing.assert_array_equal(v.fid, file['feed_id'])
    results = {}
    late = moscow_day(v.ts) >= min(moscow_day(v.ts)) + 2
    for name in ['final6', 'final7', 'final8', 'final6_sp', 'final68_mid_sp', 'review_dec5_stack', 'review_dec5_pair']:
        res = {}
        if name.startswith('review'):
            raw = np.load(ROOT / f'submissions/{name}_val.npz')
            for k in ('feed_id', 'item_id'):
                np.testing.assert_array_equal(v.keys[k].to_numpy(), raw[k])
        for reg in ('pub_k4', 'priv_k7', 'x2off_k7'):
            base = d['f6_' + reg]
            models = {
                'final6': base,
                'final7': d['f7_' + reg],
                'final8': e['raw_' + reg],
                'final6_sp': e['sp6_' + reg],
                'final68_mid_sp': e['mid_' + reg],
            }
            measure = models[name] if name in models else ndcg_pessimistic_per_feed(v.code, v.y.numpy(), raw[reg])
            diff = measure - base
            res[reg] = dict(
                ndcg=measure[v.keep].mean(),
                delta6=diff[v.keep].mean(),
                paired_se=diff[v.keep].std(ddof=1) / np.sqrt(v.keep.sum()),
                early=diff[v.keep & ~late].mean(),
                late=diff[v.keep & late].mean(),
            )
            if reg == 'pub_k4':
                control = models['final8'] - base
                slope = p @ ((control - p @ control) * (diff - p @ diff)) / (p @ (control - p @ control) ** 2)
                mismatch = PUB8 - PUB6 - p @ control
                res['public'] = dict(
                    one_anchor=PUB6 + p @ diff, beta=slope, two_anchors=PUB6 + p @ diff + slope * mismatch
                )
                shared_offset = PUB6 - p @ base
            if reg == 'priv_k7':
                res['private'] = dict(
                    no_transfer=q @ measure,
                    half_transfer=q @ measure + 0.5 * shared_offset,
                    full_transfer=q @ measure + shared_offset,
                )
        results[name] = res
        print(
            name,
            [round(res[r]['ndcg'], 6) for r in ('pub_k4', 'priv_k7')],
            round(res['public']['two_anchors'], 6),
            res['private'],
            flush=True,
        )
    (SUB_DIR / 'forecast_dec5.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
