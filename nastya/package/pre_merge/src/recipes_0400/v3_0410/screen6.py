import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_final8 import Split, ROOT, np, json, _load_col, zfeed, ndcg_pessimistic_per_feed

ap = argparse.ArgumentParser()
ap.add_argument('stem', type=Path, help='path up to but excluding _val_k4.parquet')
ap.add_argument('--stage2', action='store_true')
args = ap.parse_args()
out = ROOT / 'analysis/late6'
v = Split('val')
early = v.keep & (v.ts < 1790197200)
late = v.keep & (v.ts >= 1790197200)
first = v.ts[late] < 1790240400
base = np.load(out / 'f6.npz')
prev = np.load(out / 'paired.npz')
np.testing.assert_array_equal(prev['feed_id'], v.fid[late])
assert len(np.unique(prev['cluster'])) == late.sum()
for k in ('feed_id', 'item_id'):
    np.testing.assert_array_equal(base[k], v.keys[k].to_numpy())
regs = ['pub_k4', 'priv_k7']
y = v.y.numpy()


def metric(scores, mask):
    rows = mask[v.code]
    codes = np.repeat(np.arange(mask.sum()), v.m[mask])
    return ndcg_pessimistic_per_feed(codes, y[rows], scores[rows])


a = {r: zfeed(v.code, base[r]) for r in regs}
ref = {r: metric(base[r], early) for r in regs}
best = None
cols = ['d_lgb', 'd_cat', 'd_set64', 'd_blend'] if args.stage2 else ['score']


def load(r, c):
    return _load_col(Path(str(args.stem) + '_val_' + r.split('_')[1] + '.parquet'), v.keys, c)


for c in cols:
    candidates = {}
    for r in regs:
        x = load(r, c)
        if args.stage2:
            x = 1.5 * load(r, 'base6_z') + x
        candidates[r] = zfeed(v.code, x)
    for w in (0.05, 0.15, 0.35, 0.65, 1.0):
        scores = {r: (1 - w) * a[r] + w * candidates[r] for r in regs}
        gain = min((metric(scores[r], early) - ref[r]).mean() for r in regs)
        if best is None or gain > best[0]:
            best = (gain, c, w, scores)
gain, c, w, scores = best
report = dict(early_min=gain, column=c, weight=w, retrospective=True)
raw = dict(feed_id=v.fid[late])
for r in regs:
    d = metric(scores[r], late) - prev[r + '_base']
    raw[r] = d
    rng = np.random.default_rng(6282)
    samples = np.concatenate([d[rng.integers(len(d), size=(100, len(d)))].mean(1) for _ in range(100)])
    report[r] = dict(
        delta=d.mean(),
        first=d[first].mean(),
        second=d[~first].mean(),
        ci95_family=np.quantile(samples, [0.025 / 6, 1 - 0.025 / 6]).tolist(),
    )
report['pass'] = bool(
    gain > 0
    and all(
        report[r]['delta'] >= 0.002 and min(report[r]['first'], report[r]['second'], report[r]['ci95_family'][0]) > 0
        for r in regs
    )
)
name = 'screen_' + args.stem.name
np.savez_compressed(out / (name + '.npz'), **raw)
(out / (name + '.json')).write_text(json.dumps(report, indent=2))
print(report)
