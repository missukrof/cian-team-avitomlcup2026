import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from combine_dec6 import *
from combine_dec6 import _load_split, _reproduce_real_final6

out = ROOT / 'analysis/late6'
v = Split('val')
day = moscow_day(v.ts)
early = day < day.min() + 2
y = v.y.numpy()
reg = ['pub_k4', 'priv_k7']
keys = {k: v.keys[k].to_numpy() for k in ('feed_id', 'item_id')}
if sys.argv[1] == 'fit':
    torch.set_num_threads(3)
    m, h, seg = v.m[v.code], v.h[v.code], v.seg[v.code]
    views = {r: _load_split(v.keys, v.code, m, seg, s) for r, s in {'fresh': 'val', **REGIMES}.items()}
    masked = np.where(early[v.code], y, 0)
    f = _reproduce_real_final6(
        views,
        v.fid,
        v.uid,
        v.ts,
        v.off,
        v.m,
        v.h,
        v.code,
        m,
        h,
        (v.uid[v.code] == 0).astype('float32'),
        v.seg,
        seg,
        masked,
    )
    np.savez(out / 'f6', **keys, **{r: f[r] for r in reg})
    sys.exit()


def aligned(path):
    with np.load(path) as f:
        for k, x in keys.items():
            np.testing.assert_array_equal(f[k], x)
        return {r: f[r] for r in reg}


base = aligned(out / 'f6.npz')
if sys.argv[1] in ('ease_v2', 'sc_ease'):
    import lightgbm as lgb
    from recipes_0400.v4_0410.quick_wins_d15.eval_d1_d2_d4_over_final6 import make_user_folds

    tag = sys.argv[1]
    df = pl.read_parquet(out / f'{tag}_feats_val.parquet')
    df = df.cast({k: v.keys.schema[k] for k in keys})
    X = (
        v.keys.select(list(keys))
        .with_row_index('_row')
        .join(df, on=list(keys), how='left', validate='1:1')
        .sort('_row')
        .drop('_row')
        .drop(list(keys))
        .to_numpy()
        .astype('float32')
    )
    assert np.isfinite(X).all()
    folds = make_user_folds(v.uid, v.fid, 5)
    init = {r: 1.5 * zfeed(v.code, base[r]) for r in reg}

    def dataset(mask, rs, ref=None):
        assert np.all(early[mask])
        rows = mask[v.code]
        return lgb.Dataset(
            np.tile(X[rows], (len(rs), 1)),
            label=np.tile(y[rows] > 0.5, len(rs)).astype(int),
            group=np.tile(np.diff(v.off)[mask], len(rs)),
            init_score=np.concatenate([init[r][rows] for r in rs]),
            reference=ref,
        )

    sc = tag == 'sc_ease'
    params = dict(
        objective='rank_xendcg',
        metric='ndcg',
        ndcg_eval_at=[10, 30],
        learning_rate=0.03,
        num_leaves=11,
        max_depth=4,
        min_child_samples=150 if sc else 120,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=5,
        reg_lambda=30 if sc else 25,
        num_threads=1,
        verbose=-1,
        seed=82,
    )
    d = np.zeros(len(y))
    for fk in range(5):
        tr = dataset(early & (folds != fk), reg)
        va = dataset(early & (folds == fk), reg[1:], tr)
        model = lgb.train(params, tr, 250, valid_sets=[va], callbacks=[lgb.early_stopping(30, verbose=False)])
        print(tag, fk, model.best_iteration, flush=True)
        d += model.predict(X, num_threads=1) / 5
    np.savez(out / tag, **keys, **dict.fromkeys(reg, d))
    sys.exit()

alt = aligned(ROOT / 'submissions/late6_f8_val.npz')
delta = sum(aligned(out / (tag + '.npz'))[reg[0]] for tag in ('ease_v2', 'sc_ease'))
mask = v.keep & ~early
uid = v.uid[mask]
_, cluster = np.unique(np.column_stack((uid, np.where(uid == 0, v.fid[mask], 0))), axis=0, return_inverse=True)
cluster = cluster.ravel()
counts = np.bincount(cluster)
raw = dict(feed_id=v.fid[mask], uid=uid, ts=v.ts[mask], cluster=cluster)
report = dict(
    early_feeds=int(early.sum()),
    late_scored=len(uid),
    anon=int((uid == 0).sum()),
    clusters=len(counts),
    ts=[int(v.ts.min()), int(v.ts[early].max()), int(v.ts[mask].min()), int(v.ts[mask].max())],
)
for r in reg:
    a, b = base[r], alt[r]
    metric = lambda s: ndcg_pessimistic_per_feed(v.code, y, s)[mask]
    ref = metric(a)
    raw[r + '_base'] = ref
    report[r] = dict(base=float(ref.mean()))
    variants = dict(
        pack=reorder(v, a),
        mid=np.where(v.seg[v.code] == 1, b, a),
        ease=1.5 * zfeed(v.code, a) + delta,
        full=score(v, a, b, delta),
    )
    for name, s in variants.items():
        diff = metric(s) - ref
        assert np.isfinite(diff).all()
        raw[r + '_' + name] = diff
        totals = np.bincount(cluster, weights=diff)
        rng = np.random.default_rng(6282)
        draws = []
        for _ in range(100):
            i = rng.integers(len(counts), size=(100, len(counts)))
            draws.extend(totals[i].sum(1) / counts[i].sum(1))
        report[r][name] = dict(
            delta=float(diff.mean()),
            ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
            ci_family=np.quantile(draws, [0.025 / 8, 1 - 0.025 / 8]).tolist(),
        )
np.savez_compressed(out / 'paired', **raw)
(out / 'report.json').write_text(json.dumps(report, indent=2))
