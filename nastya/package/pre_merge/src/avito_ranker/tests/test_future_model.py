import numpy as np
import polars as pl
import pytest

from avito_ranker import future_model as F

T = 1_790_000_000 - (1_790_000_000 + F.MSK) % F.DAY + 10 * 3600
H = 3600


def src_of(events):
    """events: (feed_id, ts, item_id, f4, f5)"""
    d = pl.DataFrame(events, schema=['feed_id', 'timestamp', 'item_id', 'f4', 'f5'], orient='row')
    s = F.make_source(d.with_columns(pl.col('f4').cast(pl.Float32), pl.col('f5').cast(pl.Float32)))
    d0 = (T + F.MSK) // F.DAY
    s.days = np.arange(d0 - 6, d0 + 12)
    return s


EVENTS = [
    (1, T, 7, 0.10, 1.0),
    (2, T, 7, 0.10, 1.0),
    (3, T + 600, 7, 0.10, 1.0),
    (4, T + 2 * H, 7, 0.11, 1.3),
    (5, T + 30 * H, 7, 0.20, 0.9),
    (6, T + 5 * F.DAY, 7, 0.30, 0.5),
    (7, T - 3 * H, 7, 0.09, 0.8),
    (8, T - 2 * F.DAY, 7, 0.05, 0.6),
    (9, T + H, 8, 0.5, 0.5),
]


def feats(src, ts=T, fut_end=None, past_start=None, item=7, f4=0.10, f5=1.0):
    fe = np.array([T + 10 * F.DAY if fut_end is None else fut_end])
    pst = np.array([-(1 << 40) if past_start is None else past_start])
    return {
        k: float(v[0])
        for k, v in F.row_features(
            src, np.array([item]), np.array([ts]), np.array([f4]), np.array([f5]), fe, pst
        ).items()
    }


def test_hand_features():
    s = src_of(EVENTS)
    f = feats(s, fut_end=T + 2 * F.DAY)
    assert (f['n_0_30m'], f['n_30m_6h'], f['n_6h_1d'], f['n_1d_4d']) == (1, 1, 0, 1)
    assert (
        f['next_lgap'] == pytest.approx(np.log(2.0))
        and f['next_df5'] == pytest.approx(0.3)
        and f['next_df4'] == pytest.approx(0.01)
    )
    assert f['next_night'] == 0.0
    assert f['next2_lgap'] == pytest.approx(np.log(30.0)) and f['next2_df5'] == pytest.approx(-0.1)
    assert f['last1d_lgap'] == pytest.approx(np.log(2.0)) and f['last4d_lgap'] == pytest.approx(np.log(30.0))
    assert f['last4d_df5'] == pytest.approx(-0.1, abs=1e-6)
    assert (f['n_past_1d'], f['n_past_1_4d']) == (1, 1)
    assert f['prev_lgap'] == pytest.approx(np.log(3.0)) and f['prev_df5'] == pytest.approx(0.2)
    assert f['fut_obs_h'] == pytest.approx(48.0) and f['past_obs_h'] == pytest.approx(96.0)


def test_caps_are_respected():
    s = src_of(EVENTS)
    f = feats(s, fut_end=T + H)
    assert (f['n_0_30m'], f['n_30m_6h'], f['n_1d_4d']) == (1, 0, 0)
    assert np.isnan(f['next_lgap']) and np.isnan(f['last1d_lgap']) and f['fut_obs_h'] == pytest.approx(1.0)
    g = feats(s, past_start=T - 4 * H)
    assert (g['n_past_1d'], g['n_past_1_4d']) == (1, 0) and g['past_obs_h'] == pytest.approx(4.0)
    far = feats(s, fut_end=T + 10 * F.DAY)
    assert (
        far['n_1d_4d'] == 1
        and far['last4d_lgap'] == pytest.approx(np.log(30.0))
        and far['fut_obs_h'] == pytest.approx(96.0)
    )


def test_future_changes_do_not_leak_into_present():
    s0 = src_of(EVENTS)
    s1 = src_of([e for e in EVENTS if e[1] <= T] + [(10, T + 3 * H, 7, 0.1, 9.0)])
    s2 = src_of([e for e in EVENTS if e[1] >= T] + [(11, T - 5 * H, 7, 0.1, -3.0)])
    a, b, c = feats(s0), feats(s1), feats(s2)
    for k in ('n_past_1d', 'n_past_1_4d', 'prev_lgap', 'prev_df5', 'past_obs_h'):
        assert a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])), k
    for k in F.FUTURE:
        assert a[k] == c[k] or (np.isnan(a[k]) and np.isnan(c[k])), k


def test_holes_are_not_observed_time():
    days = np.array([(T + F.MSK) // F.DAY, (T + F.MSK) // F.DAY + 2])
    a = np.array([T]), np.array([T + 3 * F.DAY])
    got = F.observed(a[0], a[1], days)[0] / 3600
    rest = 24 - 10
    assert got == pytest.approx(rest + 24)
    assert F.covered_days(np.array([0] * 1000 + [F.DAY] * 3 + [2 * F.DAY] * 900) - F.MSK).tolist() == [0, 2]


def test_counterfactual_equals_no_future():
    rows = pl.DataFrame(
        {
            'feed_id': [1],
            'timestamp': [T],
            'item_id': [7],
            'cat': [3],
            'f1': [0.1],
            'f2': [0.2],
            'f3': [0.3],
            'f4': [0.10],
            'f5': [1.0],
        }
    ).with_columns(pl.col('cat').cast(pl.Int16), *[pl.col(f'f{i}').cast(pl.Float32) for i in range(1, 6)])
    s = src_of(EVENTS)
    full = F.feature_frame(rows, s, np.array([T + 3 * F.DAY]), np.array([-(1 << 40)]))
    none = F.feature_frame(rows, s, np.array([T]), np.array([-(1 << 40)]))
    np.testing.assert_array_equal(np.nan_to_num(F.counterfactual(full), nan=-7), np.nan_to_num(none, nan=-7))
    assert not np.array_equal(np.nan_to_num(full, nan=-7), np.nan_to_num(none, nan=-7))


def test_horizon_draws_deterministic_and_in_range():
    h1, p1 = F.draw_horizons(10_000, np.random.default_rng([0, 3]))
    h2, p2 = F.draw_horizons(10_000, np.random.default_rng([0, 3]))
    assert np.array_equal(h1, h2) and np.array_equal(p1, p2)
    assert h1.min() == 0 and h1.max() == F.MAX_FUT and p1.min() == 0 and p1.max() <= F.MAX_PAST
    assert abs((h1 == 0).mean() - F.P_H0) < 0.02 and abs((h1 == F.MAX_FUT).mean() - F.P_HFULL) < 0.02


def synthetic_world(seed, planted, n_feeds=6000, n_items=1500, per_feed=12):
    rng = np.random.default_rng(seed)
    ts = np.sort(rng.integers(T, T + 3 * F.DAY, n_feeds))
    pop = rng.pareto(1.5, n_items) + 1
    pop /= pop.sum()
    rows = []
    for f in range(n_feeds):
        items = rng.choice(n_items, per_feed, replace=False, p=pop)
        click = rng.random(per_feed) < 0.03
        for it, c in zip(items, click):
            rows.append((f, int(ts[f]), int(it), int(c)))
    d = pl.DataFrame(rows, schema=['feed_id', 'timestamp', 'item_id', 'target'], orient='row').sort(
        ['timestamp', 'feed_id']
    )
    it = d['item_id'].to_numpy()
    tt = d['timestamp'].to_numpy()
    tg = d['target'].to_numpy()
    f5 = np.zeros(len(d))
    level = np.full(n_items, 0.5)
    last = np.full(n_items, T, np.int64)
    for r in range(len(d)):
        i = it[r]
        level[i] = max(0.0, level[i] - 0.02 * (tt[r] - last[i]) / 3600)
        last[i] = tt[r]
        f5[r] = level[i]
        if planted and tg[r]:
            level[i] += 0.2
    return d.with_columns(
        pl.Series('f5', f5, pl.Float32),
        pl.lit(0.5, pl.Float32).alias('f4'),
        *[pl.lit(0.1, pl.Float32).alias(f'f{i}') for i in (1, 2, 3)],
        pl.lit(2, pl.Int16).alias('cat'),
        pl.col('item_id').cast(pl.Int64),
        pl.col('timestamp').cast(pl.Int64),
        pl.col('feed_id').cast(pl.Int64),
        pl.col('target').cast(pl.Int8),
    )


def planted_auc(planted):
    import subprocess
    import sys
    from pathlib import Path

    code = f"""
import numpy as np, lightgbm as lgb, sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
from test_future_model import synthetic_world, F
worlds = [synthetic_world(s, {planted}) for s in range(3)]
data_end = max(int(w["timestamp"].max()) for w in worlds)
parts = [F.world_features(w, data_end, 0, i, None) for i, w in enumerate(worlds)]
X = np.concatenate([p[0] for p in parts[:2]]); y = np.concatenate([p[1] for p in parts[:2]])
ip = [F.FEATURES.index(c) for c in F.PRESENT]
prm = dict(F.PARAMS, min_data_in_leaf=50, num_leaves=15)
B = lgb.train(prm, lgb.Dataset(X[:, ip], y, feature_name=F.PRESENT), 60)
A = lgb.train(prm, lgb.Dataset(X, y, feature_name=F.FEATURES, init_score=B.predict(X[:, ip], raw_score=True)), 60)
Xr, yr, _, _ = parts[2]
adj = A.predict(Xr, raw_score=True) - A.predict(F.counterfactual(Xr), raw_score=True)
cov = np.isfinite(Xr[:, F.FEATURES.index("next_df5")])
pos, neg = adj[cov & (yr > 0)], adj[cov & (yr == 0)]
print((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
"""
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, '-c', code],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=600,
        env={'PYTHONPATH': str(root), 'PATH': '/usr/bin:/bin'},
    )
    assert r.returncode == 0, r.stderr[-2000:]
    return float(r.stdout.strip().splitlines()[-1])


def test_planted_signal_found_and_null_stays_null():
    assert planted_auc(True) > 0.65
    assert abs(planted_auc(False) - 0.5) < 0.06


def test_first_f5_change_and_its_bracket():
    s = src_of(EVENTS)
    f = feats(s, fut_end=T + 2 * F.DAY)
    assert f['chg_lgap'] == pytest.approx(np.log(2.0)) and f['chg_df5'] == pytest.approx(0.3)
    assert f['chg_lo_lgap'] == pytest.approx(np.log(600 / 3600)) and f['n_unchanged'] == 1 and f['chg_night'] == 0.0
    g = feats(s, fut_end=T + F.HOUR if hasattr(F, 'HOUR') else T + 3600)
    assert np.isnan(g['chg_lgap']) and np.isnan(g['chg_df5']) and g['n_unchanged'] == 1
    z = feats(s, fut_end=T)
    assert np.isnan(z['chg_lgap']) and z['n_unchanged'] == 0


def test_feed_context_of_changes_and_its_counterfactual():
    rows = pl.DataFrame(
        {
            'feed_id': [1, 1],
            'timestamp': [T, T],
            'item_id': [7, 8],
            'cat': [3, 3],
            'f1': [0.1, 0.1],
            'f2': [0.2, 0.2],
            'f3': [0.3, 0.3],
            'f4': [0.10, 0.5],
            'f5': [1.0, 0.5],
        }
    ).with_columns(pl.col('cat').cast(pl.Int16), *[pl.col(f'f{i}').cast(pl.Float32) for i in range(1, 6)])
    s = src_of(EVENTS + [(12, T + 5 * H, 8, 0.5, 0.7)])
    X = F.feature_frame(rows, s, np.array([T + 2 * F.DAY] * 2), np.array([-(1 << 40)] * 2))
    c = {n: X[:, F.FEATURES.index(n)] for n in ('chg_df5', 'ctx_chg_df5', 'dev_chg_df5', 'ctx_chg_share')}
    assert c['chg_df5'] == pytest.approx([0.3, 0.2]) and c['ctx_chg_df5'] == pytest.approx([0.25, 0.25])
    assert c['dev_chg_df5'] == pytest.approx([0.05, -0.05]) and c['ctx_chg_share'] == pytest.approx([1.0, 1.0])
    none = F.feature_frame(rows, s, np.array([T, T]), np.array([-(1 << 40)] * 2))
    np.testing.assert_array_equal(np.nan_to_num(F.counterfactual(X), nan=-7), np.nan_to_num(none, nan=-7))


def test_test_horizons_do_not_depend_on_input_order():
    ts = np.array([5, 1, 9, 3, 7]) * 3600 + F.PUBLIC_TS - 4 * 3600
    a, b = F.test_horizons(ts, F.PUBLIC_TS + 10 * 3600), F.test_horizons(ts[::-1].copy(), F.PUBLIC_TS + 10 * 3600)
    for k in ('test', 'public', 'private'):
        assert np.array_equal(a[k], b[k])


def test_catboost_learner_and_ensemble_of_increments(tmp_path):
    import importlib.util

    if importlib.util.find_spec('catboost') is None:
        pytest.skip('catboost not installed')
    import subprocess
    import sys
    from pathlib import Path

    code = f"""
import json, numpy as np, sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
from pathlib import Path
from test_future_model import synthetic_world, F
cache, out1, out2 = Path({str(tmp_path)!r}) / 'c', Path({str(tmp_path)!r}) / 'cb', Path({str(tmp_path)!r}) / 'lgb'
cache.mkdir()
worlds = [synthetic_world(s, True) for s in range(3)]
de = max(int(w['timestamp'].max()) for w in worlds)
for i, w in enumerate(worlds):
    X, y, fd, _ = F.world_features(w, de, 0, i, None)
    np.savez(cache / f'world_{{i}}.npz', X=X, y=y, feed=fd.astype(np.int64), meta=np.array(json.dumps({{}})))
F.fit_models_cb(cache, out1, F.FEATURES_OWN, (0,), (1,), (2,), {{'depth': 4, 'verbose': 0}}, rounds=80, log=lambda m: None)
F.fit_models(cache, out2, F.FEATURES_OWN, (0,), (1,), (2,), {{'num_leaves': 15, 'min_data_in_leaf': 50}}, rounds=80, log=lambda m: None)
cb, lg = F.load_models(out1), F.load_models(out2)
assert type(cb[1]).__name__ == 'CbBooster' and cb[1].feature_name() == F.FEATURES_OWN
X, y, fd = F.load_worlds(cache, [2])
a, b = F.increment(cb[1], X), F.increment(lg[1], X)
e = F.increment(F.EnsembleA([cb[1], lg[1]]), X)
assert np.allclose(e, (a + b) / 2)
cov = np.isfinite(X[:, F.FEATURES.index('chg_df5')])
pos, neg = a[cov & (y > 0)], a[cov & (y == 0)]
print((pos[:, None] > neg[None, :]).mean())
"""
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, '-c', code],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=900,
        env={'PYTHONPATH': str(root), 'PATH': '/usr/bin:/bin'},
    )
    assert r.returncode == 0, r.stderr[-3000:]
    assert float(r.stdout.strip().splitlines()[-1]) > 0.65


def test_feed_context_is_computed_on_the_whole_feed_before_subsampling():
    w = synthetic_world(5, True, n_feeds=800)
    de = int(w['timestamp'].max())
    Xf, yf, ff, itf = F.world_features(w, de, 0, 3, None)
    Xs, ys, fs, its = F.world_features(w, de, 0, 3, 0.1)
    assert len(ys) < len(yf) and ys.sum() == yf.sum()
    full = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(ff, itf))}
    idx = np.array([full[(int(a), int(b))] for a, b in zip(fs, its)])
    np.testing.assert_array_equal(np.nan_to_num(Xs, nan=-7), np.nan_to_num(Xf[idx], nan=-7))


def test_background_drift_and_residuals():
    ev = []
    for it in range(200):
        for k in range(6):
            ev.append((it * 10 + k, T + k * 2 * H, it, 0.1, 0.6 - 0.02 * k))
    ev.append((9001, T, 999, 0.1, 0.6))
    ev.append((9002, T + 2 * H, 999, 0.1, 0.6 - 0.02 + 0.2))
    s = src_of(ev)
    a = F.bg_between(s, 'drift', np.array([0]), F.f5_level([0.6]), np.array([float(T)]), np.array([float(T + 4 * H)]))
    assert a[0] == pytest.approx(-0.04, abs=0.004)
    half = F.bg_between(
        s, 'drift', np.array([0]), F.f5_level([0.6]), np.array([float(T)]), np.array([float(T + 30 * 60)])
    )
    assert half[0] == pytest.approx(-0.005, abs=0.001)
    assert np.isnan(F.bg_between(s, 'drift', np.array([0]), np.array([2]), np.array([1.0]), np.array([np.nan]))[0])
    f_click = feats(s, item=999, f5=0.6, f4=0.1, fut_end=T + 3 * H)
    f_plain = feats(s, item=5, f5=0.6, f4=0.1, fut_end=T + 3 * H)
    assert f_click['next_df5_res'] == pytest.approx(0.2, abs=0.01) and f_click['chg_df5_res'] == pytest.approx(
        0.2, abs=0.01
    )
    assert abs(f_plain['next_df5_res']) < 0.01
    assert f_plain['bg_exp_win'] == pytest.approx(-0.03, abs=0.004) and f_plain['bg_haz_win'] > 0
    z = feats(s, item=5, f5=0.6, f4=0.1, fut_end=T)
    assert z['bg_exp_win'] == 0 and z['bg_haz_win'] == 0 and np.isnan(z['next_df5_res']) and np.isnan(z['bg_haz_chg'])


def test_horizon_draw_from_the_test_horizons():
    hz = np.array([3600, 7200, 3 * F.DAY])
    h, p = F.draw_horizons(5000, np.random.default_rng(0), hz)
    assert set(np.unique(h)) <= {0, 3600, 7200, 3 * F.DAY} and abs((h == 0).mean() - F.P_H0) < 0.02


def test_fx_inputs_are_out_of_fold_and_cover_the_store(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    code = f"""
import json, numpy as np, polars as pl, sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
from pathlib import Path
from test_future_model import synthetic_world, F
root = Path({str(tmp_path)!r})
def write(split, d):
    g = d.group_by(["feed_id", "timestamp"], maintain_order=True).agg(pl.col("item_id"), pl.col("cat").cast(pl.Int8).alias("category_id"),
        *[pl.col(f"f{{i}}") for i in range(1, 6)], *([pl.col("target")] if "target" in d.columns else []))
    p = root / split / "impressions"; p.mkdir(parents=True)
    g.with_columns(pl.col("feed_id").cast(pl.Int32), pl.col("timestamp").cast(pl.Int32)).write_parquet(p / "part-0.parquet")
    return [p / "part-0.parquet"]
tr = synthetic_world(0, True, n_feeds=3000)
va = synthetic_world(1, True, n_feeds=600).with_columns(pl.col("feed_id") + 100000, pl.col("timestamp") + 4 * F.DAY)
te = synthetic_world(2, True, n_feeds=900).with_columns(pl.col("feed_id") + 200000, pl.col("timestamp") + 6 * F.DAY)
ftr, fva, fte = write("train", tr), write("val", va), write("test", te.drop("target"))
RATE = 6
F.build_worlds(ftr, root / "cache", RATE, tuple(range(RATE)), (), 0.5, 0, log=lambda m: None)
dirs = []
for k in range(3):
    ws = [w for w in range(RATE) if w % 3 != k]
    F.fit_models(root / "cache", root / f"m{{k}}", F.FEATURES_V1, ws[:-1], ws[-1:], (), {{"num_leaves": 7, "min_data_in_leaf": 20}},
                 rounds=30, log=lambda m: None)
    dirs.append(root / f"m{{k}}")
keys = root / "keys.parquet"
tr.filter(pl.col("target") > 0).vstack(tr.filter(pl.col("target") == 0).sample(fraction=0.3, seed=0)).select("feed_id", "item_id") \\
  .write_parquet(keys)
out = root / "fx"
info = F.fx_inputs(ftr, fva, fte, dirs, out, keys, rate=RATE, workers=2, log=lambda m: None)
got = pl.read_parquet(sorted((out / "train").glob("*.parquet")))
k = pl.read_parquet(keys)
assert got.height == k.height and got.join(k, on=["feed_id", "item_id"], how="anti").height == 0
w = 4
d = pl.read_parquet(out / "train" / f"world_{{w:02d}}.parquet")
rows = F.read_split_rows(ftr, pl.col("feed_id") % RATE == w)
args = lambda m: (ftr, w, RATE, str(m), F.test_horizons(te.select("feed_id", "timestamp").unique()["timestamp"].to_numpy(),
                  int(te["timestamp"].max()))["test"], 0, keys, int(tr["timestamp"].max()), str(root / "re"))
(root / "re").mkdir()
F._fx_world(args(dirs[w % 3])); same = pl.read_parquet(root / "re" / f"world_{{w:02d}}.parquet")
F._fx_world(args(dirs[(w + 1) % 3])); other = pl.read_parquet(root / "re" / f"world_{{w:02d}}.parquet")
assert np.allclose(same["adj"].to_numpy(), d["adj"].to_numpy()) and not np.allclose(other["adj"].to_numpy(), d["adj"].to_numpy())
v = pl.read_parquet(out / "val" / "fm.parquet")
assert v.height == va.height and set(v.columns) == {{"feed_id", "item_id", "adj", "cov", "obs"}}
print("ok", info["train"]["rows"])
"""
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, '-c', code],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=900,
        env={'PYTHONPATH': str(root), 'PATH': '/usr/bin:/bin'},
    )
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stdout.strip().splitlines()[-1].startswith('ok')


def test_fx_unique_keys_averages_conflicting_duplicates():
    import polars as pl
    from avito_ranker.future_model import fx_unique_keys

    d = pl.DataFrame(
        {
            'feed_id': [1, 1, 1, 2],
            'item_id': [5, 7, 5, 5],
            'adj': [0.2, 0.3, 0.4, 0.1],
            'cov': [1.0, 0.0, 1.0, 0.0],
            'obs': [2.0, 3.0, 2.0, 1.0],
        },
        schema_overrides={'adj': pl.Float32, 'cov': pl.Float32, 'obs': pl.Float32},
    )
    u = fx_unique_keys(d)
    assert u.columns == d.columns and u.schema == d.schema
    assert u.select('feed_id', 'item_id').rows() == [(1, 5), (1, 7), (2, 5)]
    assert abs(u['adj'][0] - 0.3) < 1e-6 and u['cov'][0] == 1.0 and u['adj'][1] == d['adj'][1]
    clean = d.unique(subset=['feed_id', 'item_id'], keep='first', maintain_order=True)
    assert fx_unique_keys(clean).equals(clean)


def test_v1res_feature_set_swaps_raw_future_f5_changes_for_background_residuals():
    from avito_ranker.future_model import ALL_FUTURE, FEATURES, FEATURES_V1, FEATURES_V1RES, PRESENT, counterfactual

    assert FEATURES_V1RES[: len(PRESENT)] == PRESENT and set(FEATURES_V1RES) <= set(FEATURES)
    fut = [c for c in FEATURES_V1RES if c in ALL_FUTURE]
    assert not {'next_df5', 'next2_df5', 'last1d_df5', 'last4d_df5'} & set(fut)
    assert {'next_df5_res', 'last1d_df5_res', 'last4d_df5_res', 'next_df4', 'next_lgap', 'fut_obs_h'} <= set(fut)
    assert len(FEATURES_V1RES) == len(FEATURES_V1) - 1
    X = np.arange(2 * len(FEATURES_V1RES), dtype=np.float64).reshape(2, -1) + 1.0
    Z = counterfactual(X, FEATURES_V1RES)
    for i, c in enumerate(FEATURES_V1RES):
        assert (Z[:, i] == X[:, i]).all() if c in PRESENT else (np.isnan(Z[:, i]).all() or (Z[:, i] == 0).all())


def test_fm_t_thresholds_match_brute_force():
    import numpy as np
    import polars as pl

    from avito_ranker.future_model import FEATURES, FEATURES_T, FUTURE_T, counterfactual, make_source, row_features

    rng = np.random.default_rng(3)
    n = 400
    rows = pl.DataFrame(
        {
            'feed_id': np.arange(n),
            'timestamp': (1_700_000_000 + rng.integers(0, 20_000, n) * 7).astype(np.int64),
            'item_id': rng.integers(0, 25, n).astype(np.int64),
            'f4': rng.random(n),
            'f5': np.round(rng.random(n), 2),
        }
    )
    src = make_source(rows)
    ts, item, f5 = rows['timestamp'].to_numpy(), rows['item_id'].to_numpy(), rows['f5'].to_numpy()
    fut_end = ts + rng.integers(0, 40_000, n)
    out = row_features(src, item, ts, rows['f4'].to_numpy(), f5, fut_end, ts - 10_000)
    for name, gap in (('next10', 600), ('next60', 3600)):
        for i in range(n):
            cand = rows.filter(
                (pl.col('item_id') == item[i])
                & (pl.col('timestamp') >= ts[i] + gap)
                & (pl.col('timestamp') <= fut_end[i])
            )
            cand = cand.sort(['timestamp', 'feed_id'])
            if cand.height == 0:
                assert np.isnan(out[f'{name}_df5'][i]) and np.isnan(out[f'{name}_lgap'][i])
            else:
                assert np.isclose(out[f'{name}_df5'][i], cand['f5'][0] - f5[i])
                assert np.isclose(out[f'{name}_lgap'][i], np.log((cand['timestamp'][0] - ts[i]) / 3600.0))
    assert FEATURES_T[-4:] == FUTURE_T and FEATURES[-4:] == FUTURE_T
    X = np.ones((2, len(FEATURES_T)), np.float32)
    Z = counterfactual(X, FEATURES_T)
    assert np.isnan(Z[:, [FEATURES_T.index(c) for c in FUTURE_T]]).all()
