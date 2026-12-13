import numpy as np
import polars as pl

from avito_ranker.config import FeatureConfig
from avito_ranker.features import FeedArrays, compute_feed_features, feature_names


def _feed(rng, M=12, H=30, n_emb=100):
    return FeedArrays(
        items=rng.integers(1, 10**6, M),
        category=rng.integers(1, 6, M).astype(np.int16),
        emb_idx=np.where(rng.random(M) < 0.1, -1, rng.integers(0, n_emb, M)),
        user=rng.integers(-127, 127, 128).astype(np.float32),
        hist_items=rng.integers(1, 10**6, H),
        hist_category=rng.integers(1, 6, H).astype(np.int16),
        hist_event_type=rng.integers(0, 11, H).astype(np.int16),
        hist_emb_idx=np.where(rng.random(H) < 0.1, -1, rng.integers(0, n_emb, H)),
        floats={k: rng.random(M).astype(np.float32) for k in ('f1', 'f2', 'f3', 'f4', 'f5')},
    )


def test_all_features_present_and_finite():
    rng = np.random.default_rng(0)
    emb = rng.integers(-127, 127, (100, 128)).astype(np.int8)
    cfg = FeatureConfig()
    out = compute_feed_features(_feed(rng), emb, cfg)
    base = {'f1', 'f2', 'f3', 'f4', 'f5', 'category_id'}
    assert set(feature_names(cfg)) - base == set(out)
    for v in out.values():
        assert v.dtype == np.float32 and np.isfinite(v).all() and len(v) == 12


def test_candidate_permutation_equivariance():
    rng = np.random.default_rng(1)
    emb = rng.integers(-127, 127, (100, 128)).astype(np.int8)
    cfg = FeatureConfig()
    fa = _feed(rng)
    perm = rng.permutation(len(fa.items))
    fb = FeedArrays(
        fa.items[perm],
        fa.category[perm],
        fa.emb_idx[perm],
        fa.user,
        fa.hist_items,
        fa.hist_category,
        fa.hist_event_type,
        fa.hist_emb_idx,
        {k: v[perm] for k, v in fa.floats.items()},
    )
    a, b = compute_feed_features(fa, emb, cfg), compute_feed_features(fb, emb, cfg)
    for k in a:
        assert np.allclose(a[k][perm], b[k], atol=1e-5), k


def test_v1_features_present_finite_and_equivariant():
    rng = np.random.default_rng(4)
    emb = rng.integers(-127, 127, (100, 128)).astype(np.int8)
    cfg = FeatureConfig(version='v1')
    fa = _feed(rng, M=20, H=40)
    out = compute_feed_features(fa, emb, cfg)
    assert set(feature_names(cfg)) - {'f1', 'f2', 'f3', 'f4', 'f5', 'category_id'} == set(out)
    for v in out.values():
        assert v.dtype == np.float32 and np.isfinite(v).all() and len(v) == 20

    assert out['cos_ui_pct'].min() == 0 and out['cos_ui_pct'].max() == 1
    assert np.isclose(out['cos_ui_pct'].sum(), np.linspace(0, 1, 20).sum())
    assert abs(out['cos_ui_z'].mean()) < 1e-5 and out['emb_hist_max_w_gap'].min() == 0

    hc = fa.hist_category
    run0 = int(np.argmax(hc != hc[0])) if (hc != hc[0]).any() else len(hc)
    assert out['sess0_len'][0] == run0 and out['sess_cnt'][0] >= 1
    assert (out['emb_hist_et1_max'] <= out['emb_hist_max'] + 1e-6).all()
    perm = rng.permutation(20)
    fb = FeedArrays(
        fa.items[perm],
        fa.category[perm],
        fa.emb_idx[perm],
        fa.user,
        fa.hist_items,
        fa.hist_category,
        fa.hist_event_type,
        fa.hist_emb_idx,
        {k: v[perm] for k, v in fa.floats.items()},
    )
    b = compute_feed_features(fb, emb, cfg)
    for k in out:
        assert np.allclose(out[k][perm], b[k], atol=1e-5), k


def test_v1_empty_history_still_normalises():
    rng = np.random.default_rng(5)
    emb = rng.integers(-127, 127, (100, 128)).astype(np.int8)
    out = compute_feed_features(_feed(rng, H=0), emb, FeatureConfig(version='v1'))
    assert out['sess0_len'].max() == 0 and np.isfinite(out['f1_z']).all() and out['cos_ui_pct'].max() == 1.0


def test_empty_history_is_zero():
    rng = np.random.default_rng(2)
    emb = rng.integers(-127, 127, (100, 128)).astype(np.int8)
    fa = _feed(rng, H=0)
    out = compute_feed_features(fa, emb, FeatureConfig())
    assert out['hist_len'].max() == 0 and out['emb_hist_max'].max() == 0 and out['hist_cat_et1'].max() == 0
    assert np.isfinite(out['cos_ui']).all()


def test_average_rank_ignores_float_noise_between_identical_values():

    from avito_ranker.features import _average_rank

    base = np.array([0.81, 0.35, 0.81, 0.62, 0.35, 0.99], dtype=np.float32)
    noisy = base.copy()
    noisy[2] = np.nextafter(noisy[2], np.float32(1))
    noisy[4] = np.nextafter(noisy[4], np.float32(0))
    r = _average_rank(noisy.astype(np.float64))
    np.testing.assert_array_equal(r, [3.5, 0.5, 3.5, 2.0, 0.5, 5.0])
    np.testing.assert_array_equal(r, _average_rank(base.astype(np.float64)))
    big = np.array([2.0e5, 2.0e5 + 0.01, 1.0e5])
    np.testing.assert_array_equal(_average_rank(big), [1.5, 1.5, 0.0])
    np.testing.assert_array_equal(_average_rank(np.array([0.1, 0.3, 0.2])), [0.0, 2.0, 1.0])
    assert len(_average_rank(np.zeros(0))) == 0


def _toy_impressions(path, n_feeds, seed, n_emb=60):
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(n_feeds):
        M, H = int(rng.integers(5, 12)), int(rng.integers(0, 20))
        rows.append(
            {
                'feed_id': 1000 * seed + f,
                'timestamp': 1_790_000_000 + f,
                'user_id': int(rng.integers(0, 50)),
                'user_embedding': rng.integers(-127, 127, 128).astype(np.int8).tolist(),
                'item_id': rng.integers(1, 10**6, M).tolist(),
                'category_id': rng.integers(1, 6, M).astype(np.int8).tolist(),
                **{k: rng.random(M).astype(np.float32).tolist() for k in ('f1', 'f2', 'f3', 'f4', 'f5')},
                'item_id__embedding_idx': rng.integers(-1, n_emb, M).tolist(),
                'target': (rng.random(M) < 0.2).astype(np.int8).tolist(),
                'pos': np.sort(rng.choice(300, M, replace=False)).tolist(),
                'history__item_id': rng.integers(1, 10**6, H).tolist(),
                'history__category_id': rng.integers(1, 6, H).astype(np.int8).tolist(),
                'history__event_type': rng.integers(0, 11, H).astype(np.int8).tolist(),
                'history__event_source': rng.integers(0, 5, H).astype(np.int8).tolist(),
                'history__item_id__embedding_idx': rng.integers(-1, n_emb, H).tolist(),
            }
        )
    pl.DataFrame(rows).write_parquet(path)


def test_parallel_feature_workers_match_serial_and_do_not_hang(tmp_path):

    from avito_ranker.features import _run_files

    files = []
    for s in range(3):
        _toy_impressions(tmp_path / f'part-{s}.parquet', 15, s)
        files.append(tmp_path / f'part-{s}.parquet')
    pl.DataFrame({'x': [1]}).sum()
    emb = np.random.default_rng(9).integers(-127, 127, (60, 128)).astype(np.int8)
    cfg = FeatureConfig(version='v1')
    serial = pl.concat(_run_files(files, emb, None, cfg, 3, 0, workers=1))
    parallel = pl.concat(_run_files(files, emb, None, cfg, 3, 0, workers=2))
    assert serial.height > 0 and serial.equals(parallel)
