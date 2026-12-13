import numpy as np
import pytest
import torch

from avito_ranker.future_model import FEATURES, FUTURE_EXTRA, FUTURE_V3
from avito_ranker.nn.future_head import (
    FutureHead,
    a16_band,
    choose_lambda,
    clears_submit_bar,
    compare_families,
    covered_from_names,
    fit_heads,
    legal_view,
    load_heads,
    match_coverage,
    mean_residual,
    new_worlds_win,
    oof_residual,
    per_feed_ndcg,
    prepare_horizon,
    residual,
    save_heads,
    thin_to_coverage,
    train_from_cache,
    train_head,
)


def _panel(n, m, click, rng, future=0.0, present=0.0):
    x = rng.normal(0, 0.05, (n * m, 2)).astype(np.float32)
    y = np.zeros(n * m, np.float32)
    feed = np.repeat(np.arange(n), m)
    for i in range(n):
        j = i * m + click
        y[j] = 1.0
        x[j, 0] += present
        x[j, 1] += future
    return x, y, feed


def test_fresh_head_adds_nothing():
    head = FutureHead(4, 8)
    x = np.random.default_rng(0).normal(size=(12, 4)).astype(np.float32)
    assert np.all(residual(head, x, np.array([2, 3])) == 0.0)
    assert torch.count_nonzero(head.net[-1].weight) == 0
    assert torch.count_nonzero(head.net[-1].bias) == 0


def test_present_only_signal_cancels():
    rng = np.random.default_rng(1)
    x, y, feed = _panel(48, 4, click=2, rng=rng, future=0.0, present=5.0)
    x[:, 1] = 0.0
    head, _ = train_head(x, y, feed, np.array([1]), steps=30, batch_feeds=16, hidden=16, seed=1)
    assert np.max(np.abs(residual(head, x, np.array([1])))) == 0.0


def test_future_column_is_learned_and_present_noise_is_not():
    rng = np.random.default_rng(2)
    x, y, feed = _panel(80, 4, click=2, rng=rng, future=4.0, present=4.0)
    names = ['f5', 'next_df5']
    _, _, future_idx = legal_view(x, names)
    head, _ = train_head(x, y, feed, future_idx, steps=60, batch_feeds=20, hidden=32, lr=2e-2, seed=2)
    base = np.zeros(len(y))
    before, _ = per_feed_ndcg(base, y, feed)
    after, _ = per_feed_ndcg(base + residual(head, x, future_idx), y, feed)
    assert after.mean() > before.mean() + 0.25
    wiped = x.copy()
    wiped[:, future_idx] = 0.0
    assert np.max(np.abs(residual(head, wiped, future_idx))) < 1e-5


def test_legal_view_drops_shifted_families():
    names = ['f5', 'next_df5', FUTURE_EXTRA[0], FUTURE_V3[0]]
    x = np.ones((3, 4), np.float32)
    kept, kept_names, future_idx = legal_view(x, names)
    assert kept_names == ['f5', 'next_df5']
    assert kept.shape == (3, 2)
    assert future_idx.tolist() == [1]
    with pytest.raises(ValueError):
        legal_view(x[:, :1], ['chg_df5'])


def test_horizon_density():
    rng = np.random.default_rng(3)
    covered = np.ones(4000, dtype=bool)
    covered[:800] = False
    thinned = match_coverage(covered, 0.146, rng)
    assert abs(thinned.mean() - 0.146) < 0.02
    x = np.ones((4000, 2), np.float32)
    x[~covered, 1] = np.nan
    out = thin_to_coverage(x, np.array([1]), covered, 0.254, rng)
    assert abs(np.isfinite(out[:, 1]).mean() - 0.254) < 0.02
    assert np.allclose(out[:, 0], 1.0)
    same = prepare_horizon(x, np.array([1]), covered, None, seed=0)
    assert np.shares_memory(same, x)
    again = prepare_horizon(np.ones((4000, 2), np.float32), np.array([1]), np.ones(4000, bool), 'private', seed=9)
    twice = prepare_horizon(np.ones((4000, 2), np.float32), np.array([1]), np.ones(4000, bool), 'private', seed=9)
    assert np.array_equal(again, twice, equal_nan=True)
    assert abs(np.isfinite(again[:, 1]).mean() - 0.146) < 0.02
    with pytest.raises(ValueError):
        prepare_horizon(x, np.array([1]), covered, 'full', seed=0)


def test_oof_never_trains_on_the_scored_fold(monkeypatch):
    rng = np.random.default_rng(4)
    x, y, feed = _panel(12, 3, click=0, rng=rng, future=3.0)
    seen = []
    real = train_head

    def spy(*args, **kwargs):
        seen.append(set(np.unique(args[2])))
        return real(*args, **kwargs)

    monkeypatch.setattr('avito_ranker.nn.future_head.train_head', spy)
    out = oof_residual(x, y, feed, np.array([1]), n_folds=3, seeds=(0, 1), steps=1, batch_feeds=4, hidden=4)
    assert out.shape == (len(y),)
    assert np.isfinite(out).all()
    scored_folds = [set(np.unique(feed[feed % 3 == k])) for k in range(3)]

    for k, trained in enumerate(seen):
        assert scored_folds[k // 2].isdisjoint(trained)


def test_new_worlds_need_both_days():
    assert new_worlds_win((0.0010, 0.0008), (0.0002, 0.0001))
    assert not new_worlds_win((0.0003, 0.0003), (0.0001, 0.0001))
    assert not new_worlds_win((0.0020, -0.0003), (0.0, 0.0))


def test_cold_weight_only_when_it_beats_the_global_one_on_both_days():

    rows = []
    y, feed, day, cold, base, extra = [], [], [], [], [], []
    n = 0
    for day_b in (False, True):
        for is_cold, count in ((True, 8), (False, 24)):
            for _ in range(count):
                b = np.array([0.0, 1.0, 2.0, 3.0]) if is_cold else np.array([3.0, 0.0, 1.0, 2.0])
                e = np.array([5.0, 0.0, 0.0, 0.0]) if is_cold else np.array([-5.0, 0.0, 0.0, 0.0])
                yy = np.array([1.0, 0.0, 0.0, 0.0])
                y.append(yy)
                base.append(b)
                extra.append(e)
                feed.append(np.full(4, n))
                day.append(np.full(4, day_b))
                cold.append(np.full(4, is_cold))
                n += 1
    got = choose_lambda(
        np.concatenate(base),
        np.concatenate(extra),
        np.concatenate(y),
        np.concatenate(feed),
        np.concatenate(day),
        np.concatenate(cold),
    )
    assert got['lambda'] == [0.0, 0.0]
    assert got['use_cold']
    assert got['cold_lambda'] == [2.0, 2.0]
    assert got['day_A'] == pytest.approx(0.0)
    assert got['day_B'] == pytest.approx(0.0)

    flat = np.zeros_like(np.concatenate(extra))
    none = choose_lambda(
        np.concatenate(base), flat, np.concatenate(y), np.concatenate(feed), np.concatenate(day), np.concatenate(cold)
    )
    assert none['lambda'] == [0.0, 0.0]
    assert not none['use_cold']


def test_family_comparison_adopts_only_the_better_worlds():
    y = np.array([1.0, 0, 0, 1.0, 0, 0], np.float64)
    feed = np.array([0, 0, 0, 1, 1, 1])
    day = np.array([False, False, False, True, True, True])
    cold = np.zeros(6, dtype=bool)
    base = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
    helpful = np.array([3.0, 0.0, 0.0, 3.0, 0.0, 0.0])
    useless = np.zeros(6)
    adopted = compare_families(base, y, feed, day, cold, helpful, useless)
    assert adopted['adopt_new']
    rejected = compare_families(base, y, feed, day, cold, useless, helpful)
    assert not rejected['adopt_new']


def test_submit_bar_uses_the_low_end_of_the_forecast():
    lo, hi = a16_band(0.002)
    assert lo == pytest.approx(0.95 * 0.002 * 0.6)
    assert hi == pytest.approx(0.95 * 0.002 * 1.2)
    assert clears_submit_bar(0.01, top1_share=0.05)
    assert not clears_submit_bar(0.001, top1_share=0.30)


def test_heads_roundtrip_and_cache_columns(tmp_path):
    rng = np.random.default_rng(5)
    x, y, feed = _panel(24, 4, click=1, rng=rng, future=4.0)
    names = ['f5', 'next_df5']
    _, _, future_idx = legal_view(x, names)
    covered = np.ones(len(y), dtype=bool)
    heads = fit_heads(
        x,
        y,
        feed,
        future_idx,
        seeds=(0, 1),
        covered=covered,
        horizon='public',
        horizon_seed=7,
        steps=15,
        batch_feeds=8,
        hidden=8,
    )
    save_heads(tmp_path, heads, names)
    loaded, got_names = load_heads(tmp_path)
    assert got_names == names
    a = mean_residual(heads, x, future_idx)
    b = mean_residual(loaded, x, future_idx)
    assert np.allclose(a, b)

    wide = np.zeros((4, len(FEATURES)), np.float32)
    wide[0, FEATURES.index('next_lgap')] = np.nan
    kept, kept_names, idx = legal_view(wide, list(FEATURES))
    assert 'chg_df5' not in kept_names and 'next_df5_res' not in kept_names
    assert 'next_df5' in kept_names and 'next_lgap' in kept_names
    cov = covered_from_names(kept, kept_names)
    assert cov.tolist() == [False, True, True, True]
    assert set(kept_names[i] for i in idx) <= set(FEATURES) - set(FUTURE_EXTRA) - set(FUTURE_V3)


def test_train_from_cache_thins_and_drops_shifted_columns(tmp_path):
    rng = np.random.default_rng(6)
    n, m = 20, 4
    x = rng.normal(size=(n * m, len(FEATURES))).astype(np.float32)
    y = np.zeros(n * m, np.float32)
    feed = np.repeat(np.arange(n), m).astype(np.int64)
    for i in range(n):
        y[i * m] = 1.0
        x[i * m, FEATURES.index('next_df5')] += 3.0
    x[n * m // 2 :, FEATURES.index('next_lgap')] = np.nan
    np.savez(tmp_path / 'world_3.npz', X=x, y=y, feed=feed)
    info = train_from_cache(
        tmp_path, [3], tmp_path / 'heads', horizon='public', seeds=(0,), steps=2, hidden=4, batch_feeds=8
    )
    assert info['rows'] == n * m
    assert info['trained_covered'] < info['covered']
    assert 'chg_df5' not in info['features'] and 'next_df5' in info['features']
    heads, names = load_heads(tmp_path / 'heads')
    assert names == info['features'] and len(heads) == 1
