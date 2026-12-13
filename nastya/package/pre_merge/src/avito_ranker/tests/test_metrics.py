import numpy as np

from avito_ranker.metrics import ndcg_fast, ndcg_reference, per_feed_ndcg_fast


def _organizer_ndcg(feed, target, score):
    """NumPy check (pessimistic ties, full depth)."""
    feed, target, score = np.asarray(feed), np.asarray(target, float), np.asarray(score, float)
    order = np.argsort(feed, kind='stable')
    feed, target, score = feed[order], target[order], score[order]
    b = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1, len(feed)]
    vals = []
    for s, e in zip(b[:-1], b[1:]):
        labels = target[s:e]
        ranked = labels[np.lexsort((labels, -score[s:e]))]
        ideal = np.sort(labels)[::-1]
        d = 1 / np.log2(np.arange(e - s) + 2)
        den = ideal @ d
        vals.append((ranked @ d) / den if den else 1.0)
    return float(np.mean(vals))


def _random_problem(seed, n_feeds=200):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(5, 60, n_feeds)
    feed = np.repeat(np.arange(n_feeds) * 7 + 3, sizes)
    target = (rng.random(len(feed)) < 0.05).astype(int)
    score = rng.random(len(feed))
    return feed, target, score


def test_reference_matches_organizer_formula():
    feed, target, score = _random_problem(0)
    _, per = ndcg_reference(feed, target, score, ties='pessimistic')
    assert abs(per.mean() - _organizer_ndcg(feed, target, score)) < 1e-12


def test_fast_equals_reference_without_ties():
    feed, target, score = _random_problem(1)
    _, ref = ndcg_reference(feed, target, score, ties='random')
    assert abs(ndcg_fast(feed, target, score) - ref.mean()) < 1e-12


def test_perfect_and_worst_order():
    feed = np.array([1, 1, 1, 1, 2, 2, 2])
    target = np.array([0, 1, 0, 0, 1, 0, 0])
    best = np.array([0, 9, 0, 0, 9, 0, 0], float)
    assert ndcg_fast(feed, target, best) == 1.0
    worst = np.array([3, 0, 2, 1, 0, 2, 1], float)
    expected = np.mean([1 / np.log2(5), 1 / np.log2(4)])
    assert abs(ndcg_fast(feed, target, worst) - expected) < 1e-12


def test_row_order_invariance():
    feed, target, score = _random_problem(2)
    perm = np.random.default_rng(3).permutation(len(feed))
    a = per_feed_ndcg_fast(feed, target, score)
    b = per_feed_ndcg_fast(feed[perm], target[perm], score[perm])
    assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1])
