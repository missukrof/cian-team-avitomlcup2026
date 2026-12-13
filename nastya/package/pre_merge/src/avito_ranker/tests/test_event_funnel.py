import numpy as np
import polars as pl

from avito_ranker.extras import event_funnel as ef


def _feeds(rng, n=40, n_items=15, table_rows=30):
    rows = []
    for f in range(1, n + 1):
        h, m = int(rng.integers(0, 25)), int(rng.integers(1, 6))
        rows.append(
            {
                'feed_id': f,
                'user_id': int(rng.integers(0, 10)),
                'timestamp': int(rng.integers(0, 50)),
                'item_id': [int(v) for v in rng.integers(1, n_items, m)],
                'category_id': [int(v) for v in rng.integers(1, 3, m)],
                'item_id__embedding_idx': [int(v) for v in rng.integers(-1, table_rows, m)],
                'history__item_id': [int(v) for v in rng.integers(0, n_items, h)],
                'history__category_id': [int(v) for v in rng.integers(1, 3, h)],
                'history__event_type': [int(v) for v in rng.integers(1, 5, h)],
                'history__item_id__embedding_idx': [int(v) for v in rng.integers(-1, table_rows, h)],
            }
        )
    return pl.DataFrame(rows)


def test_pair_counts_equal_brute_force():
    rng = np.random.default_rng(0)
    feeds = _feeds(rng)
    got = ef.pair_counts(feeds)
    want = np.zeros((ef.NT, ef.NT), np.int64)
    for r in ef.latest_per_person(feeds).to_dicts():
        ev = {}
        for p, (i, t) in enumerate(zip(r['history__item_id'], r['history__event_type'])):
            if i > 0:
                ev.setdefault(i, []).append((p, t))
        for lst in ev.values():
            lst = sorted(lst)[: ef.CAP]
            for p1, t1 in lst:
                for p2, t2 in lst:
                    if p1 > p2 and t1 != t2:
                        want[t1, t2] += 1
    np.testing.assert_array_equal(got, want)


def test_depth_orders_a_planted_funnel():
    c = np.zeros((ef.NT, ef.NT), np.int64)
    c[1, 2], c[2, 1] = 90, 10
    c[2, 3], c[3, 2] = 80, 20
    d = ef.depth(c)
    assert d[1] < 0.5 < d[3] and d[1] < d[2] < d[3] and np.isnan(d[5])


def test_features_equal_brute_force():
    rng = np.random.default_rng(1)
    feeds = _feeds(rng)
    table = rng.integers(-127, 128, (30, 16)).astype(np.int8)
    deep = {3, 4}
    got = ef.features(feeds, table, deep)
    tn = table.astype(np.float64)
    tn /= np.linalg.norm(tn, axis=1, keepdims=True)
    k = 0
    for r in feeds.to_dicts():
        hist = {}
        for i, c, t, e in zip(
            r['history__item_id'],
            r['history__category_id'],
            r['history__event_type'],
            r['history__item_id__embedding_idx'],
        ):
            if i > 0:
                d = hist.setdefault(i, {'cat': c, 'emb': e, 'deep': False})
                d['deep'] |= t in deep
        share = np.mean([v['deep'] for v in hist.values()]) if hist else 0.0
        for i, c, e in zip(r['item_id'], r['category_id'], r['item_id__embedding_idx']):
            row = got.row(k, named=True)
            assert row['feed_id'] == r['feed_id'] and row['item_id'] == i
            incat = [v['deep'] for v in hist.values() if v['cat'] == c]
            assert np.isclose(row['fd_cat'], (np.mean(incat) - share) if incat else 0.0)
            assert np.isclose(row['fd_catn'], np.log1p(sum(incat)) if incat else 0.0)
            assert row['fd_has'] == float(any(v['deep'] for v in hist.values()))
            sd = [tn[e] @ tn[v['emb']] for v in hist.values() if v['deep'] and v['emb'] >= 0] if e >= 0 else []
            ss = [tn[e] @ tn[v['emb']] for v in hist.values() if not v['deep'] and v['emb'] >= 0] if e >= 0 else []
            assert np.isclose(row['fd_deep'], max(sd) if sd else 0.0, atol=1e-5)
            assert np.isclose(row['fd_shal'], max(ss) if ss else 0.0, atol=1e-5)
            assert np.isclose(row['fd_gap'], (max(sd) - max(ss)) if (sd and ss) else 0.0, atol=1e-5)
            k += 1
    assert k == got.height
