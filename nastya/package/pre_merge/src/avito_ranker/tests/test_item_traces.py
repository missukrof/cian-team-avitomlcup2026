import numpy as np
import polars as pl
import pytest

from avito_ranker.extras import item_traces as it


def _feeds(rng, n_feeds=60, n_users=12, n_items=25):
    rows = []
    for f in range(1, n_feeds + 1):
        m, h = int(rng.integers(1, 7)), int(rng.integers(0, 20))
        rows.append(
            {
                'feed_id': f,
                'user_id': int(rng.integers(0, n_users)),
                'timestamp': int(rng.integers(0, 8)) * 128,
                'item_id': [int(v) for v in rng.integers(1, n_items, m)],
                'category_id': [int(v) for v in rng.integers(1, 4, m)],
                'item_id__embedding_idx': [int(v) for v in rng.integers(-1, 40, m)],
                'history__item_id': [int(v) for v in rng.integers(0, n_items, h)],
                'history__category_id': [int(v) for v in rng.integers(1, 4, h)],
                'history__event_type': [int(v) for v in rng.integers(1, 3, h)],
                'history__event_source': [int(v) for v in rng.integers(1, 3, h)],
                'history__item_id__embedding_idx': [int(v) for v in rng.integers(-1, 40, h)],
            }
        )
    return pl.DataFrame(
        rows,
        schema_overrides={
            'category_id': pl.List(pl.Int8),
            'history__category_id': pl.List(pl.Int8),
            'history__event_type': pl.List(pl.Int8),
            'history__event_source': pl.List(pl.Int8),
        },
    )


def _brute(feeds: pl.DataFrame, cl: dict, key: str, trace: str, causal: bool):
    """per candidate row (feed order, then list order): distinct other users with the trace on the key"""
    recs = feeds.to_dicts()
    person = {r['feed_id']: (r['user_id'] if r['user_id'] != 0 else -r['feed_id']) for r in recs}
    k = (lambda i: i) if key == 'it' else (lambda i: cl.get(i))
    traces = []
    for r in recs:
        u, t = person[r['feed_id']], r['timestamp']
        if trace == 'x':
            traces += [(u, k(i), t) for i in r['item_id']]
        else:
            for p, (i, e, s) in enumerate(
                zip(r['history__item_id'], r['history__event_type'], r['history__event_source'])
            ):
                if i == 0:
                    continue
                clk = e == 1 and s == 1
                if trace == 'h' or (trace == 'h1' and clk) or (trace == 'h1r' and clk and p < it.RECENT):
                    traces.append((u, k(i), t))
    out = []
    for r in recs:
        u, t = person[r['feed_id']], r['timestamp']
        for i in r['item_id']:
            users = {tu for tu, tk, tt in traces if tk == k(i) and tu != u and (tt < t or not causal)}
            out.append(len(users))
    return np.array(out)


@pytest.mark.parametrize('seed', [0, 1])
def test_raw_counts_equal_brute_force(seed):
    rng = np.random.default_rng(seed)
    feeds = _feeds(rng)
    cand, hist = it.tables(feeds)
    uni = it.universe(cand, hist)
    cl = pl.DataFrame({'item_id': uni['item_id'], 'cl': (uni['item_id'] % 7).cast(pl.Int64)})
    got = it.raw_counts(cand, hist, cl)
    assert got.height == cand.height and got['feed_id'].to_list() == cand['feed_id'].to_list()
    cmap = dict(zip(cl['item_id'].to_list(), cl['cl'].to_list()))
    for key in it.KEYS:
        for tr in it.TRACES:
            for v, causal in (('c', True), ('w', False)):
                np.testing.assert_array_equal(
                    got[f'{v}_{tr}_{key}'].to_numpy(), _brute(feeds, cmap, key, tr, causal), err_msg=f'{v}_{tr}_{key}'
                )


def test_distinct_user_counts_strict_time_and_self():
    ev = pl.DataFrame({'user': [1, 1, 2, 3, 3], 'key': [9, 9, 9, 9, 8], 'ts': [5, 1, 3, 3, 0]})
    q = pl.DataFrame({'user': [1, 2, 4, 3], 'key': [9, 9, 9, 8], 'ts': [3, 4, 3, 0]})

    assert list(it.distinct_user_counts(ev, q, causal=True)) == [0, 2, 1, 0]
    assert list(it.distinct_user_counts(ev, q, causal=False)) == [2, 2, 3, 0]


def test_clusters_recover_planted_groups_and_split_giants():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(5, 32))
    grp = [b + 0.02 * rng.normal(size=(4, 32)) for b in base]
    other = rng.normal(size=(30, 32))
    x = np.vstack(grp + [other])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    lab = it.clusters_of(x, thr=0.95, device='cpu')
    for g in range(5):
        assert len(set(lab[g * 4 : (g + 1) * 4])) == 1
    assert len(set(lab[:20])) == 5
    assert len(set(lab[20:])) == 30 and not set(lab[20:]) & set(lab[:20])

    t = np.linspace(0, 1.2, 60)
    chain = np.stack([np.cos(t), np.sin(t)] + [np.zeros_like(t)] * 6, 1)
    lab2 = it.clusters_of(chain, thr=0.95, max_size=10, device='cpu')
    assert np.bincount(lab2).max() <= 10


def test_eb_prior_and_monotonicity():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 30, 5000)
    lam = rng.gamma(2.0, 0.05 / 2.0, 5000)
    h = rng.poisson((x + 1) * lam)
    cat = rng.integers(1, 3, 5000)
    pri = it.eb_fit(h, x, cat)
    mu, a = pri[-1]
    assert abs(mu - 0.05) < 0.01 and 1.0 < a < 4.0
    e = it.eb_log_rate(np.array([0, 1, 5, 5]), np.array([0, 0, 0, 50]), np.array([1, 1, 1, 1]), pri)
    assert e[0] < 0 < e[1] < e[2] and e[3] < e[2]
