import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker.extras import feed_knn as fk


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def test_pack_keys_drops_missing_and_checks_range():
    k = fk.pack_keys(np.array([5, -1, 0]), np.array([3, 4, 0]))
    assert list(k) == [(5 << fk.SHIFT) | 3, 0]
    with pytest.raises(ValueError):
        fk.pack_keys(np.array([1]), np.array([fk.PAYLOAD_MASK + 1]))


@pytest.mark.parametrize('block', [1, 7, 37, 10_000])
def test_group_sums_equals_brute_force(block):
    rng = np.random.default_rng(0)
    table = rng.integers(-127, 128, (300, 8)).astype(np.int8)
    n = 2000
    idx = rng.integers(-1, 300, n)
    grp = rng.integers(0, 50, n)
    keys = np.sort(fk.pack_keys(idx, grp))
    sums, cnt = fk.group_sums(table, keys, 50, block_rows=block)
    tn = _unit(table.astype(np.float64))
    want = np.zeros((50, 8))
    wc = np.zeros(50, int)
    for i, g in zip(idx, grp):
        if i >= 0:
            want[g] += tn[i]
            wc[g] += 1
    np.testing.assert_allclose(sums, want, atol=1e-5)
    assert (cnt == wc).all()


def test_stream_rows_rejects_unsorted_and_out_of_range():
    table = np.ones((10, 4), np.int8)
    with pytest.raises(ValueError):
        list(fk.stream_rows(table, np.array([5 << fk.SHIFT, 1 << fk.SHIFT])))
    with pytest.raises(ValueError):
        list(fk.stream_rows(table, np.array([12 << fk.SHIFT])))


def test_pca_basis_and_project():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5000, 6)) * np.array([5, 3, 2, 1, 0.5, 0.1]) + 7
    mu, b = fk.pca_basis(x, 3, sample=5000)
    np.testing.assert_allclose(b.T @ b, np.eye(3), atol=1e-5)
    assert np.allclose(np.abs(b[[0, 1, 2], [0, 1, 2]]), 1, atol=0.05)
    assert (b[np.abs(b).argmax(0), np.arange(3)] > 0).all()
    x[3] = 0
    p = fk.project(x, mu, b, chunk=777)
    assert p.dtype == np.float16
    np.testing.assert_allclose(np.linalg.norm(p[np.arange(len(p)) != 3].astype(np.float32), axis=1), 1, atol=2e-3)
    assert not p[3].any()


def _brute_knn(q, qu, b, bu, k):
    s = q.astype(np.float32) @ b.astype(np.float32).T
    out = []
    for r in range(len(q)):
        ok = ~((qu[r] != 0) & (bu == qu[r]))
        cand = np.flatnonzero(ok)
        out.append(cand[np.argsort(-s[r, cand], kind='stable')][:k])
    return out, s


def test_knn_other_matches_brute_force_and_excludes_own_person():
    rng = np.random.default_rng(2)
    b = _unit(rng.standard_normal((400, 16))).astype(np.float16)
    bu = rng.integers(0, 60, 400)
    q = _unit(rng.standard_normal((50, 16))).astype(np.float16)
    qu = rng.integers(0, 60, 50)

    qu[0] = 999
    bu[:40] = 999
    b[:40] = (q[0].astype(np.float32) + 0.01 * rng.standard_normal((40, 16))).astype(np.float16)
    b[:40] = _unit(b[:40].astype(np.float32)).astype(np.float16)
    q[7] = 0
    ix, sv = fk.knn_other(q, qu, b, bu, k=10, chunk=13, device='cpu', extra=4)
    want, s = _brute_knn(q, qu, b, bu, 10)
    for r in range(len(q)):
        if r == 7:
            assert (ix[r] == -1).all()
            continue
        assert not np.any((qu[r] != 0) & (bu[ix[r]] == qu[r]))
        assert np.all(np.diff(sv[r]) <= 1e-6)
        np.testing.assert_allclose(sv[r], s[r, want[r]], atol=2e-3)
        gap = s[r, want[r][-1]] - np.max(
            np.delete(s[r], np.r_[want[r], np.flatnonzero((qu[r] != 0) & (bu == qu[r]))]), initial=-9
        )
        if gap > 5e-3:
            assert set(ix[r]) == set(want[r])
    assert not np.isin(ix[0], np.arange(40)).any()


def test_knn_other_fewer_rows_than_k():
    b = _unit(np.eye(3, 4)).astype(np.float16)
    ix, sv = fk.knn_other(np.eye(1, 4).astype(np.float16), np.array([5]), b, np.array([5, 0, 1]), k=4, device='cpu')
    assert sorted(ix[0][:2]) == [1, 2] and (ix[0][2:] == -1).all() and np.isinf(sv[0][2:]).all()


def test_position_curve():
    r = fk.position_curve(np.array([0, 0, 1, 300, 400]), np.array([1, 0, 0, 1, 1]), cap=255)
    assert r[0] == 0.5 and r[1] == 0 and r[255] == 1.0 and r[7] == pytest.approx(3 / 5)


def test_context_sums_subtract_pairs_and_features_a_equal_brute_force():
    rng = np.random.default_rng(3)
    nf, d, ni = 200, 5, 30
    comp = _unit(rng.standard_normal((nf, d))).astype(np.float16)
    feed_user = rng.integers(0, 25, nf)
    m = 3000
    feed = rng.integers(0, nf, m)
    item = rng.integers(0, ni, m)
    y = (rng.random(m) < 0.2).astype(np.int8)
    e = rng.random(m) * 0.1
    st = fk.context_sums(item, feed, y, e, comp, ni, chunk=111)

    nq = 120
    qu = rng.integers(0, 25, nq)
    qi = rng.integers(-1, ni, nq)
    cq = _unit(rng.standard_normal((nq, d))).astype(np.float32)
    pairs = {(u, i) for u, i in zip(qu, qi) if u != 0 and i >= 0}
    pairs = sorted(pairs)
    pid = {p: j for j, p in enumerate(pairs)}
    imp_pair = np.array([pid.get((feed_user[f], i), -1) for f, i in zip(feed, item)])
    sel = imp_pair >= 0
    ps = fk.context_sums(imp_pair[sel], feed[sel], y[sel], e[sel], comp, len(pairs))
    row_pair = np.array([pid.get((u, i), -1) if u != 0 else -1 for u, i in zip(qu, qi)])

    row_pair = np.where((row_pair >= 0) & (ps['n'][np.maximum(row_pair, 0)] > 0), row_pair, -1)
    rs = fk.subtract_pairs(st, qi, ps, row_pair)
    fa = fk.features_a(rs['n'], rs['k'], rs['E'], rs['s_all'], rs['s_clk'], cq)
    c32 = comp.astype(np.float32)
    for r in range(nq):
        msk = (item == qi[r]) & ~((qu[r] != 0) & (feed_user[feed] == qu[r])) if qi[r] >= 0 else np.zeros(m, bool)
        n, k, E = msk.sum(), y[msk].sum(), e[msk].sum()
        assert rs['n'][r] == n and rs['k'][r] == k and rs['E'][r] == pytest.approx(E)
        if n == 0:
            assert fa['a_has'][r] == 0 and fa['a_fit'][r] == 0 and fa['a_ctx'][r] == 0
            continue
        mu_all = c32[feed[msk]].mean(0)
        assert fa['a_pop'][r] == pytest.approx(np.log1p(n), rel=1e-5)
        assert fa['a_coec'][r] == pytest.approx(np.log((k + 1) / (E + 1)), rel=1e-4, abs=1e-5)
        assert fa['a_fit'][r] == pytest.approx(cq[r] @ mu_all / np.linalg.norm(mu_all), abs=1e-4)
        if k:
            mu_clk = c32[feed[msk & (y > 0)]].mean(0)
            assert fa['a_ctx'][r] == pytest.approx(cq[r] @ (mu_clk - mu_all) * k / (k + 3), abs=1e-4)
        else:
            assert fa['a_ctx'][r] == 0 and fa['a_kpos'][r] == 0


def test_subtract_pairs_rejects_inconsistent_input():
    st = {
        'n': np.array([1]),
        'k': np.array([0]),
        'E': np.array([0.1]),
        's_all': np.zeros((1, 2)),
        's_clk': np.zeros((1, 2)),
    }
    ps = {
        'n': np.array([2]),
        'k': np.array([0]),
        'E': np.array([0.1]),
        's_all': np.zeros((1, 2)),
        's_clk': np.zeros((1, 2)),
    }
    with pytest.raises(ValueError):
        fk.subtract_pairs(st, np.array([0]), ps, np.array([0]))
    with pytest.raises(ValueError):
        fk.subtract_pairs(st, np.array([-1]), ps, np.array([0]))


def test_next_feed_brute_force():
    rng = np.random.default_rng(4)
    u = rng.integers(0, 8, 300)
    ts = rng.integers(0, 20, 300) * 128
    nx = fk.next_feed(u, ts)
    for i in range(300):
        if u[i] == 0:
            assert nx[i] == -1
            continue
        later = np.flatnonzero((u == u[i]) & (ts > ts[i]))
        if len(later) == 0:
            assert nx[i] == -1
        else:
            tmin = ts[later].min()
            assert ts[nx[i]] == tmin and u[nx[i]] == u[i]
            assert nx[i] == later[ts[later] == tmin].min()


def test_weighted_centroids_row_cos():
    rng = np.random.default_rng(5)
    vec = rng.standard_normal((20, 4)).astype(np.float32)
    nb = rng.integers(-1, 20, (6, 3))
    w = rng.random((6, 3)).astype(np.float32)
    valid = rng.random(20) < 0.7
    c = fk.weighted_centroids(nb, w, vec, valid)
    for q in range(6):
        want = sum(w[q, j] * vec[nb[q, j]] for j in range(3) if nb[q, j] >= 0 and valid[nb[q, j]])
        np.testing.assert_allclose(c[q], want if not np.isscalar(want) else np.zeros(4), atol=1e-5)
    rows = _unit(rng.standard_normal((6, 4))).astype(np.float32)
    rc = fk.row_cos(rows, c)
    for q in range(6):
        nrm = np.linalg.norm(c[q])
        assert rc[q] == pytest.approx(rows[q] @ c[q] / nrm if nrm > 1e-9 else 0.0, abs=1e-5)


def test_max_cos_brute_force():
    rng = np.random.default_rng(6)
    cq = np.sort(rng.integers(0, 40, 300))
    pq = np.sort(rng.integers(0, 40, 200))
    pq = pq[pq != 13]
    C = torch.from_numpy(_unit(rng.standard_normal((300, 8))).astype(np.float32))
    P = torch.from_numpy(_unit(rng.standard_normal((len(pq), 8))).astype(np.float32))
    m = fk.max_cos(C, cq, P, pq, 40, chunk=7)
    s = C.numpy() @ P.numpy().T
    for r in range(300):
        pool = pq == cq[r]
        assert m[r] == pytest.approx(s[r, pool].max() if pool.any() else 0.0, abs=1e-5)


def test_new_events_frame_equals_reference():
    rng = np.random.default_rng(7)
    prev, excl, nxt, ref = [], [], [], {}
    for r in range(60):
        p = list(rng.integers(0, 40, rng.integers(0, 30)))
        x = list(rng.integers(0, 40, rng.integers(0, 8)))
        n = list(rng.integers(0, 40, rng.integers(0, 90)))
        ref[r] = fk.new_events(p, n, x, head=64, cap=5)
        prev += [(r, i) for i in p]
        excl += [(r, i) for i in x]
        nxt += [(r, k, i, 1000 + i) for k, i in enumerate(n[:64])]
    mk = lambda rows, cols: pl.DataFrame(rows, schema=cols, orient='row')
    out = fk.new_events_frame(
        mk(prev, ['r', 'item']), mk(excl, ['r', 'item']), mk(nxt, ['r', 'pos', 'item', 'emb']), cap=5
    )
    for r in range(60):
        got = out.filter(pl.col('r') == r)
        assert got['item'].to_list() == ref[r]
        assert (got['emb'] - got['item'] == 1000).all()


def test_match_rows():
    w = fk.match_rows(
        np.array([0, 0, 1, 2]),
        np.array([5, 6, 5, 9]),
        np.array([0, 0, 1, 1]),
        np.array([5, 5, 5, 6]),
        np.array([0.5, 0.25, 1.0, 3.0]),
    )
    assert list(w) == [0.75, 0.0, 1.0, 0.0]
    assert list(fk.match_rows(np.array([0, 0]), np.array([5, 5]), np.array([0]), np.array([5]), np.array([1.0]))) == [
        1.0,
        1.0,
    ]
    assert list(fk.match_rows(np.array([3]), np.array([5]), np.array([], int), np.array([], int), np.array([]))) == [
        0.0
    ]
