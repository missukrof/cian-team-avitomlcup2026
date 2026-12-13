import math

import numpy as np
import pytest
import torch

from ln import data as D
from ln import x2 as X2

MSK, DAY0 = 10800, 20702
FI = X2.FI


def brute(pool: dict, q: dict, d: dict, cal: X2.Calendar, super_pool: float, thin: bool) -> np.ndarray:
    n = len(q['item'])
    out = np.zeros((n, X2.N_FEATURES), np.float32)
    by_item = {}
    for i, it in enumerate(pool['item']):
        by_item.setdefault(int(it), []).append(i)
    sc, clip = np.array(X2.DF_SCALE, np.float32), np.float32(X2.DF_CLIP)

    def df(a, b, j):
        if j == 4 and not (a > 0 and b > 0):
            return 0.0
        return float(np.clip((np.float32(a) - np.float32(b)) * sc[j], -clip, clip))

    for r in range(n):
        c = int(q['code'][r])
        qt, qfd, qus, qf = int(q['ts'][c]), int(q['feed_id'][c]), int(q['user_id'][c]), q['f'][r]
        hor, past = int(math.floor(d['hor'][c])), int(math.floor(d['past'][c]))
        out[r, FI['x2_past_obs']] = cal.observed(qt - past, qt) / X2.H96
        out[r, FI['x2_fut_obs']] = cal.observed(qt, qt + hor) / X2.H96
        out[r, FI['x2_dens']] = d['lmult'][c] / math.log(X2.MULT_HI)
        out[r, FI['x2_q_f5_missing']] = not qf[4] > 0
        out[r, FI['x2_q_f5_floor']] = abs(qf[4] - X2.F5_FLOOR) < X2.F5_TOL
        out[r, FI['x2_q_f5_ceil']] = abs(qf[4] - X2.F5_CEIL) < X2.F5_TOL
        fut, pst = [], []
        for i in by_item.get(int(q['item'][r]), []):
            if pool['feed'][i] == qfd or (qus > 0 and pool['user'][i] == qus):
                continue
            if thin and not (X2.pair_uniform_np(pool['feed'][i], qfd, d['pe']) < np.float32(d['thr'][c] / super_pool)):
                continue
            dt = int(pool['ts'][i]) - qt
            if 0 < dt <= hor:
                fut.append((dt, i))
            if 0 < -dt <= past:
                pst.append((-dt, -i))
        fut.sort()
        pst.sort()
        F = pool['f']
        e30 = [e for e in fut if e[0] >= 1800]
        if e30:
            dt, i = e30[0]
            out[r, FI['x2_f30_gap']] = X2.gap_code(dt)
            out[r, FI['x2_f30_df5']] = df(F[i, 4], qf[4], 4)
            t = qt + dt
            out[r, FI['x2_f30_hour']] = np.float32((t + MSK) % 86400) / np.float32(86400.0)
            out[r, FI['x2_f30_cross_msk']] = (qt + MSK) // 86400 != (t + MSK) // 86400
            out[r, FI['x2_f30_cross_utc']] = qt // 86400 != t // 86400
            out[r, FI['x2_has_first']] = 1
            out[r, FI['x2_f30_f5_missing']] = not F[i, 4] > 0
        if len(e30) > 1:
            dt, i = e30[1]
            out[r, FI['x2_s30_gap']], out[r, FI['x2_s30_df5']], out[r, FI['x2_has_second']] = (
                X2.gap_code(dt),
                df(F[i, 4], qf[4], 4),
                1,
            )
        for name, lo in (('f10', 600), ('f60', 3600), ('f6h', 21600)):
            e = [x for x in fut if x[0] >= lo]
            if e:
                out[r, FI[f'x2_{name}_df5']] = df(F[e[0][1], 4], qf[4], 4)
                if name != 'f60':
                    out[r, FI[f'x2_{name}_gap']] = X2.gap_code(e[0][0])
        for name, sel in (('1d', [x for x in fut if 1800 <= x[0] <= 86400]), ('4d', [x for x in fut if x[0] > 86400])):
            if sel:
                dt, i = sel[-1]
                out[r, FI[f'x2_last_{name}_df5']] = df(F[i, 4], qf[4], 4)
                out[r, FI[f'x2_last_{name}_gap']], out[r, FI[f'x2_has_{name}']] = X2.gap_code(dt), 1
        if fut:
            out[r, FI['x2_covered']] = 1
            v = [df(F[i, 4], qf[4], 4) for _, i in fut[:5] if F[i, 4] > 0 and qf[4] > 0]
            if v:
                out[r, FI['x2_df5_max5']], out[r, FI['x2_df5_min5']] = max(v), min(v)
        cnt = lambda k: np.log1p(np.float32(k)) * np.float32(0.5)
        out[r, FI['x2_n_30m']] = cnt(sum(x[0] < 1800 for x in fut))
        out[r, FI['x2_n_6h']] = cnt(sum(1800 <= x[0] < 21600 for x in fut))
        out[r, FI['x2_n_1d']] = cnt(sum(21600 <= x[0] <= 86400 for x in fut))
        out[r, FI['x2_n_4d']] = cnt(sum(x[0] > 86400 for x in fut))
        out[r, FI['x2_n_all']] = cnt(len(fut))
        out[r, FI['x2_past_n1d']] = cnt(sum(x[0] <= 86400 for x in pst))
        out[r, FI['x2_past_n4d']] = cnt(sum(x[0] > 86400 for x in pst))
        if pst:
            dt, i = pst[0][0], -pst[0][1]
            out[r, FI['x2_past_gap']], out[r, FI['x2_past_df5']], out[r, FI['x2_has_past']] = (
                X2.gap_code(dt),
                df(qf[4], F[i, 4], 4),
                1,
            )
            if len(pst) > 1:
                out[r, FI['x2_past2_df5']] = df(F[i, 4], F[-pst[1][1], 4], 4)
    return out


def make_part(rng, n_feeds: int, days, n_items: int = 40, feed0: int = 10_000):
    day = rng.choice(np.asarray(days), n_feeds)
    ts = day * 86400 - MSK + rng.integers(0, 675, n_feeds) * 128
    user = rng.integers(1, 60, n_feeds)
    user[rng.random(n_feeds) < 0.15] = 0
    feed_id = feed0 + rng.permutation(5 * n_feeds)[:n_feeds]
    M = rng.integers(3, 12, n_feeds)
    code = np.repeat(np.arange(n_feeds), M)
    item = np.concatenate([rng.choice(n_items, m, replace=False) for m in M])
    f = rng.random((len(item), 5)).astype(np.float32)
    f[:, 4] = np.round(f[:, 4] * 16) / 16
    u = rng.random(len(item))
    f[u < 0.08, 4] = 0.0
    f[(u >= 0.08) & (u < 0.16), 4] = np.float32(X2.F5_FLOOR)
    f[(u >= 0.16) & (u < 0.22), 4] = np.float32(X2.F5_CEIL)
    return dict(feed_id=feed_id, ts=ts, user_id=user, M=M, code=code, item=item, f=f)


def as_pool(p: dict, keep=None) -> dict:
    m = np.ones(len(p['item']), bool) if keep is None else keep[p['code']]
    return dict(
        item=p['item'][m],
        ts=p['ts'][p['code']][m],
        feed=p['feed_id'][p['code']][m],
        user=p['user_id'][p['code']][m],
        f=p['f'][m],
    )


def engine_of(pool: dict, all_ts, **kw) -> X2.Engine:
    return X2.Engine(
        pool['item'], pool['ts'], pool['feed'], pool['user'], pool['f'], all_feed_ts=all_ts, device='cpu', **kw
    )


def run(eng: X2.Engine, p: dict, d: dict) -> np.ndarray:
    return eng.features(
        torch.from_numpy(p['item']),
        torch.from_numpy(p['f']),
        torch.from_numpy(p['code']),
        p['feed_id'],
        p['ts'],
        p['user_id'],
        d,
    ).numpy()


TRAIN_DAYS = [DAY0, DAY0 + 1, DAY0 + 2, DAY0 + 3, DAY0 + 4, DAY0 + 7, DAY0 + 8]


def test_pair_hash_is_the_same_in_torch_and_numpy_and_uniform():
    rng = np.random.default_rng(0)
    a, b = rng.integers(1, 4_000_000, 200_000), rng.integers(1, 4_000_000, 200_000)
    for ep in (0, 3, X2.EVAL_EPOCH):
        u_t = X2.pair_uniform(torch.from_numpy(a), torch.from_numpy(b), ep).numpy()
        assert np.array_equal(u_t, X2.pair_uniform_np(a, b, ep))
        assert u_t.min() >= 0 and u_t.max() < 1 and abs(u_t.mean() - 0.5) < 0.004 and abs(u_t.std() - 12**-0.5) < 0.003
    u0, u1 = X2.pair_uniform_np(a, b, 0), X2.pair_uniform_np(a, b, 1)
    assert abs(np.corrcoef(u0, u1)[0, 1]) < 0.01
    assert abs(np.corrcoef(u0, X2.pair_uniform_np(a, b + 1, 0))[0, 1]) < 0.01
    assert abs(np.corrcoef(u0, X2.pair_uniform_np(a + 1, b, 0))[0, 1]) < 0.01
    seq = X2.pair_uniform_np(np.arange(1, 100_001), np.full(100_000, 77), 0)
    assert abs(np.corrcoef(seq[:-1], seq[1:])[0, 1]) < 0.01
    fu = X2.feed_uniform(np.arange(1, 200_001), 2, 1)
    assert (
        abs(fu.mean() - 0.5) < 0.004 and abs(np.corrcoef(fu, X2.feed_uniform(np.arange(1, 200_001), 2, 2))[0, 1]) < 0.01
    )
    assert abs(X2.in_super_pool(np.arange(1, 400_001), 0.08).mean() - 0.08) < 0.002


def test_calendar_islands_and_observed_seconds():
    d = lambda k, h=0.0: int((DAY0 + k) * 86400 - MSK + h * 3600)
    ts = np.concatenate(
        [np.full(50, d(0, 1)), np.full(50, d(1, 5)), np.full(1, d(2, 3)), np.full(50, d(3, 2)), np.full(50, d(4, 23))]
    )
    cal = X2.Calendar(ts)
    assert list(cal.has) == [True, True, False, True, True]
    lo, hi = cal.island(np.array([d(0, 12), d(1, 12), d(3, 12), d(2, 12)]))
    assert list(lo) == [d(0, 1), d(0, 1), d(3), d(2)]
    assert list(hi) == [d(2), d(2), d(4, 23), d(2)]
    assert cal.observed(d(1, 20), d(3, 4)) == 8 * 3600
    assert cal.observed(d(0, 2), d(0, 5)) == 3 * 3600 and cal.observed(d(2, 1), d(2, 9)) == 0
    assert cal.observed(d(4, 20), d(9)) == 4 * 3600


def test_draws_follow_the_policies():
    rng = np.random.default_rng(1)
    p = make_part(rng, 6000, TRAIN_DAYS)
    eng = engine_of(as_pool(p), p['ts'], train=True, super_pool=1.0)
    rnd = rng.random(6000) < 0.3
    d = eng.draw(p['feed_id'], p['ts'], rnd, policy='train', epoch=4)
    base = np.where(rnd, X2.BASE_RANDOM, X2.BASE_REGULAR)
    assert (d['thr'] >= base * 0.6 - 1e-12).all() and (d['thr'] <= base * 1.6 + 1e-12).all() and d['pe'] == 4
    assert abs(np.log(d['thr'] / base).mean() - (math.log(0.6) + math.log(1.6)) / 2) < 0.02
    lo, hi = eng.cal.island(p['ts'])
    assert (
        (d['hor'] <= hi - p['ts']).all()
        and (d['past'] <= p['ts'] - lo).all()
        and (d['hor'] >= 0).all()
        and (d['past'] >= 0).all()
    )
    room = hi - p['ts'] >= X2.H96
    assert abs((d['hor'][room] == 0).mean() - 0.10) < 0.03 and abs((d['hor'][room] == X2.H96).mean() - 0.15) < 0.03
    assert abs((d['past'] == 0).mean() - 0.20) < 0.05
    d2 = eng.draw(p['feed_id'], p['ts'], rnd, policy='train', epoch=5)
    assert (
        abs(np.corrcoef(d['thr'] / base, d2['thr'] / base)[0, 1]) < 0.05
        and abs(np.corrcoef(d['hor'][room], d2['hor'][room])[0, 1]) < 0.12
    )
    for pol in ('public', 'private'):
        e = eng.draw(p['feed_id'], p['ts'], rnd, policy=pol)
        free = (hi - p['ts'] >= X2.H96) & (p['ts'] - lo >= X2.H96)
        assert np.allclose(e['thr'], base) and e['pe'] == X2.EVAL_EPOCH and (e['lmult'] == 0).all()
        assert np.allclose((e['hor'] + e['past'])[free], X2.H96)
        assert ((e['hor'][free] >= X2.PUB_H) if pol == 'public' else (e['hor'][free] <= X2.PUB_H)).all()
        assert np.array_equal(e['hor'], eng.draw(p['feed_id'], p['ts'], rnd, policy=pol, epoch=9)['hor'])
    n = eng.draw(p['feed_id'], p['ts'], rnd, policy='natural')
    assert np.array_equal(n['hor'], np.clip(hi - p['ts'], 0, X2.H96)) and np.array_equal(
        n['past'], np.clip(p['ts'] - lo, 0, X2.H96)
    )
    with pytest.raises(AssertionError):
        eng.draw(p['feed_id'], p['ts'], rnd, policy='test')

    v = make_part(rng, 800, [DAY0 + 16, DAY0 + 18, DAY0 + 20, DAY0 + 21, DAY0 + 22, DAY0 + 23])
    bank = dict(
        public=np.array([70, 80, 90]) * 3600,
        private=np.array([5, 20]) * 3600,
        test=np.array([5, 20, 70, 80, 90]) * 3600,
    )
    ev = engine_of(as_pool(v), v['ts'], train=False, bank=bank)
    e = ev.draw(v['feed_id'], v['ts'], policy='natural')
    assert (e['thr'] == 1).all() and np.array_equal(e['hor'], np.clip(v['ts'].max() - v['ts'], 0, X2.H96))
    for pol in ('public', 'private', 'test'):
        e = ev.draw(v['feed_id'], v['ts'], policy=pol)
        early = v['ts'].max() - v['ts'] >= X2.H96
        assert set(np.unique(e['hor'][early])) == set(bank[pol].tolist())
    with pytest.raises(AssertionError):
        ev.draw(v['feed_id'], v['ts'], policy='train')


def test_hand_example_time_order_own_feed_own_user_and_anonymous():
    item = np.full(7, 7)
    ts = np.array([600, 1800, 3600, 7200, 9000, 90_000, 120_000])
    user = np.array([1, 2, 9, 5, 3, 4, 6])
    feed = np.array([1, 2, 50, 4, 5, 6, 7])
    f = np.zeros((7, 5), np.float32)
    f[:, 4] = 0.10 + np.arange(1, 8) / 100
    eng = X2.Engine(item, ts, feed, user, f, all_feed_ts=np.r_[0, ts], device='cpu', train=False, probe=16)
    d = eng.draw(np.array([50]), np.array([0]), policy='natural')
    q_f = torch.tensor([[0, 0, 0, 0, 0.10]])
    x = eng.features(
        torch.tensor([7]), q_f, torch.tensor([0]), np.array([50]), np.array([0]), np.array([5]), d
    ).numpy()[0]
    n = dict(zip(X2.FEATURE_NAMES, x))
    assert n['x2_has_first'] == 1 and n['x2_has_second'] == 1 and n['x2_covered'] == 1 and n['x2_has_past'] == 0
    assert n['x2_f30_df5'] == pytest.approx(0.2)
    assert n['x2_s30_df5'] == pytest.approx(0.5)
    assert (
        n['x2_f10_df5'] == pytest.approx(0.1)
        and n['x2_f60_df5'] == pytest.approx(0.5)
        and n['x2_f6h_df5'] == pytest.approx(0.6)
    )
    assert (
        n['x2_last_1d_df5'] == pytest.approx(0.5) and n['x2_last_4d_df5'] == pytest.approx(0.7) and n['x2_has_4d'] == 1
    )
    assert n['x2_df5_max5'] == pytest.approx(0.7) and n['x2_df5_min5'] == pytest.approx(0.1)
    assert (
        n['x2_n_30m'] == pytest.approx(math.log(2) / 2)
        and n['x2_n_6h'] == pytest.approx(math.log(3) / 2)
        and n['x2_n_all'] == pytest.approx(math.log(6) / 2)
    )
    assert n['x2_f30_gap'] == pytest.approx((math.log(1800) - math.log(128)) / (math.log(345600) - math.log(128)))

    ea = X2.Engine([8], [2000], [2], [0], np.ones((1, 5), np.float32), all_feed_ts=[0, 2000], device='cpu', train=False)
    for qu in (0, 3):
        xa = ea.features(
            torch.tensor([8]),
            torch.zeros((1, 5)),
            torch.tensor([0]),
            [1],
            [0],
            [qu],
            ea.draw([1], [0], policy='natural'),
        )
        assert xa[0, FI['x2_has_first']] == 1

    ep = X2.Engine(
        [9, 9],
        [1000, 5000],
        [1, 2],
        [1, 2],
        np.array([[0, 0, 0, 0, 0.10], [0, 0, 0, 0, 0.13]], np.float32),
        all_feed_ts=[0, 9000],
        device='cpu',
        train=False,
    )
    q_f = torch.tensor([[0, 0, 0, 0, 0.20]])
    xp = dict(
        zip(
            X2.FEATURE_NAMES,
            ep.features(
                torch.tensor([9]), q_f, torch.tensor([0]), [3], [9000], [7], ep.draw([3], [9000], policy='natural')
            ).numpy()[0],
        )
    )
    assert (
        xp['x2_has_past'] == 1
        and xp['x2_covered'] == 0
        and xp['x2_past_df5'] == pytest.approx(0.7)
        and xp['x2_past2_df5'] == pytest.approx(0.3)
    )


def test_train_queries_never_look_across_the_hole_between_islands():
    src, qry = (DAY0 + 4) * 86400 - MSK + 20 * 3600, (DAY0 + 7) * 86400 - MSK + 2 * 3600
    days_ts = np.concatenate([np.full(30, (DAY0 + k) * 86400 - MSK + 3600) for k in (3, 4, 7, 8)] + [[src, qry]])
    f = np.ones((2, 5), np.float32)
    eng = X2.Engine(
        [9, 9], [src, qry], [1, 2], [1, 2], f, all_feed_ts=days_ts, device='cpu', train=True, super_pool=1.0
    )
    full = dict(thr=np.ones(1), lmult=np.zeros(1), pe=0)
    for q_ts, q_feed in ((qry, 2), (src, 1)):
        d = eng.draw([q_feed], [q_ts], [False], policy='natural')
        x = eng.features(
            torch.tensor([9]),
            torch.zeros((1, 5)),
            torch.tensor([0]),
            [q_feed],
            [q_ts],
            [5],
            dict(full, hor=d['hor'], past=d['past']),
        ).numpy()[0]
        assert x[FI['x2_has_past']] == 0 and x[FI['x2_covered']] == 0

    days_ts = np.concatenate([np.full(30, (DAY0 + k) * 86400 - MSK + 3600) for k in (3, 4, 5, 6, 7, 8)] + [[src, qry]])
    eng = X2.Engine(
        [9, 9], [src, qry], [1, 2], [1, 2], f, all_feed_ts=days_ts, device='cpu', train=True, super_pool=1.0
    )
    d = eng.draw([2], [qry], [False], policy='natural')
    x = eng.features(
        torch.tensor([9]),
        torch.zeros((1, 5)),
        torch.tensor([0]),
        [2],
        [qry],
        [5],
        dict(full, hor=d['hor'], past=d['past']),
    ).numpy()[0]
    assert x[FI['x2_has_past']] == 1


@pytest.mark.parametrize('case', ['train_thinned', 'train_public', 'train_natural', 'eval_natural', 'eval_private'])
def test_engine_equals_the_row_by_row_reference(case):
    rng = np.random.default_rng(len(case) * 7 + ord(case[-1]))
    if case.startswith('train'):
        p = make_part(rng, 420, TRAIN_DAYS)
        sup = 0.6
        keep = X2.in_super_pool(p['feed_id'], sup)
        pool = as_pool(p, keep)
        eng = engine_of(pool, p['ts'], train=True, super_pool=sup, probe=128)
        rnd = rng.random(420) < 0.3
        d = eng.draw(
            p['feed_id'],
            p['ts'],
            rnd,
            policy={'train_thinned': 'train', 'train_public': 'public', 'train_natural': 'natural'}[case],
            epoch=2,
        )
        d['thr'] = d['thr'] * 10
        assert (d['thr'] < sup).all()
        thin = True
    else:
        p = make_part(rng, 420, [DAY0 + 16, DAY0 + 18, DAY0 + 20, DAY0 + 21, DAY0 + 22, DAY0 + 23])
        pool, sup, thin = as_pool(p), 1.0, False
        eng = engine_of(
            pool, p['ts'], train=False, probe=128, bank=dict(private=np.arange(1, 60) * 3600, public=[], test=[])
        )
        d = eng.draw(p['feed_id'], p['ts'], policy='natural' if case == 'eval_natural' else 'private')
    got = run(eng, p, d)
    assert eng.stat['truncated'] == 0, 'the probe is too short for this world - the comparison would not be exact'
    ref = brute(pool, p, d, eng.cal, sup, thin)
    bad = np.argwhere(np.abs(got - ref) > 2e-5)
    assert len(bad) == 0, (
        f'{len(bad)} cells differ, first: row {bad[0][0]} column {X2.FEATURE_NAMES[bad[0][1]]} got {got[tuple(bad[0])]} ref {ref[tuple(bad[0])]}'
    )
    cov = got[:, FI['x2_covered']].mean()
    assert 0.05 < cov < 0.995, f'the case does not exercise the features (covered {cov:.3f})'
    assert (
        (got[:, FI['x2_has_past']].mean() > 0.05)
        and (got[:, FI['x2_has_second']].mean() > 0.02)
        and (got[:, FI['x2_has_4d']].mean() > 0.01)
    )


def test_pool_share_is_the_requested_one_and_changes_with_the_epoch():
    rng = np.random.default_rng(5)
    p = make_part(rng, 3000, [DAY0, DAY0 + 1, DAY0 + 2, DAY0 + 3], n_items=30)
    sup = 0.5
    pool = as_pool(p, X2.in_super_pool(p['feed_id'], sup))
    eng = engine_of(pool, p['ts'], train=True, super_pool=sup, probe=512)
    q = {k: (v[:400] if k in ('feed_id', 'ts', 'user_id', 'M') else v) for k, v in p.items()}
    rows = p['code'] < 400
    q['item'], q['f'], q['code'] = p['item'][rows], p['f'][rows], p['code'][rows]
    full = dict(hor=np.full(400, float(X2.H96)), past=np.zeros(400), lmult=np.zeros(400))
    n_all = lambda thr, pe: np.exp(2 * run(eng, q, dict(full, thr=np.full(400, thr), pe=pe))[:, FI['x2_n_all']]) - 1
    base = n_all(sup * (1 - 1e-7), 0)
    assert eng.stat['truncated'] == 0 and base.sum() > 20000
    for thr in (0.1, 0.25):
        k = n_all(thr, 0)
        assert abs(k.sum() / base.sum() - thr / sup) < 0.02 and (k <= base + 1e-3).all()
    a, b = n_all(0.1, 0), n_all(0.1, 1)
    assert not np.allclose(a, b) and abs(a.sum() - b.sum()) / a.sum() < 0.1
    assert np.allclose(a, n_all(0.1, 0))


def test_probe_truncation_is_counted():
    rng = np.random.default_rng(6)
    p = make_part(rng, 1500, [DAY0, DAY0 + 1], n_items=12)
    eng = engine_of(as_pool(p), p['ts'], train=False, probe=8)
    run(eng, p, eng.draw(p['feed_id'], p['ts'], policy='natural'))
    assert eng.stat['truncated'] > 0 and 'probe-truncated' in eng.stats()
    assert eng.stat == dict(rows=0, covered=0, truncated=0)


def test_horizon_bank_uses_only_scored_test_feeds():
    ts = np.array([X2.PUB_TS, X2.PUB_TS - 1000, X2.PUB_TS + 5000, X2.PUB_TS + 9000])
    user = np.array([5, 5, 0, 7])
    b = X2.horizon_bank(ts, user)
    assert sorted(b['public'].tolist()) == [9000] and sorted(b['private'].tolist()) == [0, 4000] and len(b['test']) == 3


def test_batch_layout_labels_and_batch_mates(world):
    dev = torch.device('cpu')
    tab = D.Tables(world['data'], ['train', 'val', 'test'], dev)
    tr = D.Split(world['store'], world['tags'].split(','), tab.off['train'], dev)
    va, te = (
        D.Split(world['store'], ['val'], tab.off['val'], dev),
        D.Split(world['store'], ['test'], tab.off['test'], dev),
    )
    eng = X2.Engine.build([tr], device=dev, train=True, super_pool=1.0, probe=256)
    feeds = np.array([3, 40, 77, 200, 333, 519])
    rnd = np.array([0, 1, 0, 0, 1, 0], bool)
    b = tr.gather(torch.from_numpy(feeds))
    x = eng.batch(tr, b, policy='natural', random_order=rnd)
    assert x.shape == (*b['cm'].shape, X2.N_FEATURES) and (x[~b['cm']] == 0).all()
    for i, f in enumerate(feeds):
        b1 = tr.gather(torch.tensor([f]))
        x1 = eng.batch(tr, b1, policy='natural', random_order=rnd[i : i + 1])
        assert torch.equal(x1[0][b1['cm'][0]], x[i][b['cm'][i]])
    keep = tr.c_tgt.clone()
    tr.c_tgt.fill_(1)
    assert torch.equal(eng.batch(tr, tr.gather(torch.from_numpy(feeds)), policy='natural', random_order=rnd), x)
    tr.c_tgt.copy_(keep)
    assert not torch.equal(
        eng.batch(tr, b, policy='train', epoch=0, random_order=rnd),
        eng.batch(tr, b, policy='train', epoch=1, random_order=rnd),
    )

    code = np.repeat(np.arange(tr.nf), tr.M_np)
    pool = dict(item=tr.item, ts=tr.ts[code], feed=tr.feed_id[code], user=tr.user_id[code], f=tr.c_f.numpy())
    qf = np.arange(0, tr.nf, 7)
    bq = tr.gather(torch.from_numpy(qf))
    d = eng.draw(tr.feed_id[qf], tr.ts[qf], np.zeros(len(qf), bool), policy='train', epoch=1)
    d['thr'] = d['thr'] * 18
    assert (d['thr'] < 1).all()
    rows = bq['ci'][bq['cm']].numpy()
    q = dict(
        item=tr.item[rows],
        f=tr.c_f.numpy()[rows],
        code=np.repeat(np.arange(len(qf)), tr.M_np[qf]),
        feed_id=tr.feed_id[qf],
        ts=tr.ts[qf],
        user_id=tr.user_id[qf],
    )
    got = run(eng, q, d)
    assert eng.stat['truncated'] == 0
    assert np.abs(got - brute(pool, q, d, eng.cal, 1.0, True)).max() < 2e-5 and got[:, FI['x2_covered']].mean() > 0.1

    ev = X2.Engine.build([va, te], device=dev, train=False, bank=X2.horizon_bank(te.ts, te.user_id))
    eo = X2.Engine.build([va], device=dev, train=False)
    bv = va.gather(torch.arange(va.nf))
    cov = lambda e, pol: float(e.batch(va, bv, policy=pol)[bv['cm']][:, FI['x2_covered']].mean())
    assert cov(ev, 'natural') > cov(eo, 'natural') > 0
    assert cov(ev, 'natural') >= cov(ev, 'public') >= cov(ev, 'private')


def test_f5_mass_points_are_flags_not_changes():
    ts = np.array([3600, 7200, 20000])
    f = np.zeros((3, 5), np.float32)
    f[:, 4] = [0.50, 0.0, 0.60]
    eng = X2.Engine([5, 5, 5], ts, [1, 2, 3], [1, 2, 3], f, all_feed_ts=np.r_[0, ts], device='cpu', train=False)
    d = eng.draw([9], [0], policy='natural')
    run1 = lambda q5: dict(
        zip(
            X2.FEATURE_NAMES,
            eng.features(
                torch.tensor([5]),
                torch.tensor([[0, 0, 0, 0, q5]], dtype=torch.float32),
                torch.tensor([0]),
                [9],
                [0],
                [7],
                d,
            ).numpy()[0],
        )
    )
    x = run1(0.0)
    assert x['x2_q_f5_missing'] == 1 and x['x2_has_first'] == 1 and x['x2_covered'] == 1
    assert x['x2_f30_df5'] == 0 and x['x2_last_1d_df5'] == 0 and x['x2_df5_max5'] == 0 and x['x2_df5_min5'] == 0
    x = run1(0.40)
    assert x['x2_q_f5_missing'] == 0 and x['x2_f30_df5'] == pytest.approx(1.0) and x['x2_f30_f5_missing'] == 0
    assert x['x2_s30_df5'] == 0
    assert x['x2_df5_max5'] == pytest.approx(2.0) and x['x2_df5_min5'] == pytest.approx(1.0)
    assert x['x2_last_1d_df5'] == pytest.approx(2.0)
    assert (
        run1(float(np.float32(1 / 62)))['x2_q_f5_floor'] == 1 and run1(float(np.float32(61 / 62)))['x2_q_f5_ceil'] == 1
    )
    e2 = X2.Engine(
        [5], [7200], [2], [2], np.zeros((1, 5), np.float32), all_feed_ts=[0, 7200], device='cpu', train=False
    )
    x = dict(
        zip(
            X2.FEATURE_NAMES,
            e2.features(
                torch.tensor([5]),
                torch.tensor([[0, 0, 0, 0, 0.3]]),
                torch.tensor([0]),
                [9],
                [0],
                [7],
                e2.draw([9], [0], policy='natural'),
            ).numpy()[0],
        )
    )
    assert x['x2_f30_f5_missing'] == 1 and x['x2_f30_df5'] == 0

    z = torch.zeros((1, X2.N_FEATURES))
    z[0, X2.FI['x2_q_f5_ceil']], z[0, X2.FI['x2_fut_obs']], z[0, X2.FI['x2_f30_df5']] = 1, 0.5, 2.0
    off = X2.switch_off(z)
    assert (
        off[0, X2.FI['x2_q_f5_ceil']] == 1 and off[0, X2.FI['x2_fut_obs']] == 0.5 and off[0, X2.FI['x2_f30_df5']] == 0
    )
    assert all(
        n in X2.FEATURE_NAMES[: X2.N_OBS]
        for n in ('x2_q_f5_missing', 'x2_q_f5_floor', 'x2_q_f5_ceil', 'x2_fut_obs', 'x2_past_obs', 'x2_dens')
    )
