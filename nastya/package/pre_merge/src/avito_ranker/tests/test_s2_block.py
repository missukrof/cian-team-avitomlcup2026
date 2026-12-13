import json

import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.extras.stale_stats import (
    LAG_MIN,
    build as build_st,
    feed_lag,
    side_gate,
    train_days,
    train_span,
    window_share,
    within_feed_auc,
)
from avito_ranker.nn.extra import extra_path, load_store
from avito_ranker.stats import STAT_FEATURES, UNSEEN_AGE
from test_nn_ranker import _toy_store
from tests.test_numeric import _cli_setup

HALF_LIFE, SMOOTH, G = 3.0, 20.0, 0.02
FIRST, LAST = 20702, 20715
DATA_DAYS = [d for d in range(FIRST, LAST + 1) if d not in (20711, 20712)]
SPLIT_DAYS = {'train': np.arange(FIRST, LAST + 1), 'val': np.array([20718, 20720]), 'test': np.array([20723, 20725])}
RAW = ('n', 'clicks', 'expected', 'pos_sum')


def _store(n_feeds, seed, days):
    s = _toy_store(n_feeds, seed=seed)
    feed = np.repeat(np.arange(n_feeds), np.diff(s.offsets))
    k = np.arange(len(feed)) - s.offsets[feed]
    s.item_id = (k * 37 + feed * 11) % 150 + 1
    s.day = days[np.arange(n_feeds) % len(days)].astype(np.int16)
    return s


def _stats_dir(tmp_path, tail=True):
    rows = []
    for it in range(1, 151):
        for d in DATA_DAYS:
            if (it * 7 + d) % 3:
                rows.append(
                    (
                        it,
                        d,
                        50 + (it * d) % 90,
                        float((it + d) % 3),
                        1.5 + (it + 2 * d) % 4,
                        20.0 * (1 + (it + d) % 5),
                        it % 10,
                    )
                )
    if tail:
        rows += [(it, LAST + 1, 2, 1.0, 0.5, 30.0, it % 10) for it in range(5, 151, 5)]
    sd = tmp_path / 'stats'
    sd.mkdir()
    item_day = pl.DataFrame(
        rows,
        schema={
            'item_id': pl.Int32,
            'day': pl.Int16,
            'n': pl.UInt32,
            'clicks': pl.Float32,
            'expected': pl.Float32,
            'pos_sum': pl.Float32,
            'category_id': pl.Int8,
        },
        orient='row',
    )
    item_day.write_parquet(sd / 'item_day.parquet')
    cat_day = (
        item_day.group_by('category_id', 'day')
        .agg(pl.col('n').sum(), pl.col('clicks', 'expected', 'pos_sum').sum())
        .sort('category_id', 'day')
    )
    cat_day.write_parquet(sd / 'cat_day.parquet')
    (sd / 'scan.json').write_text(json.dumps({'global_ctr': G}))
    return sd, item_day, cat_day


def _setup(tmp_path, n_train=300):
    stores = {}
    for split, n, seed in (('train', n_train, 11), ('val', 40, 12), ('test', 30, 13)):
        stores[split] = _store(n, seed, SPLIT_DAYS[split])
        stores[split].save(tmp_path / f'feeds_{split}.npz')
    return stores, *_stats_dir(tmp_path)


def _read(parts):
    return pl.concat([pl.read_parquet(p) for p in parts]).sort('feed_id', 'item_id')


def _build(tmp_path, split, sd, name, **kw):
    return _read(
        build_st(
            tmp_path,
            split,
            sd,
            tmp_path / name,
            HALF_LIFE,
            SMOOTH,
            random_lag=split == 'train',
            chunk_feeds=70,
            log=lambda *_: None,
            **kw,
        )
    )


def _keys(store):
    m = np.diff(store.offsets)
    k = pl.DataFrame(
        {
            'feed_id': np.repeat(store.feed_id, m),
            'item_id': store.item_id.astype(np.int64),
            'cat': store.cat.astype(np.int64),
            'day': np.repeat(store.day.astype(np.int64), m),
        }
    )
    return k.with_columns(feed_lag(pl.col('feed_id')).alias('lag')).sort('feed_id', 'item_id')


def _side_sums(table: dict, key: int, day: int, lag: int, side: str) -> dict:
    rows = [r for r in table.get(key, []) if (r[0] <= day - lag if side == 'past' else r[0] >= day + lag)]
    w = [0.5 ** (abs(day - r[0]) / HALF_LIFE) for r in rows]
    out = {c: float(sum(r[j + 1] * wi for r, wi in zip(rows, w))) for j, c in enumerate(RAW)}
    dist = [abs(day - r[0]) for r in rows]
    out.update(
        total=float(sum(r[1] for r in rows)),
        days=len(rows),
        far=max(dist) if rows else None,
        near=min(dist) if rows else None,
    )
    return out


def _brute(keys: pl.DataFrame, item_day: pl.DataFrame, cat_day: pl.DataFrame, sides: tuple[str, ...]) -> pl.DataFrame:
    it = {k[0]: [tuple(r) for r in g.select('day', *RAW).iter_rows()] for k, g in item_day.group_by('item_id')}
    ct = {k[0]: [tuple(r) for r in g.select('day', *RAW).iter_rows()] for k, g in cat_day.group_by('category_id')}
    out = []
    for item, cat, day, lag in keys.select('item_id', 'cat', 'day', 'lag').iter_rows():
        s = [_side_sums(it, item, day, lag, sd) for sd in sides]
        c = [_side_sums(ct, cat, day, lag, sd) for sd in sides]
        n, cl, e, pos = (sum(x[k] for x in s) for k in RAW)
        cn, cc = sum(x['n'] for x in c), sum(x['clicks'] for x in c)
        far, near = [x['far'] for x in s if x['far'] is not None], [x['near'] for x in s if x['near'] is not None]
        ctr, cat_ctr = (cl + SMOOTH * G) / (n + SMOOTH), (cc + SMOOTH * G) / (cn + SMOOTH)
        out.append(
            {
                'it_n': np.log1p(n),
                'it_clicks': np.log1p(cl),
                'it_ctr': ctr,
                'it_ctr_exp': (cl + SMOOTH * G) / (e + SMOOTH),
                'it_mean_pos': pos / n if n > 0 else 150.0,
                'it_days': float(sum(x['days'] for x in s)),
                'it_age_first': float(max(far)) if far else UNSEEN_AGE,
                'it_age_last': float(min(near)) if near else UNSEEN_AGE,
                'it_seen': float(n > 0),
                'it_n_total': np.log1p(sum(x['total'] for x in s)),
                'cat_n': np.log1p(cn),
                'cat_ctr': cat_ctr,
                'it_ctr_vs_cat': ctr - cat_ctr,
            }
        )
    return pl.DataFrame(out)


def _pct(values: np.ndarray, feed: np.ndarray) -> np.ndarray:
    """Average-rank percentile inside the feed, by counting."""
    out = np.empty(len(values))
    for f in np.unique(feed):
        i = np.flatnonzero(feed == f)
        v = values[i]
        rank = (v[None, :] < v[:, None]).sum(1) + ((v[None, :] == v[:, None]).sum(1) + 1) / 2
        out[i] = (rank - 1) / max(len(i) - 1, 1)
    return out


def _check(got: pl.DataFrame, want: pl.DataFrame):
    for c in want.columns:
        np.testing.assert_allclose(got[c].to_numpy(), want[c].to_numpy(), rtol=2e-5, atol=2e-6, err_msg=c)
    feed = got['feed_id'].to_numpy()
    for src, pct in (('it_n', 'it_n_pct'), ('it_ctr', 'it_ctr_pct')):
        np.testing.assert_allclose(got[pct].to_numpy(), _pct(got[src].to_numpy(), feed), atol=1e-6, err_msg=pct)


def test_default_build_is_the_st_block_and_explicit_past_changes_nothing(tmp_path):
    stores, sd, item_day, cat_day = _setup(tmp_path)
    st = _build(tmp_path, 'train', sd, 'st')
    assert st.columns == ['feed_id', 'item_id', *STAT_FEATURES] and st.height == len(stores['train'].item_id)
    _check(st, _brute(_keys(stores['train']), item_day, cat_day, ('past',)))
    assert _build(tmp_path, 'train', sd, 'st_explicit', direction='past', win=False).equals(st)

    before = {p.name: p.read_bytes() for p in (tmp_path / 'st').glob('*.parquet')}
    _build(tmp_path, 'train', sd, 's2', direction='both', win=True)
    assert before == {p.name: p.read_bytes() for p in (tmp_path / 'st').glob('*.parquet')} and len(before) == 5
    with pytest.raises(ValueError, match='direction'):
        build_st(tmp_path, 'train', sd, tmp_path / 'bad', direction='sideways', log=lambda *_: None)


def test_future_side_and_both_sides_equal_the_brute_force(tmp_path):
    stores, sd, item_day, cat_day = _setup(tmp_path)
    keys = _keys(stores['train'])
    fut = _build(tmp_path, 'train', sd, 'fut', direction='future')
    _check(fut, _brute(keys, item_day, cat_day, ('future',)))
    both = _build(tmp_path, 'train', sd, 's2', direction='both', win=True)
    assert both.columns == ['feed_id', 'item_id', *STAT_FEATURES, 'win']
    _check(both, _brute(keys, item_day, cat_day, ('past', 'future')))
    st = _build(tmp_path, 'train', sd, 'st')

    np.testing.assert_allclose(
        np.expm1(both['it_n'].to_numpy()),
        np.expm1(st['it_n'].to_numpy()) + np.expm1(fut['it_n'].to_numpy()),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_array_equal(both['it_days'].to_numpy(), st['it_days'].to_numpy() + fut['it_days'].to_numpy())
    np.testing.assert_array_equal(
        both['it_seen'].to_numpy(), np.maximum(st['it_seen'].to_numpy(), fut['it_seen'].to_numpy())
    )
    early = keys['day'].to_numpy() < FIRST + LAG_MIN
    assert early.any() and st['it_seen'].to_numpy()[early].max() == 0 and both['it_seen'].to_numpy()[early].mean() > 0.9
    assert both['it_seen'].mean() > 1.5 * st['it_seen'].mean()

    late = (keys['day'].to_numpy() + keys['lag'].to_numpy() == LAST + 1) & (keys['item_id'].to_numpy() % 5 == 0)
    assert (
        late.sum() >= 5
        and np.all(fut['it_days'].to_numpy()[late] == 1)
        and np.all(fut['it_age_last'].to_numpy()[late] == keys['lag'].to_numpy()[late])
    )


def test_win_is_the_share_of_train_calendar_days_inside_the_window(tmp_path):
    stores, sd, _, _ = _setup(tmp_path)
    assert train_days(sd).tolist() == DATA_DAYS and train_span(sd) == (FIRST, LAST)
    keys = _keys(stores['train'])
    cal = np.arange(FIRST, LAST + 1)
    count = lambda day, lag, sides: sum(
        int(((cal <= day - lag) if s == 'past' else (cal >= day + lag)).sum()) for s in sides
    )
    for name, kw, sides in (
        ('s2', {'direction': 'both'}, ('past', 'future')),
        ('sw', {}, ('past',)),
        ('fw', {'direction': 'future'}, ('future',)),
    ):
        got = _build(tmp_path, 'train', sd, name, win=True, **kw)['win'].to_numpy()
        want = np.array([count(d, g, sides) / 14 for d, g in keys.select('day', 'lag').iter_rows()], np.float32)
        np.testing.assert_allclose(got, want, atol=1e-6, err_msg=name)
    s2 = _build(tmp_path, 'train', sd, 's2', direction='both', win=True)['win'].to_numpy()

    mid = (keys['day'].to_numpy() == 20708) & (keys['lag'].to_numpy() == 3)
    assert mid.any() and np.allclose(s2[mid], 9 / 14) and np.isclose(s2.max(), 11 / 14) and s2.min() >= 0

    f = pl.DataFrame({'day': [20702, 20715, 20708, 20708, 20718, 20730], 'lag': [3, 3, 3, 9, 3, 3]})
    for side, want in (
        ('past', [0, 11, 4, 0, 14, 14]),
        ('future', [11, 0, 5, 0, 0, 0]),
        ('both', [11, 11, 9, 0, 14, 14]),
    ):
        got = f.select((window_share(pl.col('day'), pl.col('lag'), FIRST, LAST, side) * 14).alias('d'))['d'].to_numpy()
        np.testing.assert_allclose(got, want, atol=1e-5, err_msg=side)


@pytest.mark.parametrize('split', ['val', 'test'])
def test_val_and_test_s2_are_exactly_the_st_values_plus_win(tmp_path, split):
    _, sd, _, _ = _setup(tmp_path)
    st = _build(tmp_path, split, sd, f'st_{split}')
    s2 = _build(tmp_path, split, sd, f's2_{split}', direction='both', win=True)
    assert s2.drop('win').equals(st)
    assert s2['win'].dtype == pl.Float32 and np.all(s2['win'].to_numpy() == 1.0)
    assert _build(tmp_path, split, sd, f'sw_{split}', win=True).equals(s2)


def test_sw_on_train_is_st_plus_the_past_window_length(tmp_path):
    _, sd, _, _ = _setup(tmp_path)
    st, sw = _build(tmp_path, 'train', sd, 'st'), _build(tmp_path, 'train', sd, 'sw', win=True)
    assert sw.drop('win').equals(st) and 0 <= sw['win'].min() and sw['win'].max() <= 11 / 14 + 1e-6


def test_extra_build_kind_s2_and_sw_write_their_own_sources_and_encode_as_blocks(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    for split, n, seed in (('train', 80, 1), ('val', 40, 2), ('test', 20, 3)):
        _store(n, seed, SPLIT_DAYS[split]).save(out / f'feeds_{split}.npz')
    sd, _, _ = _stats_dir(tmp_path)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    read = lambda d: _read(sorted(d.glob('*.parquet')))
    X = out / 'extra_src'
    for kind in ('st', 's2', 'sw'):
        for split in ('train', 'val', 'test'):
            r = run('extra-build', '--kind', kind, '--split', split, '--stats-dir', str(sd))
            assert r.exit_code == 0, r.output
    st_bytes = {p: p.read_bytes() for p in X.glob('st_*/*.parquet')}
    for split in ('train', 'val', 'test'):
        direct = _read(
            build_st(
                out,
                split,
                sd,
                tmp_path / f'direct_{split}',
                HALF_LIFE,
                SMOOTH,
                random_lag=split == 'train',
                log=lambda *_: None,
            )
        )
        assert read(X / f'st_{split}').equals(direct)
        s2, sw = read(X / f's2_{split}'), read(X / f'sw_{split}')
        assert s2.columns == sw.columns == ['feed_id', 'item_id', *STAT_FEATURES, 'win']
        assert sw.drop('win').equals(direct) and (split == 'train') != s2.drop('win').equals(direct)
    r = run(
        'nn-extra-encode',
        '--name',
        's2',
        *(v for s in ('train', 'val', 'test') for v in ('--source', f'{s}={X / f"s2_{s}"}')),
    )
    assert r.exit_code == 0, r.output
    assert st_bytes == {p: p.read_bytes() for p in X.glob('st_*/*.parquet')} and not list(out.glob('xext_*_st*'))
    for split in ('train', 'val', 'test'):
        assert extra_path(out, split, 's2').exists()
    store = load_store(out, 'val', ['s2'])
    assert (
        'x_s2_win' in store.columns
        and 'x_s2_it_ctr_exp' in store.columns
        and store.x_extra.shape[1] >= len(STAT_FEATURES) + 1
    )
    assert np.all(store.x_extra[:, store.columns.index('x_s2_win') - 2] == 1.0)

    for args in (
        ['--kind', 's2', '--split', 'val', '--tag', 'stale'],
        ['--kind', 's2', '--split', 'val', '--tag', 'c2', '--cutoff-day', '20713'],
        ['--kind', 'sp', '--split', 'val', '--stats-dir', str(sd)],
    ):
        r = run('extra-build', *args)
        assert r.exit_code == 2 and 'Usage' in r.output, (args, r.output)
    r = run('nn-train', '--label', 'T', '--history', '--epochs', '1', '--extra', 's2', '--skip-test')
    assert r.exit_code == 0 and (out / 'T_b_hist_xs2_s0_val.parquet').exists(), r.output


def test_within_feed_auc_counts_ordered_pairs_with_half_for_ties():
    f = pl.DataFrame(
        {
            'feed_id': [1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4],
            'target': [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
            'v': [3.0, 1.0, 3.0, 0.5, 1.0, 2.0, 1.0, 1.0, 1.0, 0.0, 5.0],
        }
    )
    a = within_feed_auc(f, 'v')

    assert a['feed_id'].to_list() == [1, 3, 4]
    np.testing.assert_allclose(a['auc'].to_numpy(), [0.375, 0.5, 0.0])


def _gate_setup(tmp_path, future_clicks: float):
    rng = np.random.default_rng(0)
    n_feeds, m = 3000, 6
    q = rng.uniform(0.02, 0.5, 201)
    item = np.stack([rng.choice(np.arange(1, 201), m, replace=False) for _ in range(n_feeds)])
    p = q[item] / q[item].sum(1, keepdims=True)
    click = np.stack([rng.multinomial(1, pi) for pi in p]).astype(np.int8)
    np.savez(
        tmp_path / 'feeds_train.npz',
        feed_id=np.arange(n_feeds, dtype=np.int64) * 7 + 1,
        offsets=np.arange(0, n_feeds * m + 1, m, dtype=np.int64),
        day=np.where(np.arange(n_feeds) % 2 == 0, 20708, 20709).astype(np.int16),
        item_id=item.reshape(-1).astype(np.int64),
        cat=(item.reshape(-1) % 10).astype(np.int16),
        target=click.reshape(-1),
    )
    rows = []
    for it in range(1, 201):
        for d in DATA_DAYS:
            n = 400
            rows.append(
                (
                    it,
                    d,
                    n,
                    float(rng.binomial(n, q[it] * (future_clicks if d > 20710 else 1.0))),
                    n * 0.5,
                    n * 20.0,
                    it % 10,
                )
            )
    sd = tmp_path / 'stats'
    sd.mkdir()
    item_day = pl.DataFrame(
        rows,
        schema={
            'item_id': pl.Int32,
            'day': pl.Int16,
            'n': pl.UInt32,
            'clicks': pl.Float32,
            'expected': pl.Float32,
            'pos_sum': pl.Float32,
            'category_id': pl.Int8,
        },
        orient='row',
    )
    item_day.write_parquet(sd / 'item_day.parquet')
    item_day.group_by('category_id', 'day').agg(
        pl.col('n').sum(), pl.col('clicks', 'expected', 'pos_sum').sum()
    ).write_parquet(sd / 'cat_day.parquet')
    (sd / 'scan.json').write_text(json.dumps({'global_ctr': 0.25}))
    return sd


def test_side_gate_compares_the_sides_on_feeds_with_both_windows(tmp_path):
    sd = _gate_setup(tmp_path, future_clicks=1.0)
    lines = []
    res = side_gate(tmp_path, sd, HALF_LIFE, SMOOTH, sample_feeds=10_000, features=('it_ctr_exp',), log=lines.append)

    with np.load(tmp_path / 'feeds_train.npz') as z:
        lag = pl.DataFrame({'feed_id': z['feed_id']}).select(feed_lag(pl.col('feed_id')).alias('v'))['v'].to_numpy()
    assert res['eligible'] == res['feeds'] == int((lag == 3).sum()) and 300 < res['feeds'] < 600
    assert set(res['groups']) == {'day 20708 lag 3', 'day 20709 lag 3'} and res['span'] == [FIRST, LAST]
    assert res['days']['past'] == pytest.approx(4.5, abs=0.1) and res['days']['future'] == pytest.approx(4.5, abs=0.1)
    assert res['days']['past_with_data'] == pytest.approx(4.5, abs=0.1) and res['days']['future_with_data'] == 3.0
    r = res['features']['it_ctr_exp']
    assert r['past'] > 0.6 and r['future'] > 0.6 and abs(r['ratio'] - 1) < 0.15 and r['ok'] and res['ok']
    assert r['ratio'] == pytest.approx((r['future'] - 0.5) / (r['past'] - 0.5)) and r['diff'] == pytest.approx(
        r['future'] - r['past']
    )
    assert any('FAIR: use s2' in s for s in lines) and any('ratio of the excess' in s for s in lines)

    both = side_gate(tmp_path, sd, HALF_LIFE, SMOOTH, log=lines.append)
    assert both['ok'] and both['features']['it_n']['ratio'] is None and not both['features']['it_n']['ok']
    assert any('it_n:' in s and 'n/a' in s and '(information)' in s for s in lines)
    assert not side_gate(tmp_path, sd, HALF_LIFE, SMOOTH, features=('it_n', 'it_ctr_exp'), log=lambda *_: None)['ok']

    fut = _read(
        build_st(
            tmp_path,
            'train',
            sd,
            tmp_path / 'fut',
            HALF_LIFE,
            SMOOTH,
            random_lag=True,
            direction='future',
            log=lambda *_: None,
        )
    )
    with np.load(tmp_path / 'feeds_train.npz') as z:
        fid = z['feed_id']
        keys = pl.DataFrame({'feed_id': np.repeat(fid, 6), 'item_id': z['item_id'], 'target': z['target']})
    j = fut.join(keys, on=['feed_id', 'item_id']).filter(pl.col('feed_id').is_in(fid[lag == 3]))
    assert within_feed_auc(j, 'it_ctr_exp')['auc'].mean() == pytest.approx(r['future'], abs=1e-9)
    with pytest.raises(ValueError, match='no train feed'):
        side_gate(tmp_path, sd, min_days=6, log=lambda *_: None)


def test_side_gate_fails_when_the_future_side_knows_less_and_the_cli_returns_the_verdict(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    sd = _gate_setup(out, future_clicks=0.0)
    res = side_gate(out, sd, HALF_LIFE, SMOOTH, log=lambda *_: None)
    r = res['features']['it_ctr_exp']
    assert r['past'] > 0.6 and r['ratio'] < 0.5 and not r['ok'] and not res['ok']
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), 's2-gate', *a])
    bad = run('--stats-dir', str(sd))
    assert bad.exit_code == 1 and 'NOT FAIR: add only win (sw)' in bad.output and 'it_n:' in bad.output, bad.output
    fair = tmp_path / 'fair'
    fair.mkdir()
    fair_sd = _gate_setup(fair, future_clicks=1.0)
    (out / 'feeds_train.npz').write_bytes((fair / 'feeds_train.npz').read_bytes())
    good = run('--stats-dir', str(fair_sd), '--feeds', '300')
    assert good.exit_code == 0 and 'FAIR: use s2' in good.output and '300 of' in good.output, good.output
    assert run().exit_code == 2
    (sd / 'scan.json').write_text(json.dumps({'global_ctr': 0.25, 'splits': ['val']}))
    scoped = run('--stats-dir', str(sd))
    assert scoped.exit_code == 2 and 'not of train' in scoped.output, scoped.output
