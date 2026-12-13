from __future__ import annotations

import glob

import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.stats import LAST_DAY
from avito_ranker_v8 import agepop, train
from avito_ranker_v8.crosspop import build as build_crosspop, half
from avito_ranker_v8.e4 import E4, E4Store

AGES, KS = (2, 4), (0, 4, 7)


@pytest.fixture(scope='module')
def built(env):
    build_crosspop(chunk=1)
    agepop.build(ages=AGES, ks=KS, chunk=1)
    return env


def test_snapshot_ranges_follow_latest_feed_per_day():
    feed = np.array([1, 2, 3, 4, 5])
    user = np.array([7, 7, 7, 8, 7])
    ts = np.array([10, 20, 30, 10, 40])
    day = np.array([0, 0, 2, 1, 5])
    r = agepop.ranges(feed, user, ts, day, 7).sort('feed_id')

    assert r['feed_id'].to_list() == [2, 3, 4, 5]
    assert r['start'].to_list() == [0, 2, 1, 5] and r['end'].to_list() == [2, 5, 7, 7]


def test_lookup_takes_last_change_at_or_before_cut():
    keys = np.array([(7 << agepop.SHIFT) | 1, (7 << agepop.SHIFT) | 4, (9 << agepop.SHIFT) | 0])
    vals = np.array([[10] * 6, [20] * 6, [30] * 6], np.uint8)
    out = agepop.lookup((keys, vals), np.array([7, 7, 7, 7, 9, 8]), np.array([0, 1, 3, 9, 2, 5]))
    assert out[:, 0].tolist() == [0, 10, 10, 20, 30, 0]
    assert agepop.lookup((keys, vals), np.array([7]), np.array([-1]))[0, 0] == 0


def brute(raw, item, side, cut_day):
    f = raw.filter(pl.col('day') <= cut_day)
    mine = f.filter(pl.col('half') == side)
    imp = mine.select('item_id', 'target').explode('item_id', 'target').filter(pl.col('item_id') == item)
    latest = f.sort('user_id', 'timestamp', 'feed_id').group_by('user_id').last().filter(pl.col('half') == side)
    h = (
        latest.select('history__item_id', 'history__event_type')
        .explode('history__item_id', 'history__event_type')
        .filter(pl.col('history__item_id') == item)
    )
    e = h['history__event_type'].to_numpy()
    return np.array(
        [
            imp.height,
            int(imp['target'].sum() or 0),
            len(e),
            int((e == 1).sum()),
            int(((e >= 2) & (e <= 4)).sum()),
            int((e >= 5).sum()),
        ]
    )


def test_train_caches_match_brute_force_causal_counts(built):
    files = sorted(glob.glob(str(C.DATA / 'train' / 'impressions' / '*.parquet')))
    raw = pl.concat(
        [
            pl.read_parquet(
                f,
                columns=[
                    'feed_id',
                    'timestamp',
                    'user_id',
                    'item_id',
                    'target',
                    'history__item_id',
                    'history__event_type',
                ],
            )
            for f in files
        ]
    )
    raw = raw.with_columns(
        pl.Series('day', C.msk_day(raw['timestamp'].to_numpy())), pl.Series('half', half(raw['user_id'].to_numpy()))
    )
    rng = np.random.default_rng(1)
    nonzero = 0
    for store in ('train_0_1', 'train_1_2'):
        fe, ca = np.load(C.STORE / store / 'feeds.npz'), np.load(C.STORE / store / 'cand.npz')
        rep = np.diff(fe['c_off'])
        day = np.repeat(C.msk_day(fe['ts']), rep)
        other = 1 - np.repeat(half(fe['user_id']), rep)
        for a in AGES:
            cache = np.load(C.STORE / store / f'crosspop_a{a}.npy')
            for r in rng.choice(len(ca['item']), 25, replace=False):
                want = agepop.quantize(brute(raw, int(ca['item'][r]), int(other[r]), int(day[r]) - a)[None])[0]
                np.testing.assert_array_equal(cache[r], want, err_msg=f'{store} row {r} age {a}')
                nonzero += int(want[0] > 0 and want[2] > 0)
        older, newer = np.load(C.STORE / store / 'crosspop_a4.npy'), np.load(C.STORE / store / 'crosspop_a2.npy')
        assert (older[:, :2] <= newer[:, :2]).all()
    assert nonzero >= 10


def test_val_cuts_and_meta(built):
    meta = __import__('json').loads((C.STORE / agepop.META).read_text())
    assert meta['last_day'] == LAST_DAY and meta['ages'] == list(AGES) and meta['ks'] == list(KS)
    k0, k7 = np.load(C.STORE / 'val' / 'crosspop_k0.npy'), np.load(C.STORE / 'val' / 'crosspop_k7.npy')
    assert (k7[:, :2] <= k0[:, :2]).all() and (k7[:, 0] == 0).mean() >= (k0[:, 0] == 0).mean()


def test_store_draws_eligible_ages_and_reads_their_cache(built):
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True, pop_age=AGES, seed=3)
    idx = np.arange(st.n)
    ages = {e: st.feed_ages(idx, e)[0] for e in range(6)}
    di = st.day[idx] - st.pop_first
    for e, a in ages.items():
        assert set(np.unique(a)) <= set(AGES)
        ok = di - a >= 1
        assert ok[di - 1 >= min(AGES)].all()
    assert any((ages[0] != ages[e]).any() for e in range(1, 6))
    b = st.batch_np(idx[:16], epoch=2)
    age, cover = st.feed_ages(idx[:16], 2)
    np.testing.assert_array_equal(b['pop_age'], age)
    np.testing.assert_array_equal(cover, np.maximum(di[:16] - age + 1, 0))
    for r in range(16):
        rows = np.arange(st.c_off[r], st.c_off[r + 1])
        want = agepop.dequantize(np.load(C.STORE / 'train_0_1' / f'crosspop_a{int(age[r])}.npy')[rows])
        np.testing.assert_array_equal(b['xc'][r, : len(rows), 5:], want)


def test_eval_store_age_and_both_halves(built):
    st = E4Store(C.STORE / 'val', 32, crosspop=True, pop_age=AGES, pop_k=4)
    b = st.batch_np(np.arange(5))
    assert (b['pop_age'] == st.day[:5] - (LAST_DAY - 4)).all()
    assert (b['pop_cover'] == LAST_DAY - 4 - st.pop_first + 1).all()
    rows = np.arange(st.c_off[0], st.c_off[1])
    np.testing.assert_array_equal(
        b['xc_alt'][0, : len(rows), 5:], agepop.dequantize(np.load(C.STORE / 'val' / 'crosspop_k4_alt.npy')[rows])
    )


def test_age_input_changes_scores_and_survives_reload(built):
    st = E4Store(C.STORE / 'val', 32, crosspop=True, pop_age=AGES)
    b = st.batch(np.arange(6), 'cpu')
    model = E4(
        n_x=11,
        d=24,
        heads=4,
        layers=1,
        decoder_layers=1,
        lmax=32,
        dropout=0,
        metrics=4,
        metric_dim=8,
        numeric_encoding=True,
        time_context=True,
        cross_relations=True,
        calibrated=True,
        pop_age=True,
    ).eval()
    s = model(b)
    shifted = model({**b, 'pop_age': b['pop_age'] + 5})
    assert not torch.allclose(s[b['c_valid']], shifted[b['c_valid']])
    loaded = E4.from_cfg(model.cfg)
    loaded.load_state_dict(model.state_dict())
    torch.testing.assert_close(loaded(b), s)
    plain = E4(n_x=11, d=24, heads=4, layers=1, decoder_layers=1, lmax=32, dropout=0)
    assert plain.cfg['pop_age'] is False


def test_e4age_training_exports_aged_val(built):
    tag = 'eage'
    args = [
        '--arch',
        'e4',
        '--train',
        'train_0_1',
        '--tag',
        tag,
        '--calibrated',
        '--crosspop',
        '--pop_age',
        *map(str, AGES),
        '--stats_drop',
        '0.3',
        '--cdrop',
        '0.5',
        '--time_context',
        '--numeric_encoding',
        '--lmax',
        '32',
        '--d',
        '24',
        '--heads',
        '4',
        '--layers',
        '1',
        '--decoder_layers',
        '1',
        '--metrics',
        '2',
        '--metric_dim',
        '8',
        '--nearest',
        '0',
        '--cross_relations',
        '--click_form',
        'vs_negatives',
        '--aux',
        '5',
        '--pos_dropout',
        '1',
        '--budget',
        '500',
        '--score_budget',
        '500',
        '--cycles',
        '1',
        '--max_steps',
        '6',
        '--warmup',
        '2',
        '--ckpt_every',
        '100',
        '--eval_every',
        '100',
        '--workers',
        '1',
        '--device',
        'cpu',
        '--score_test',
    ]
    done = train.main(args)
    assert not done['skipped_updates']
    _, cfg = train.load_model(tag, 'cpu')
    assert cfg['pop_age'] and cfg['pop_ages'] == list(AGES)
    out = {s: pl.read_parquet(C.art(f'e4_{tag}_{s}.parquet')) for s in ('val', 'test', 'val_k4', 'val_k7')}
    for s, fr in out.items():
        assert fr['score'].is_finite().all() and fr.select('feed_id', 'item_id').n_unique() == fr.height, s
    assert not out['val_k7']['score'].equals(out['val']['score'])
    train.main(['--predict_e4', tag, '--device', 'cpu', '--workers', '1', '--score_budget', '500'])
    assert pl.read_parquet(C.art(f'e4_{tag}_val.parquet')).equals(out['val'])
    assert pl.read_parquet(C.art(f'e4_{tag}_val_k7.parquet')).equals(out['val_k7'])


def test_pop_age_flag_needs_crosspop(env):
    with pytest.raises(SystemExit):
        train.main(['--arch', 'e4', '--train', 'train_0_1', '--tag', 'bad', '--pop_age', '2', '--device', 'cpu'])


def test_e5_with_age_exports_three_members_and_content_does_not_age(built):
    tag = 'e5age'
    args = [
        '--arch',
        'e5',
        '--train',
        'train_0_1',
        '--tag',
        tag,
        '--calibrated',
        '--crosspop',
        '--pop_age',
        *map(str, AGES),
        '--stats_drop',
        '0.3',
        '--cdrop',
        '0.5',
        '--time_context',
        '--numeric_encoding',
        '--lmax',
        '32',
        '--d',
        '24',
        '--heads',
        '4',
        '--layers',
        '1',
        '--decoder_layers',
        '1',
        '--jx_layers',
        '1',
        '--metrics',
        '2',
        '--metric_dim',
        '8',
        '--nearest',
        '0',
        '--cross_relations',
        '--click_form',
        'vs_negatives',
        '--aux',
        '5',
        '--pos_dropout',
        '1',
        '--budget',
        '500',
        '--score_budget',
        '500',
        '--cycles',
        '1',
        '--max_steps',
        '6',
        '--warmup',
        '2',
        '--ckpt_every',
        '100',
        '--eval_every',
        '100',
        '--workers',
        '1',
        '--device',
        'cpu',
        '--score_test',
    ]
    done = train.main(args)
    assert not done['skipped_updates']
    net, cfg = train.load_model(tag, 'cpu')
    assert cfg['arch'] == 'e5' and cfg['pop_age'] and cfg['e4']['pop_age'] and net.n_gate == 6 + 6
    out = {
        (p, s): pl.read_parquet(C.art(f'{p}_{tag}_{s}.parquet'))
        for p in ('e5', 'e5c', 'e5j')
        for s in ('val', 'test', 'val_k4', 'val_k7')
    }
    for key, fr in out.items():
        assert fr['score'].is_finite().all() and fr.select('feed_id', 'item_id').n_unique() == fr.height, key
    assert out['e5j', 'val_k7'].equals(out['e5j', 'val'])
    assert not out['e5c', 'val_k7']['score'].equals(out['e5c', 'val']['score'])


def test_plain_pop6_model_exports_aged_val_when_caches_exist(built):
    tag = 'eplain'
    args = [
        '--arch',
        'e4',
        '--train',
        'train_0_1',
        '--tag',
        tag,
        '--calibrated',
        '--crosspop',
        '--stats_drop',
        '0.3',
        '--time_context',
        '--numeric_encoding',
        '--lmax',
        '32',
        '--d',
        '24',
        '--heads',
        '4',
        '--layers',
        '1',
        '--decoder_layers',
        '1',
        '--metrics',
        '2',
        '--metric_dim',
        '8',
        '--nearest',
        '0',
        '--cross_relations',
        '--click_form',
        'vs_negatives',
        '--aux',
        '5',
        '--pos_dropout',
        '1',
        '--budget',
        '500',
        '--score_budget',
        '500',
        '--cycles',
        '1',
        '--max_steps',
        '4',
        '--warmup',
        '2',
        '--ckpt_every',
        '100',
        '--eval_every',
        '100',
        '--workers',
        '1',
        '--device',
        'cpu',
        '--score_test',
    ]
    train.main(args)
    val = pl.read_parquet(C.art(f'e4_{tag}_val.parquet'))
    k7 = pl.read_parquet(C.art(f'e4_{tag}_val_k7.parquet'))
    assert k7.select('feed_id', 'item_id').equals(val.select('feed_id', 'item_id'))
    assert not k7['score'].equals(val['score'])
