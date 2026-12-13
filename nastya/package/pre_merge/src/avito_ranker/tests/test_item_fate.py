import json

import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.extras import item_fate as fm
from avito_ranker.extras.item_fate import (
    DAY_SLOTS,
    DEFAULT_CHANNELS,
    QUANT,
    Channel,
    CoveredClock,
    FateIndex,
    attach_fate,
    build_index,
    build_store_fate,
    fate_path,
    fate_values,
    load_fate,
    save_fate,
    summarize,
)
from avito_ranker.nn.distill import store_fingerprint
from avito_ranker.nn.fate import fate_loss, fresh_linear
from avito_ranker.nn.ranker import (
    FeedBatcher,
    FeedRanker,
    HistoryFeedRanker,
    load_ranker_checkpoint,
    score_fate,
    train_ranker,
)
from tests.test_nn_ranker import _toy_store
from tests.test_numeric import _cli_setup

DAY = 86400
GAP = (5 * DAY, 7 * DAY)
T0 = 1_788_642_048


def _synthetic(n_feeds=400, n_items=150, n_users=60, days=12, seed=0):
    rng = np.random.default_rng(seed)
    span = np.r_[
        rng.integers(0, GAP[0] // QUANT, n_feeds // 2),
        rng.integers(GAP[1] // QUANT, days * DAY // QUANT, n_feeds - n_feeds // 2),
    ]
    ts = T0 + np.sort(span) * QUANT
    ts[:3] = ts[0]
    feed_ids = rng.permutation(np.arange(10, 10 + 3 * n_feeds, 3))
    users = np.where(rng.random(n_feeds) < 0.2, 0, rng.integers(1, n_users, n_feeds))
    feed, item, f5 = [], [], []
    for g in range(n_feeds):
        m = int(rng.integers(2, 8))
        its = rng.choice(n_items, m, replace=False) * 7 + 1000
        vals = rng.random(len(its))
        if g % 37 == 0:
            its, vals = np.r_[its, its[0]], np.r_[vals, vals[0]]
        feed += [feed_ids[g]] * len(its)
        item += its.tolist()
        f5 += vals.tolist()
    return (
        {'feed_ids': feed_ids, 'feed_ts': ts, 'feed_users': users},
        {'feed': np.array(feed), 'item': np.array(item), 'f5': np.array(f5, np.float32)},
    )


def _brute(ft, rows, channels):
    """Direct count over every impression for every row (definitions of the module docstring)."""
    fid, ts, us = ft['feed_ids'], ft['feed_ts'], ft['feed_users']
    u_ts = np.unique(ts)
    cut = np.zeros(len(u_ts), np.int64)
    for i in range(1, len(u_ts)):
        d = u_ts[i] - u_ts[i - 1]
        cut[i] = cut[i - 1] + (d - QUANT if d > fm.GAP_MIN else 0)
    slot_of_ts = dict(zip(u_ts.tolist(), ((u_ts - u_ts[0] - cut) // QUANT).tolist()))
    last = max(slot_of_ts.values())
    fslot = {f: slot_of_ts[t] for f, t in zip(fid.tolist(), ts.tolist())}
    fuser = dict(zip(fid.tolist(), us.tolist()))
    R = len(rows['feed'])
    out = np.full((R, len(channels)), np.nan)
    for r in range(R):
        f, i = int(rows['feed'][r]), int(rows['item'][r])
        s0 = fslot[f]
        same_item = np.flatnonzero(rows['item'] == i)
        for k, c in enumerate(channels):
            lo, hi = c.lo_days * DAY_SLOTS, c.hi_days * DAY_SLOTS
            if s0 + hi > last:
                continue
            inwin = [q for q in same_item if s0 + lo < fslot[int(rows['feed'][q])] <= s0 + hi]
            other = [q for q in inwin if fuser[f] == 0 or fuser[int(rows['feed'][q])] != fuser[f]]
            if c.kind == 'alive':
                out[r, k] = float(len(other) > 0)
            elif c.kind == 'expo':
                out[r, k] = np.log1p(len(other))
            elif inwin:
                q = max(inwin, key=lambda q: (fslot[int(rows['feed'][q])], int(rows['feed'][q]), q))
                out[r, k] = rows['f5'][q] - rows['f5'][r]
    return out


CH = tuple(Channel.parse(n) for n in ('alive_0_1', 'alive_1_3', 'alive_3_6', 'expo_0_3', 'f5d_0_3', 'f5d_1_3'))


def _index(ft, rows):
    return FateIndex.build(rows['item'], rows['feed'], rows['f5'], ft['feed_ids'], ft['feed_ts'], ft['feed_users'])


@pytest.mark.parametrize('seed', [0, 1])
def test_targets_match_a_brute_force_count(seed):
    ft, rows = _synthetic(seed=seed)
    got = fate_values(_index(ft, rows), rows['feed'], rows['item'], CH, chunk=97)
    want = _brute(ft, rows, CH)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_allclose(got[~np.isnan(got)], want[~np.isnan(want)], rtol=1e-6, atol=1e-6)
    ob = ~np.isnan(got)
    assert ob[:, 0].mean() > ob[:, 2].mean() > 0.2
    assert 0.1 < np.nanmean(got[:, 0]) < 0.95


def test_clock_cuts_the_gap_and_censoring_stops_at_the_last_slot():
    ft, rows = _synthetic()
    clock = CoveredClock.from_timestamps(ft['feed_ts'])
    assert len(clock.gaps) == 1
    a, b = clock.gaps[0]
    assert b - a >= 2 * DAY and int(clock.slot(np.array([b]))[0]) == int(clock.slot(np.array([a]))[0]) + 1
    assert clock.to_dict()['covered_days'] < 12 - 1.9
    with pytest.raises(ValueError, match='grid'):
        CoveredClock.from_timestamps(np.array([T0, T0 + 100]))
    with pytest.raises(ValueError, match='inside the cut'):
        clock.slot(np.array([a + QUANT]))
    v = fate_values(_index(ft, rows), rows['feed'], rows['item'], CH)
    slot = dict(zip(ft['feed_ids'].tolist(), clock.slot(ft['feed_ts']).tolist()))
    s0 = np.array([slot[f] for f in rows['feed'].tolist()])
    for k, c in enumerate(CH):
        observed = s0 + c.hi_days * DAY_SLOTS <= clock.last_slot
        if c.kind == 'f5d':
            assert not (~np.isnan(v[:, k]) & ~observed).any()
        else:
            np.testing.assert_array_equal(~np.isnan(v[:, k]), observed)


def test_same_person_and_same_slot_never_count_anonymous_feeds_do():
    D, H = DAY_SLOTS * QUANT, 300 * QUANT
    ft = {
        'feed_ids': np.array([1, 2, 3, 4, 5, 6]),
        'feed_ts': T0 + np.array([0, H, 0, H, 0, 3 * D]),
        'feed_users': np.array([7, 7, 0, 0, 8, 9]),
    }
    rows = {
        'feed': np.array([1, 2, 3, 4, 5, 6]),
        'item': np.array([5, 5, 6, 6, 5, 5]),
        'f5': np.array([0.1, 0.3, 0.2, 0.5, 0.4, 0.9], np.float32),
    }
    idx = FateIndex.build(
        rows['item'], rows['feed'], rows['f5'], ft['feed_ids'], ft['feed_ts'], ft['feed_users'], min_gap=10 * DAY
    )
    v = fate_values(idx, rows['feed'], rows['item'], (Channel.parse('alive_0_1'), Channel.parse('f5d_0_1')))

    assert v[0, 0] == 0 and v[0, 1] == pytest.approx(0.3 - 0.1)
    assert v[2, 0] == 1 and v[2, 1] == pytest.approx(0.5 - 0.2)
    assert v[4, 0] == 1


def test_index_of_the_needed_items_only_gives_the_same_values():
    ft, rows = _synthetic(seed=3)
    need = np.unique(rows['item'])[::3]
    keep = np.isin(rows['item'], need)
    sub = {k: v[keep] for k, v in rows.items()}
    full = fate_values(_index(ft, rows), sub['feed'], sub['item'], CH)
    part = fate_values(_index(ft, sub), sub['feed'], sub['item'], CH)
    np.testing.assert_array_equal(full, part)
    with pytest.raises(ValueError, match='not in the index'):
        fate_values(_index(ft, sub), rows['feed'], rows['item'], CH)


def test_channel_names_parse_and_refuse():
    assert [c.name for c in DEFAULT_CHANNELS] == ['alive_0_1', 'alive_1_3', 'alive_3_6', 'expo_0_3', 'f5d_0_3']
    assert Channel.parse('expo_0_3').slots() == (0, 3 * DAY_SLOTS) and Channel.parse('f5d_0_3').loss == 'reg'
    for bad in ('alive_3_1', 'foo_0_1', 'alive_0', 'alive_0_0.0001'):
        with pytest.raises(ValueError):
            Channel.parse(bad)


def _write_impressions(directory, ft, rows, n_files=3):
    directory.mkdir(parents=True, exist_ok=True)
    fr = pl.DataFrame(
        {'feed_id': rows['feed'].astype(np.int32), 'item_id': rows['item'].astype(np.int32), 'f5': rows['f5']}
    ).with_row_index('r')
    lists = fr.group_by('feed_id', maintain_order=True).agg(pl.col('item_id'), pl.col('f5'))
    feeds = pl.DataFrame(
        {
            'feed_id': ft['feed_ids'].astype(np.int32),
            'timestamp': ft['feed_ts'].astype(np.int32),
            'user_id': ft['feed_users'].astype(np.int32),
        }
    ).join(lists, on='feed_id', how='left')
    for k, part in enumerate(np.array_split(np.arange(feeds.height), n_files)):
        feeds[part.tolist()].write_parquet(directory / f'part-{k:05d}.parquet')
    return sorted(directory.glob('*.parquet'))


def test_scan_of_parquet_files_builds_the_same_index(tmp_path):
    ft, rows = _synthetic(seed=4)
    files = _write_impressions(tmp_path / 'imp', ft, rows)
    need = np.unique(rows['item'])[::2]
    a = build_index(files, need, log=lambda *_: None)
    keep = np.isin(rows['item'], need)
    b = _index(ft, {k: v[keep] for k, v in rows.items()})
    for f in ('key', 'f5', 'ukey', 'items', 'feeds', 'feed_slot', 'feed_user'):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    assert a.clock == b.clock


def _toy_with_impressions(tmp_path, n_feeds=60, seed=5):
    store = _toy_store(n_feeds, seed=seed)
    rng = np.random.default_rng(seed)
    store.item_id = rng.integers(0, 25, len(store.item_id)).astype(np.int64) * 11 + 100
    for g in range(store.n_feeds):
        a, b = store.offsets[g], store.offsets[g + 1]
        store.item_id[a:b] = rng.choice(25, b - a, replace=False) * 11 + 100
    span = np.sort(
        np.r_[
            rng.integers(0, GAP[0] // QUANT, n_feeds // 2),
            rng.integers(GAP[1] // QUANT, 12 * DAY // QUANT, n_feeds - n_feeds // 2),
        ]
    )
    ft = {'feed_ids': store.feed_id.copy(), 'feed_ts': T0 + span * QUANT, 'feed_users': rng.integers(0, 15, n_feeds)}
    rows = {
        'feed': np.repeat(store.feed_id, np.diff(store.offsets)),
        'item': store.item_id.copy(),
        'f5': rng.random(len(store.item_id)).astype(np.float32),
    }
    return store, ft, rows


def test_build_store_fate_writes_aligned_targets_and_attach_standardises(tmp_path):
    store, ft, rows = _toy_with_impressions(tmp_path)
    out = tmp_path / 'nn'
    out.mkdir()
    store.save(out / 'feeds_train.npz')
    files = _write_impressions(tmp_path / 'train' / 'impressions', ft, rows)
    meta = build_store_fate(out, files, 'train', CH, log=lambda *_: None)
    raw = np.load(fate_path(out))['values'].astype(np.float32)
    want = _brute(ft, rows, CH)
    np.testing.assert_allclose(raw, want.astype(np.float16).astype(np.float32), equal_nan=True, atol=2e-3)
    assert (
        meta['rows'] == len(store.target)
        and meta['clock']['gaps']
        and json.loads(fate_path(out).with_suffix('.json').read_text())['summary']
    )
    attach_fate(store, out, 'train', ['alive_1_3', 'expo_0_3'])
    ftg = store.fate
    assert [c.name for c in ftg.channels] == ['alive_1_3', 'expo_0_3'] and ftg.losses == ('bce', 'reg')
    e = ftg.values[:, 1]
    assert abs(np.nanmean(e)) < 0.05 and abs(np.nanstd(e) - 1) < 0.05
    np.testing.assert_array_equal(np.isnan(ftg.values[:, 0]), np.isnan(raw[:, 1]))
    other = _toy_store(60, seed=6)
    with pytest.raises(ValueError, match='another store'):
        attach_fate(other, out, 'train')
    with pytest.raises(ValueError, match='channels'):
        load_fate(fate_path(out), names=['alive_9_10'])
    with pytest.raises(ValueError, match='not saved'):
        store.save(out / 'x.npz')
    sub = store.subset(store.feed_id[:5])
    np.testing.assert_array_equal(sub.fate.values, ftg.values[: store.offsets[5]])


def test_fresh_linear_leaves_the_global_generator_alone():
    torch.manual_seed(3)
    a = torch.rand(5)
    torch.manual_seed(3)
    layer = fresh_linear(16, 4)
    b = torch.rand(5)
    assert torch.equal(a, b) and layer.weight.abs().max() <= 0.25 and torch.all(layer.bias == 0)
    assert torch.equal(fresh_linear(16, 4).weight, layer.weight)


@pytest.mark.parametrize('hist', [False, True])
def test_model_with_fate_heads_starts_as_the_model_without(hist):
    kw = dict(d=16, hidden=(32,), dropout=0.0, pos_mode='tower', aux_head=True, num_emb='ple', num_bins=4, num_dim=4)
    make = (
        (lambda **k: HistoryFeedRanker(2, n_layers=1, n_heads=2, max_hist=6, **kw, **k))
        if hist
        else (lambda **k: FeedRanker(2, **kw, **k))
    )
    torch.manual_seed(0)
    plain = make()
    torch.manual_seed(0)
    fate = make(fate_k=3)
    sp, sf = plain.state_dict(), fate.state_dict()
    assert set(sf) - set(sp) == {'fate_out.weight', 'fate_out.bias'}
    for k, v in sp.items():
        assert torch.equal(v, sf[k]), k
    assert fate.fate_out.in_features == fate.head[-1].in_features and fate.fate_out.out_features == 3
    store = _toy_store(6)
    from tests.test_nn_stage_b import _toy_hist

    b = FeedBatcher(store, torch.device('cpu'), _toy_hist(store, L=6) if hist else None).batch(
        np.arange(4), pos_fill=0.0
    )
    plain.eval()
    fate.eval()
    o = fate.outputs(b)
    assert torch.equal(o['score'], plain.score(b)) and torch.equal(o['aux'], plain.outputs(b)['aux'])
    assert o['fate'].shape == (*b['valid'].shape, 3)


def test_fate_loss_by_hand_masks_missing_labels_and_keeps_the_graph():
    torch.manual_seed(1)
    pred = torch.randn(2, 4, 3, requires_grad=True)
    tgt = torch.tensor(
        [
            [[1, 0.5, np.nan], [0, -1, np.nan], [np.nan, 2, np.nan], [1, 0, np.nan]],
            [[0, np.nan, np.nan], [1, 3, np.nan], [0, 0, np.nan], [1, 1, np.nan]],
        ],
        dtype=torch.float32,
    )
    valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
    loss, per, n = fate_loss(pred, tgt, valid, ('bce', 'reg', 'reg'), (1.0, 2.0, 1.0))
    m0 = valid & torch.isfinite(tgt[..., 0])
    m1 = valid & torch.isfinite(tgt[..., 1])
    l0 = torch.nn.functional.binary_cross_entropy_with_logits(pred[..., 0][m0], tgt[..., 0][m0])
    l1 = torch.nn.functional.smooth_l1_loss(pred[..., 1][m1], tgt[..., 1][m1])
    assert torch.allclose(loss, (l0 + 2 * l1) / 4)
    assert (
        torch.allclose(per, torch.stack([l0, l1, torch.tensor(0.0)]).detach())
        and n.tolist() == [6, 6, 0]
        and not per.requires_grad
    )
    loss.backward()
    assert torch.all(pred.grad[..., 2] == 0) and torch.all(pred.grad[0, 3] == 0) and pred.grad[..., 0].abs().sum() > 0
    empty, per_e, n_e = fate_loss(pred, torch.full_like(tgt, float('nan')), valid, ('bce', 'reg', 'reg'))
    assert float(empty.detach()) == 0 and n_e.sum() == 0 and torch.all(per_e == 0) and empty.requires_grad
    big = torch.full_like(tgt, float('nan'))
    big[0, 0, 0] = 1.0
    pred.grad = None
    l_big, _, _ = fate_loss(pred, big, valid, ('bce', 'reg', 'reg'))
    l_big.backward()
    assert torch.isfinite(l_big) and torch.isfinite(pred.grad).all() and (pred.grad != 0).sum() == 1
    with pytest.raises(ValueError):
        fate_loss(pred, tgt, valid, ('bce', 'reg'))
    with pytest.raises(ValueError):
        fate_loss(pred, tgt, valid, ('bce', 'reg', 'poisson'))


def _attach_synthetic(store, rng, k_bin=2, k_reg=1):
    from avito_ranker.extras.item_fate import FateTargets

    x0 = store.x[:, 0].astype(np.float32)
    cols, chans = [], []
    for k in range(k_bin):
        v = (x0 + 0.2 * rng.standard_normal(len(x0)) > 0.5).astype(np.float32)
        v[rng.random(len(v)) < 0.3] = np.nan
        cols.append(v)
        chans.append(Channel.parse(f'alive_{k}_{k + 1}'))
    for k in range(k_reg):
        v = (4 * x0 - 2 + 0.3 * rng.standard_normal(len(x0))).astype(np.float32)
        v[rng.random(len(v)) < 0.4] = np.nan
        cols.append(v)
        chans.append(Channel.parse(f'expo_0_{k + 1}'))
    store.fate = FateTargets(np.stack(cols, 1), tuple(chans), {})
    return store


RECIPE = dict(
    d=8,
    hidden=(16,),
    dropout=0.0,
    batch_feeds=8,
    lr=3e-3,
    eval_every=5,
    device='cpu',
    seed=0,
    position={'pos_mode': 'tower', 'pos_dropout': 0.3, 'aux_weight': 0.5},
    averaging={'ema_decays': [0.99], 'final': 'last'},
)


def test_batcher_carries_the_targets_of_its_rows_and_nan_pads():
    store = _attach_synthetic(_toy_store(30, seed=2), np.random.default_rng(0))
    b = FeedBatcher(store, torch.device('cpu'), fate=True).batch(np.array([4, 0, 9]))
    got = b['fate'][b['idx']].numpy()
    np.testing.assert_array_equal(np.isnan(got), np.isnan(store.fate.values[b['rows']]))
    np.testing.assert_array_equal(np.nan_to_num(got, nan=-9), np.nan_to_num(store.fate.values[b['rows']], nan=-9))
    assert torch.isnan(b['fate'][~b['valid']]).all()
    with pytest.raises(ValueError, match='no attached item-fate'):
        FeedBatcher(_toy_store(5), torch.device('cpu'), fate=True)


def test_train_ranker_learns_the_fate_heads_and_weight_zero_is_the_default_run():
    rng = np.random.default_rng(0)
    train, val = _attach_synthetic(_toy_store(96, seed=4), rng), _toy_store(40, seed=5)
    feeds = np.arange(val.n_feeds)
    _, base = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], epochs=2, **RECIPE)
    _, zero = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], epochs=2, fate={'fate_weight': 0.0}, **RECIPE)
    np.testing.assert_array_equal(base['val_scores'], zero['val_scores'])
    assert 'fate_val_scores' not in base
    model, res = train_ranker(
        train, val, feeds[:10], {'all': feeds}, [0.0], epochs=15, fate={'fate_weight': 1.0}, **{**RECIPE, 'lr': 1e-2}
    )
    fl = [r['fate_loss'] for r in res['log'] if 'fate_loss' in r]
    assert len(fl) >= 10 and fl[-1] < 0.75 * fl[0]
    assert set(res['log'][-1]['fate_channels']) == {'alive_0_1', 'alive_1_2', 'expo_0_1'}
    fv = res['fate_val_scores']
    assert fv.shape == (len(val.target), 3) and np.isfinite(fv).all()
    r = np.corrcoef(fv[:, 0], val.x[:, 0].astype(np.float32))[0, 1]
    assert r > 0.7
    with pytest.raises(ValueError, match='attached'):
        train_ranker(
            _toy_store(20, seed=8), val, feeds[:4], {'all': feeds}, [0.0], epochs=1, fate={'fate_weight': 0.5}, **RECIPE
        )
    with pytest.raises(ValueError, match='tower or none'):
        train_ranker(
            train,
            val,
            feeds[:4],
            {'all': feeds},
            [0.0],
            epochs=1,
            fate={'fate_weight': 0.5},
            **{**RECIPE, 'position': {'pos_mode': 'input'}},
        )

    m2 = FeedRanker(2, d=8, hidden=(16,), dropout=0.0, pos_mode='tower', aux_head=True, fate_k=3)
    m2.load_state_dict(model.state_dict())
    vb = FeedBatcher(_toy_store(40, seed=5), torch.device('cpu'))
    np.testing.assert_allclose(score_fate(m2, vb), fv, rtol=1e-5, atol=1e-5)


def test_cli_fate_build_then_nn_train_with_fate_heads_and_rescore(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    store = FeedStore_load(out / 'feeds_train.npz')
    rng = np.random.default_rng(9)
    for g in range(store.n_feeds):
        a, b = store.offsets[g], store.offsets[g + 1]
        store.item_id[a:b] = rng.choice(20, b - a, replace=False) * 13 + 7
    store.save(out / 'feeds_train.npz')
    span = np.sort(
        np.r_[
            rng.integers(0, GAP[0] // QUANT, 40), rng.integers(GAP[1] // QUANT, 12 * DAY // QUANT, store.n_feeds - 40)
        ]
    )
    ft = {'feed_ids': store.feed_id, 'feed_ts': T0 + span * QUANT, 'feed_users': rng.integers(0, 30, store.n_feeds)}
    rows = {
        'feed': np.repeat(store.feed_id, np.diff(store.offsets)),
        'item': store.item_id,
        'f5': rng.random(len(store.item_id)).astype(np.float32),
    }
    _write_impressions(tmp_path / 'train' / 'impressions', ft, rows, n_files=2)
    run = lambda args: CliRunner().invoke(main, ['--config', str(cfg)] + args)
    r = run(['fate-build', '--channels', 'alive_0_1,alive_1_3,expo_0_3,f5d_0_3'])
    assert r.exit_code == 0, r.output
    assert fate_path(out).exists() and 'fate train' in r.output
    base = ['nn-train', '--label', 'T', '--history', '--epochs', '1', '--pos-mode', 'tower', '--aux-weight', '0.5']
    bad = run(base + ['--fate-weight', '0.5', '--pos-mode', 'input', '--aux-weight', '0'])
    assert bad.exit_code != 0 and 'tower or none' in bad.output
    bad = run(base + ['--fate-channels', 'alive_0_1'])
    assert bad.exit_code != 0 and 'without --fate-weight' in bad.output
    r = run(base + ['--fate-weight', '0.5'])
    assert r.exit_code == 0, r.output
    stem = 'T_b_hist_tower_aux0.5_fate0.5_s0'
    hp, _ = load_ranker_checkpoint(out / f'{stem}.pt')
    assert (
        hp['fate_k'] == 4
        and hp['fate']['channels'] == ['alive_0_1', 'alive_1_3', 'expo_0_3', 'f5d_0_3']
        and hp['fate']['weight'] == 0.5
    )
    fv = pl.read_parquet(out / f'{stem}_fate_val.parquet')
    assert fv.columns == ['feed_id', 'item_id', 'fate_alive_0_1', 'fate_alive_1_3', 'fate_expo_0_3', 'fate_f5d_0_3']
    assert (
        pl.read_parquet(out / f'{stem}_fate_test.parquet').height
        == pl.read_parquet(out / f'{stem}_test.parquet').height
    )
    assert 'fate' in r.output and 'item-fate targets' in r.output
    r2 = run(['rescore', '--model', str(out / f'{stem}.pt'), '--split', 'val', '--label', 're'])
    assert r2.exit_code == 0, r2.output
    np.testing.assert_allclose(
        pl.read_parquet(out / 're_val.parquet')['score'].to_numpy(),
        pl.read_parquet(out / f'{stem}_val.parquet')['score'].to_numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    r3 = run(base + ['--fate-weight', '0.5', '--fate-channels', 'alive_1_3,expo_0_3', '--skip-test'])
    assert r3.exit_code == 0, r3.output
    hp3, _ = load_ranker_checkpoint(out / 'T_b_hist_tower_aux0.5_fate0.5-alive_1_3-expo_0_3_s0.pt')
    assert hp3['fate_k'] == 2


def FeedStore_load(path):
    from avito_ranker.nn.feeds import FeedStore

    return FeedStore.load(path)


def test_summarize_reports_coverage_by_day_and_click_rates():
    v = np.array([[1, 0.5], [0, np.nan], [np.nan, 1.0], [1, 2.0]], np.float32)
    s = summarize(
        v, (Channel.parse('alive_0_1'), Channel.parse('expo_0_1')), np.array([1, 1, 2, 2]), np.array([1, 0, 0, 0])
    )
    assert s['alive_0_1']['observed'] == 0.75 and s['alive_0_1']['ctr_alive_dead'] == [0.5, 0.0]
    assert s['expo_0_1']['by_day_observed_mean']['2'] == [1.0, 1.5]


def test_save_and_load_roundtrip_and_binary_check(tmp_path):
    v = np.array([[1, 0.5], [0, np.nan], [np.nan, 1.5]], np.float32)
    ch = (Channel.parse('alive_0_1'), Channel.parse('expo_0_1'))
    meta = {'summary': summarize(v, ch)}
    save_fate(tmp_path / 'fate_train.npz', v, ch, 'fp', meta)
    t = load_fate(tmp_path / 'fate_train.npz', 'fp', 3)
    np.testing.assert_allclose(t.values[:, 1], (v[:, 1] - 1.0) / 0.5, equal_nan=True)
    with pytest.raises(ValueError, match='rows'):
        load_fate(tmp_path / 'fate_train.npz', None, 4)
    save_fate(
        tmp_path / 'fate_train.npz',
        np.array([[0.3, 1.0]], np.float32),
        ch,
        'fp',
        {'summary': summarize(np.array([[0.3, 1.0], [0, 2]], np.float32), ch)},
    )
    with pytest.raises(ValueError, match='binary'):
        load_fate(tmp_path / 'fate_train.npz')
