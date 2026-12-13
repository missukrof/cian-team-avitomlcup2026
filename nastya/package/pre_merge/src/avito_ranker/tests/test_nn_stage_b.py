import numpy as np
import torch

from avito_ranker.nn.feeds import FeedStore
from avito_ranker.nn.histories import HistoryStore
from avito_ranker.nn.ranker import FeedBatcher, HistoryFeedRanker, ndcg_of, train_ranker
from tests.test_nn_ranker import _toy_store


def _toy_hist(store, L=8, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    n = store.n_feeds
    tok = rng.integers(0, store.emb.shape[0], (n, L)).astype(np.int32)
    length = rng.integers(1, L + 1, n)
    for i in range(n):
        tok[i, : L - length[i]] = -1
        if signal:
            rows = np.arange(store.offsets[i], store.offsets[i + 1])
            pos = rows[store.target[rows] > 0]
            tok[i, -1] = store.item_tok[pos[0]]
    valid = tok >= 0
    return HistoryStore(
        feed_id=store.feed_id.copy(),
        tok=tok,
        etype=(rng.integers(0, 11, (n, L)) * valid).astype(np.int8),
        source=(rng.integers(0, 32, (n, L)) * valid).astype(np.int8),
        cat=(rng.integers(0, 128, (n, L)) * valid).astype(np.int8),
        length=length.astype(np.int16),
        emb=store.emb,
    )


def test_history_ranker_masks_and_shapes():
    torch.manual_seed(0)
    store = _toy_store(12)
    hist = _toy_hist(store)
    model = HistoryFeedRanker(
        store.x.shape[1], d=32, hidden=(64,), dropout=0.0, n_layers=1, n_heads=2, max_hist=hist.max_len
    ).eval()
    b = FeedBatcher(store, torch.device('cpu'), hist).batch(np.array([0, 1, 2]), pos_fill=0.0)
    s1 = model.score(b)
    assert s1.shape == b['valid'].shape and torch.isfinite(s1).all()

    b2 = dict(b)
    b2['h_e'] = b['h_e'].clone()
    b2['h_e'][1] = torch.roll(b2['h_e'][1], 1, dims=0)
    s2 = model.score(b2)
    assert torch.allclose(s1[0], s2[0], atol=1e-5) and not torch.allclose(s1[1][b['valid'][1]], s2[1][b['valid'][1]])

    b3 = dict(b)
    b3['h_valid'] = torch.zeros_like(b['h_valid'])
    b3['h_e'] = torch.zeros_like(b['h_e'])
    assert torch.isfinite(model.score(b3)).all()


def _pure_history_toy(n_feeds, seed, L=8, n_items=300, dim=128):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(4, 9, n_feeds)
    offsets = np.r_[0, np.cumsum(lengths)]
    n = offsets[-1]
    emb = (rng.normal(size=(n_items, dim)) * 30).clip(-127, 127).astype(np.int8)
    tok, target, hist = np.empty(n, np.int32), np.zeros(n, np.int8), np.full((n_feeds, L), -1, np.int32)
    for g in range(n_feeds):
        items = rng.choice(n_items, lengths[g], replace=False)
        tok[offsets[g] : offsets[g + 1]] = items
        p = rng.integers(0, lengths[g])
        target[offsets[g] + p] = 1
        hl = rng.integers(1, L + 1)
        hist[g, L - hl :] = rng.choice(n_items, hl)
        hist[g, -1] = items[p]
    fs = FeedStore(
        feed_id=np.arange(n_feeds, dtype=np.int64),
        offsets=offsets.astype(np.int64),
        day=np.full(n_feeds, 20718, np.int16),
        m=lengths.astype(np.int16),
        user_emb=rng.integers(-30, 30, (n_feeds, dim)).astype(np.int8),
        x=np.zeros((n, 2), np.float16),
        pos_rel=np.zeros(n, np.float16),
        cat=np.zeros(n, np.int16),
        target=target,
        item_id=np.arange(n),
        item_tok=tok,
        emb=emb,
        columns=['a', 'b'],
    )
    hs = HistoryStore(
        feed_id=fs.feed_id.copy(),
        tok=hist,
        etype=np.zeros((n_feeds, L), np.int8),
        source=np.zeros((n_feeds, L), np.int8),
        cat=np.zeros((n_feeds, L), np.int8),
        length=(hist >= 0).sum(1).astype(np.int16),
        emb=emb,
    )
    return fs, hs


def test_history_signal_is_learned_through_attention():
    train, ht = _pure_history_toy(1500, 1)
    val, hv = _pure_history_toy(300, 2)
    es, rest = np.arange(0, 60), np.arange(60, 300)
    _, res = train_ranker(
        train,
        val,
        es,
        {'rest': rest},
        [0.0],
        d=32,
        hidden=(64,),
        dropout=0.0,
        epochs=8,
        batch_feeds=32,
        lr=3e-3,
        eval_every=100,
        device='cpu',
        seed=0,
        hist_train=ht,
        hist_val=hv,
        n_layers=1,
        n_heads=2,
    )
    assert res['rest'] > 0.85, res['rest']


def test_aligned_to_reorders_and_checks():
    store = _toy_store(6)
    hist = _toy_hist(store)
    sub = hist.aligned_to(store.feed_id[[4, 1]])
    assert np.array_equal(sub.feed_id, store.feed_id[[4, 1]]) and np.array_equal(sub.tok[0], hist.tok[4])
    try:
        hist.aligned_to(np.array([999999]))
        assert False
    except ValueError:
        pass


def test_select_events_strict_keeps_last_targets_and_priority_tops_up():
    from avito_ranker.nn.histories import compact_right, select_events

    valid = np.array([[False, True, True, True, True, True, True, True]])
    target = np.array([[False, True, False, True, True, False, False, True]])
    strict = select_events(target, valid, 3, 'strict')
    np.testing.assert_array_equal(strict, [[False, False, False, True, True, False, False, True]])
    prio = select_events(target, valid, 6, 'priority')

    np.testing.assert_array_equal(prio, [[False, True, False, True, True, True, True, True]])
    few = select_events(target, valid, 7, 'strict')
    assert few.sum() == 4
    values = np.arange(8)[None] * 10
    np.testing.assert_array_equal(compact_right(values, strict, 3, -1), [[30, 40, 70]])
    np.testing.assert_array_equal(compact_right(values, few, 6, -1), [[-1, -1, 10, 30, 40, 70]])

    np.testing.assert_array_equal(compact_right(values, np.zeros((1, 8), bool), 4, -1), [[-1] * 4])


def test_filtered_arrays_equal_plain_path_without_a_real_filter_and_apply_types_sources():
    import polars as pl
    from avito_ranker.nn.histories import HIST, HistoryFilter, _filtered_arrays, _right_align

    rng = np.random.default_rng(3)
    rows = [rng.integers(0, 40, rng.integers(0, 12)) for _ in range(50)] + [np.zeros(0, np.int64)]
    frame = pl.DataFrame(
        {
            'feed_id': np.arange(len(rows)),
            HIST[0]: [r.tolist() for r in rows],
            HIST[1]: [rng.integers(1, 5, len(r)).tolist() for r in rows],
            HIST[2]: [rng.integers(0, 3, len(r)).tolist() for r in rows],
            HIST[3]: [rng.integers(0, 9, len(r)).tolist() for r in rows],
        }
    )
    everything = HistoryFilter(types=(1, 2, 3, 4))
    tok, etype, source, cat, length = _filtered_arrays(frame, everything, 6, chunk_rows=7)
    np.testing.assert_array_equal(tok, _right_align(frame[HIST[0]], 6, np.int64, -1))
    np.testing.assert_array_equal(etype, _right_align(frame[HIST[1]], 6, np.int16, 0))
    np.testing.assert_array_equal(cat, _right_align(frame[HIST[3]], 6, np.int16, 0))
    np.testing.assert_array_equal(length, np.minimum(frame[HIST[0]].list.len().to_numpy(), 6))
    keep = HistoryFilter(types=(1, 3), sources=(1,))
    tok, etype, source, cat, length = _filtered_arrays(frame, keep, 6)
    for i, r in enumerate(rows):
        t, s = np.asarray(frame[HIST[1]][i].to_list()), np.asarray(frame[HIST[2]][i].to_list())
        want = r[np.isin(t, (1, 3)) & (s == 1)][:6][::-1]
        assert length[i] == len(want)
        np.testing.assert_array_equal(tok[i, 6 - len(want) :], want)
        assert np.all(tok[i, : 6 - len(want)] == -1) and np.all(etype[i, : 6 - len(want)] == 0)
        assert np.all(np.isin(etype[i, 6 - len(want) :], (1, 3))) and np.all(source[i, 6 - len(want) :] == 1)
    prio = HistoryFilter(types=(1, 3), sources=(1,), fill='priority')
    ptok, _, _, _, plength = _filtered_arrays(frame, prio, 6)
    for i, r in enumerate(rows):
        assert plength[i] == min(len(r), 6)
        assert set(ptok[i][ptok[i] >= 0]) >= set(tok[i][tok[i] >= 0])
        kept = ptok[i][ptok[i] >= 0]
        order = {v: k for k, v in enumerate(r[::-1].tolist())}
        assert all(order[a] < order[b] for a, b in zip(kept[:-1], kept[1:])) or len(set(r.tolist())) < len(r)


def test_history_filter_tag_validation_and_roundtrip():
    import pytest
    from avito_ranker.nn.histories import HistoryFilter

    f = HistoryFilter(types=(3, 1), sources=(1,), fill='priority')
    assert f.tag == 't1-3_s1_p' and f.types == (1, 3)
    assert HistoryFilter.from_dict(f.describe()) == f and HistoryFilter.from_dict(None) is None
    assert HistoryFilter(types=(1,)).tag == 't1' and HistoryFilter(sources=(0, 1)).tag == 's0-1'
    for bad in (dict(), dict(types=()), dict(types=(11,)), dict(sources=(-1,)), dict(types=(1,), fill='all')):
        with pytest.raises(ValueError):
            HistoryFilter(**bad)


def test_masked_features_are_zeroed_in_batches():
    store = _toy_store(5)
    b = FeedBatcher(store, torch.device('cpu'), None, masked_columns=['x0']).batch(np.array([0, 1]))
    assert torch.all(b['x'][..., 0] == 0) and torch.any(b['x'][..., 1] != 0)


def test_history_store_suffix_names_the_filter_and_a_non_default_window():
    from avito_ranker.cli import _hist_suffix
    from avito_ranker.nn.histories import HistoryFilter

    assert _hist_suffix(None, 64, 64) == ''
    assert _hist_suffix(None, 128, 64) == '_l128'
    keep = HistoryFilter((1, 3), None, 'priority')
    assert _hist_suffix(keep, 64, 64) == '_t1-3_p' and _hist_suffix(keep, 256, 64) == '_t1-3_p_l256'
