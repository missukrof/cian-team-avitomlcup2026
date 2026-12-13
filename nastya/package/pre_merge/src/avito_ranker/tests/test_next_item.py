import json

import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker.extras import next_item as nx
from avito_ranker.nn.next_item import next_item_loss, pooled_history
from avito_ranker.nn.ranker import FeedBatcher, HistoryFeedRanker, ranker_from_hparams, train_ranker
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _toy_hist


def test_next_feed_pairs_equal_brute_force():
    rng = np.random.default_rng(0)
    n = 300
    meta = pl.DataFrame(
        {'feed_id': np.arange(1, n + 1), 'user_id': rng.integers(0, 40, n), 'timestamp': rng.integers(0, 12, n) * 128}
    )
    got = dict(nx.next_feed_pairs(meta).iter_rows())
    want = {}
    rows = meta.to_dicts()
    for r in rows:
        if r['user_id'] == 0:
            continue
        later = [q for q in rows if q['user_id'] == r['user_id'] and q['timestamp'] > r['timestamp']]
        if later:
            t = min(q['timestamp'] for q in later)
            want[r['feed_id']] = min(q['feed_id'] for q in later if q['timestamp'] == t)
    assert got == want


def test_align_and_novel_events_by_hand():
    a = [5, 6, 7, 8]
    b = [1, 2, 9, 5, 6, 7, 8, 3]
    assert nx.align(a, b) == 3
    assert nx.align([], b) == -1 and nx.align([4, 5], b) == -1
    assert nx.align([6, 7], b) == 4
    emb = [10, 20, 30, 40, 50, 60, 70, 80]
    assert nx.novel_new_events(a, {9}, b, emb) == [20, 10]
    assert nx.novel_new_events(a, set(), b, emb, k=1) == [30]
    b2 = [6, 1, 5, 6, 7, 8]
    assert nx.novel_new_events(a, set(), b2, [1, 2, 3, 4, 5, 6]) == [2]
    assert nx.novel_new_events(a, set(), [1, 2], [1, 2]) == []
    assert nx.novel_new_events(a, set(), [1, -1, 5, 6, 7, 8], [-1, 4, 0, 0, 0, 0]) == []


def _split(tmp_path, n_users=25, n_items=400, seed=0):
    rng = np.random.default_rng(seed)
    table = rng.integers(-120, 120, (n_items + 50, 128)).astype(np.int8)
    emb_of = {i: int(rng.integers(0, len(table))) if rng.random() > 0.05 else -1 for i in range(1, n_items + 1)}
    rows, fid = [], 1
    for u in range(n_users):
        uid = 0 if u == 0 else u
        hist = [int(v) for v in rng.integers(1, n_items + 1, int(rng.integers(0, 12)))]
        t = int(rng.integers(0, 50)) * 128
        for _ in range(int(rng.integers(1, 5))):
            cand = [int(v) for v in rng.choice(np.arange(1, n_items + 1), int(rng.integers(2, 6)), replace=False)]
            rows.append(
                {
                    'feed_id': fid,
                    'user_id': uid,
                    'timestamp': t,
                    'item_id': cand,
                    'history__item_id': hist[:256],
                    'history__item_id__embedding_idx': [emb_of[i] for i in hist[:256]],
                }
            )
            fid += 1
            new = [int(v) for v in rng.integers(1, n_items + 1, int(rng.integers(0, 6)))]
            if rng.random() < 0.5 and cand:
                new = [cand[0]] + new
            hist = new[::-1] + hist
            t += int(rng.integers(0, 3)) * 128
    d = tmp_path / 'train'
    (d / 'impressions').mkdir(parents=True)
    fr = pl.DataFrame(rows, schema_overrides={'history__item_id__embedding_idx': pl.List(pl.Int32)})
    for k, part in enumerate(np.array_split(np.arange(fr.height), 3)):
        fr[part.tolist()].write_parquet(d / 'impressions' / f'part-{k:05d}.parquet')
    (d / 'item_embeddings').mkdir()
    table.tofile(d / 'item_embeddings' / 'data.memmap')
    (d / 'item_embeddings' / 'data.meta').write_text(
        json.dumps({'dtype': 'int8', 'shape': list(table.shape), 'order': 'C'})
    )
    return d, fr, table


def test_build_targets_equal_brute_force(tmp_path):
    d, fr, table = _split(tmp_path)
    files = sorted((d / 'impressions').glob('*.parquet'))
    fids = fr['feed_id'].to_numpy()[::-1].copy()
    vals, info = nx.build_targets(files, d, fids, log=lambda *_: None)
    recs = {r['feed_id']: r for r in fr.to_dicts()}
    tn = table.astype(np.float64)
    tn /= np.linalg.norm(tn, axis=1, keepdims=True)
    n_have = 0
    for i, f in enumerate(fids):
        a = recs[int(f)]
        later = [
            r
            for r in recs.values()
            if a['user_id'] != 0 and r['user_id'] == a['user_id'] and r['timestamp'] > a['timestamp']
        ]
        want = None
        if later:
            t = min(r['timestamp'] for r in later)
            b = recs[min(r['feed_id'] for r in later if r['timestamp'] == t)]
            ah, bh = a['history__item_id'], b['history__item_id']
            s = min(nx.SIG, len(ah))
            pos = next((p for p in range(len(bh) - s + 1) if s and bh[p : p + s] == ah[:s]), -1)
            if pos > 0:
                seen = set(ah) | set(a['item_id'])
                picked, used = [], set()
                for j in range(pos - 1, -1, -1):
                    it, e = bh[j], b['history__item_id__embedding_idx'][j]
                    if it > 0 and e >= 0 and it not in seen and it not in used:
                        picked.append(e)
                        used.add(it)
                    if len(picked) == nx.K_NEW:
                        break
                if picked:
                    m = tn[picked].mean(0)
                    want = m / np.linalg.norm(m)
        if want is None:
            assert np.isnan(vals[i]).all(), f
        else:
            n_have += 1
            np.testing.assert_allclose(vals[i], want, atol=1e-5)
    assert info['with_target'] == n_have > 5


def test_build_store_next_and_attach_check_the_fingerprint(tmp_path):
    from avito_ranker.nn.distill import store_fingerprint

    d, fr, _ = _split(tmp_path, seed=1)
    store = _toy_store(fr.height, seed=3)
    store.feed_id = fr['feed_id'].to_numpy().astype(np.int64)
    out = tmp_path / 'nn'
    out.mkdir()
    np.savez(out / 'feeds_train.npz', feed_id=store.feed_id, offsets=store.offsets, item_id=store.item_id)
    info = nx.build_store_next(out, sorted((d / 'impressions').glob('*.parquet')), d, log=lambda *_: None)
    assert json.loads(nx.next_path(out).with_suffix('.json').read_text())['with_target'] == info['with_target']
    nx.attach_next(store, out)
    assert store.next.values.shape == (store.n_feeds, 128) and store.next.values.dtype == np.float16
    other = _toy_store(fr.height, seed=4)
    other.feed_id = store.feed_id
    with pytest.raises(ValueError, match='another store'):
        nx.attach_next(other, out)
    assert store_fingerprint(store.feed_id, store.offsets, store.item_id) == str(
        np.load(nx.next_path(out))['fingerprint']
    )


def test_loss_masks_feeds_without_target_and_prefers_the_own_target():
    torch.manual_seed(0)
    tgt = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
    tgt[2] = float('nan')
    good, n = next_item_loss(tgt.nan_to_num(0.0) * 5, tgt, tau=0.1)
    bad, _ = next_item_loss(torch.roll(tgt.nan_to_num(0.0), 1, 0), tgt, tau=0.1)
    assert int(n) == 5 and good < bad
    pred = torch.randn(3, 16, requires_grad=True)
    none, n0 = next_item_loss(pred, torch.full((3, 16), float('nan')))
    none.backward()
    assert float(none) == 0.0 and int(n0) == 0 and pred.grad is not None
    st = torch.randn(2, 4, 8)
    v = torch.tensor([[True, True, False, False], [False, False, False, False]])
    p = pooled_history(st, v)
    assert torch.allclose(p[0], st[0, :2].mean(0)) and torch.all(p[1] == 0)


def _attach_nxt(store, hist):
    v = np.full((store.n_feeds, 128), np.nan, np.float32)
    for i in range(store.n_feeds):
        t = hist.tok[i][hist.tok[i] >= 0]
        if len(t) and i % 3:
            e = hist.emb[t[-1]].astype(np.float32)
            v[i] = e / np.linalg.norm(e)
    store.next = nx.NextTargets(v.astype(np.float16))
    return store


def test_model_with_nxt_head_starts_as_without_and_the_score_ignores_it():
    kw = dict(d=16, hidden=(32,), dropout=0.0, pos_mode='tower', aux_head=True, n_layers=1, n_heads=2, max_hist=6)
    torch.manual_seed(0)
    plain = HistoryFeedRanker(2, **kw)
    torch.manual_seed(0)
    head = HistoryFeedRanker(2, **kw, nxt=True)
    sp, sh = plain.state_dict(), head.state_dict()
    assert set(sh) - set(sp) == {'nxt_out.weight', 'nxt_out.bias'}
    for k, v in sp.items():
        assert torch.equal(v, sh[k]), k
    store = _toy_store(6)
    hist = _toy_hist(store, L=6)
    b = FeedBatcher(_attach_nxt(store, hist), torch.device('cpu'), hist, nxt=True).batch(
        np.array([3, 0, 5]), pos_fill=0.0
    )
    np.testing.assert_allclose(b['nxt'].numpy(), store.next.values[[3, 0, 5]].astype(np.float32))
    plain.eval()
    head.eval()
    o = head.outputs(b)
    assert o['nxt'].shape == (3, 128)
    assert torch.equal(o['score'], plain.score(b)) and torch.equal(o['aux'], plain.outputs(b)['aux'])
    with pytest.raises(ValueError, match='no attached next-item'):
        FeedBatcher(_toy_store(5), torch.device('cpu'), nxt=True)


RECIPE = dict(
    d=8,
    hidden=(16,),
    dropout=0.0,
    batch_feeds=16,
    lr=3e-3,
    eval_every=5,
    device='cpu',
    seed=0,
    n_layers=1,
    n_heads=2,
    position={'pos_mode': 'tower', 'pos_dropout': 0.3, 'aux_weight': 0.5},
    averaging={'ema_decays': [0.99], 'final': 'last'},
)


def test_train_ranker_learns_the_nxt_head_and_weight_zero_is_the_default_run():
    train, val = _toy_store(96, seed=4), _toy_store(40, seed=5)
    ht, hv = _toy_hist(train, L=6), _toy_hist(val, L=6, seed=1)
    _attach_nxt(train, ht)
    feeds = np.arange(val.n_feeds)
    kw = dict(hist_train=ht, hist_val=hv, **RECIPE)
    _, base = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], epochs=2, **kw)
    _, zero = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], epochs=2, nxt={'nxt_weight': 0.0}, **kw)
    np.testing.assert_array_equal(base['val_scores'], zero['val_scores'])
    model, res = train_ranker(
        train, val, feeds[:10], {'all': feeds}, [0.0], epochs=20, nxt={'nxt_weight': 1.0}, **{**kw, 'lr': 1e-2}
    )
    nl = [r['nxt_loss'] for r in res['log'] if 'nxt_loss' in r]
    assert len(nl) >= 10 and nl[-1] < 0.8 * nl[0]
    assert all(np.isfinite(res['val_scores']))
    m2 = HistoryFeedRanker(
        train.n_num,
        d=8,
        hidden=(16,),
        dropout=0.0,
        n_layers=1,
        n_heads=2,
        max_hist=6,
        pos_mode='tower',
        aux_head=True,
        nxt=True,
    )
    m2.load_state_dict(model.state_dict())
    with pytest.raises(ValueError, match='attached'):
        train_ranker(
            _toy_store(20, seed=8),
            val,
            feeds[:4],
            {'all': feeds},
            [0.0],
            epochs=1,
            nxt={'nxt_weight': 0.5},
            hist_train=_toy_hist(_toy_store(20, seed=8), L=6),
            hist_val=hv,
            **RECIPE,
        )
    with pytest.raises(ValueError, match='history model'):
        train_ranker(train, val, feeds[:4], {'all': feeds}, [0.0], epochs=1, nxt={'nxt_weight': 0.5}, **RECIPE)


def test_checkpoint_hparams_rebuild_the_head():
    torch.manual_seed(0)
    m = HistoryFeedRanker(
        2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=6, pos_mode='tower', aux_head=True, nxt=True
    )
    hp = {
        'n_num': 2,
        'd': 16,
        'dropout': 0.0,
        'layers': 1,
        'heads': 2,
        'history': True,
        'pos_mode': 'tower',
        'aux_head': True,
        'nxt': True,
    }
    m2 = ranker_from_hparams(hp, m.state_dict(), max_hist=6)
    assert m2.nxt_out is not None and torch.equal(m2.nxt_out.weight, m.nxt_out.weight)
    with pytest.raises(RuntimeError):
        ranker_from_hparams({**hp, 'nxt': False}, m.state_dict(), max_hist=6)
