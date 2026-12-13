import pytest
import numpy as np
import polars as pl
import torch

from avito_ranker.nn.encoding import QuantileEncoder
from avito_ranker.nn.feeds import FeedStore
from avito_ranker.nn.ranker import FeedBatcher, FeedRanker, listwise_loss, ndcg_of, score_store, train_ranker


def test_quantile_encoder_is_monotone_bounded_and_robust_to_outliers():
    rng = np.random.default_rng(0)
    frame = pl.DataFrame({'a': rng.exponential(size=5000), 'b': np.full(5000, 3.0), 'c': rng.normal(size=5000)})
    enc = QuantileEncoder(16).fit(frame, ['a', 'b', 'c'])
    x = np.array([-1.0, 0.0, 0.5, 2.0, 1e9])
    v = enc.transform_column(x, 'a')
    assert np.all(np.diff(v) >= 0) and v[0] == 0.0 and v[-1] == 1.0 and 0 < v[2] < 1
    assert np.allclose(enc.transform_column(frame['a'].to_numpy(), 'a').mean(), 0.5, atol=0.02)
    assert np.all(enc.transform_column(np.array([3.0, 4.0]), 'b') == np.array([1.0, 1.0]))
    t = enc.transform(frame, ['a', 'c'])
    assert t.dtype == np.float16 and t.shape == (5000, 2)


def _toy_store(n_feeds=120, dim=128, seed=0):
    """Candidate is positive with probability driven by feature 0 and by item·user agreement."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(3, 9, n_feeds)
    offsets = np.r_[0, np.cumsum(lengths)]
    n = offsets[-1]
    user = rng.normal(size=(n_feeds, dim))
    emb = rng.normal(size=(300, dim))
    tok = rng.integers(0, 300, n).astype(np.int32)
    feed_of_row = np.repeat(np.arange(n_feeds), lengths)
    agree = np.einsum('nd,nd->n', emb[tok], user[feed_of_row]) / dim
    x0 = rng.random(n)
    logit = 3 * (x0 - 0.5) + 8 * agree
    target = (rng.random(n) < 1 / (1 + np.exp(-logit + 3.0))).astype(np.int8)
    for g in range(n_feeds):
        if target[offsets[g] : offsets[g + 1]].sum() == 0:
            target[offsets[g] + int(np.argmax(logit[offsets[g] : offsets[g + 1]]))] = 1
    x = np.stack([x0, rng.random(n)], 1).astype(np.float16)
    return FeedStore(
        feed_id=np.arange(n_feeds, dtype=np.int64) * 10,
        offsets=offsets.astype(np.int64),
        day=np.where(np.arange(n_feeds) % 2 == 0, 20718, 20720).astype(np.int16),
        m=lengths.astype(np.int16),
        user_emb=(user * 30).clip(-127, 127).astype(np.int8),
        x=x,
        pos_rel=rng.random(n).astype(np.float16),
        cat=rng.integers(0, 10, n).astype(np.int16),
        target=target,
        item_id=rng.integers(0, 10**6, n),
        item_tok=tok,
        emb=(emb * 30).clip(-127, 127).astype(np.int8),
        columns=['x0', 'x1'],
    )


def test_listwise_loss_matches_manual_and_batcher_pads():
    store = _toy_store(10)
    b = FeedBatcher(store, torch.device('cpu')).batch(np.array([0, 3]), pos_fill=0.25)
    assert b['valid'].shape[0] == 2 and int(b['valid'].sum()) == (store.offsets[1] - store.offsets[0]) + (
        store.offsets[4] - store.offsets[3]
    )
    assert torch.all(b['pos_rel'][b['valid']] == 0.25)
    scores = torch.randn(*b['valid'].shape)
    loss = listwise_loss(scores, b['target'], b['valid'])
    manual = []
    for i in range(2):
        s, t = scores[i][b['valid'][i]], b['target'][i][b['valid'][i]]
        lp = torch.log_softmax(s, 0)
        manual.append(-(lp[t > 0]).mean())
    assert torch.allclose(loss, torch.stack(manual).mean(), atol=1e-6)


def test_training_beats_random_on_toy_feeds():
    train, val = _toy_store(400, seed=1), _toy_store(200, seed=2)
    es = np.arange(0, 60)
    rep = {'rest': np.arange(60, 200)}
    model, res = train_ranker(
        train,
        val,
        es,
        rep,
        fills=[0.0, 0.5],
        d=32,
        hidden=(64,),
        dropout=0.0,
        epochs=8,
        batch_feeds=32,
        lr=3e-3,
        eval_every=50,
        device='cpu',
        seed=0,
    )
    rand, _ = ndcg_of(val, rep['rest'], np.random.default_rng(0).random(len(val.target)))
    assert res['rest'] > rand + 0.05, (res['rest'], rand)
    s = score_store(model, FeedBatcher(val, torch.device('cpu')), None, [0.0, 0.5])
    assert np.isfinite(s).all() and len(s) == len(val.target)


def test_quantile_encoder_fit_lazy_matches_systematic_sample_and_full_quantiles(tmp_path):
    rng = np.random.default_rng(1)
    n = 50_000
    frame = pl.DataFrame({'a': rng.exponential(size=n), 'b': rng.normal(size=n)})
    path = tmp_path / 't.parquet'
    frame.write_parquet(path, row_group_size=4096)
    lazy = QuantileEncoder(32).fit_lazy(pl.scan_parquet(path), ['a', 'b'], n_rows=n, sample_rows=5_000)
    manual = QuantileEncoder(32).fit(frame.gather_every(10), ['a', 'b'], sample_rows=5_000)
    full = QuantileEncoder(32).fit(frame, ['a', 'b'], sample_rows=n)
    for c in ('a', 'b'):
        np.testing.assert_array_equal(lazy.edges[c], manual.edges[c])
        inner = slice(1, -1)
        assert np.max(np.abs(lazy.edges[c][inner] - full.edges[c][inner])) < 0.1
    small = QuantileEncoder(32).fit_lazy(pl.scan_parquet(path), ['a'], n_rows=n, sample_rows=n)
    np.testing.assert_array_equal(small.edges['a'], full.edges['a'])


def test_release_host_frees_store_tables_and_training_still_works():
    store = _toy_store(10)
    b = FeedBatcher(store, torch.device('cpu'), release_host=True)
    assert store.emb is None
    out = b.batch(np.array([0, 1]), pos_fill=0.0)
    assert out['item_e'].shape[-1] == 128 and bool(out['valid'].any())
    with pytest.raises(ValueError, match='released'):
        FeedBatcher(store, torch.device('cpu'))
    train, val = _toy_store(80, seed=3), _toy_store(40, seed=4)
    es = np.arange(0, 20)
    model, res = train_ranker(
        train,
        val,
        es,
        {'rest': np.arange(20, 40)},
        fills=[0.0],
        d=16,
        hidden=(32,),
        dropout=0.0,
        epochs=1,
        batch_feeds=16,
        lr=3e-3,
        eval_every=3,
        device='cpu',
        seed=0,
        release_host=True,
    )
    assert train.emb is None and val.emb is None
    assert np.isfinite(res['val_scores']).all() and 0.0 < res['rest'] <= 1.0
    kept = _toy_store(10)
    FeedBatcher(kept, torch.device('cpu'))
    assert kept.emb is not None


def test_train_ranker_survives_very_short_runs():

    train, val = _toy_store(40, seed=7), _toy_store(20, seed=8)
    for steps in (1, 3, 20):
        _, res = train_ranker(
            train,
            val,
            np.arange(10),
            {'x': np.arange(10, 20)},
            fills=[0.0],
            d=8,
            hidden=(16,),
            dropout=0.0,
            epochs=1,
            batch_feeds=8,
            lr=1e-3,
            eval_every=100,
            device='cpu',
            seed=0,
            max_steps=steps,
        )
        assert np.isfinite(res['val_scores']).all()


def test_paired_denominator_changes_only_click_support(monkeypatch):
    import avito_ranker.nn.ranker as ranker

    train, val = _toy_store(20), _toy_store(12, seed=1)
    support = (train.target > 0) | (np.arange(len(train.target)) % 2 == 0)
    masks = {}
    for name in ('listwise_loss', 'kd_term', 'production_order_loss'):
        original = getattr(ranker, name)

        def record(*args, original=original, name=name):
            valid = args[3 if name == 'production_order_loss' else 2]
            masks.setdefault(name, []).append(valid.cpu().numpy().copy())
            return original(*args)

        monkeypatch.setattr(ranker, name, record)
    for seed in (0, 1):
        masks.clear()
        outputs = []
        for full in (False, True):
            _, result = train_ranker(
                train,
                val,
                np.arange(3),
                {},
                [0.0],
                epochs=1,
                batch_feeds=10,
                max_steps=2,
                device='cpu',
                seed=seed,
                sampled_support=support,
                full_click_denominator=full,
                distill={'teacher': 'synthetic', 'kd_target': 'relevance', 'kd_weight': 0.5},
                teacher_logp=np.zeros(len(train.target), np.float32),
                position={'pos_mode': 'tower', 'aux_weight': 0.5},
                averaging={'final': 'last'},
            )
            outputs.append(result['val_scores'])
        for name in ('kd_term', 'production_order_loss'):
            assert all(np.array_equal(a, b) for a, b in zip(masks[name][:2], masks[name][2:], strict=True))
        for a, b in zip(masks['listwise_loss'][:2], masks['listwise_loss'][2:], strict=True):
            assert np.all(~a | b) and np.any(b & ~a)
        assert all(np.isfinite(x).all() for x in outputs)
        assert not np.array_equal(*outputs)
