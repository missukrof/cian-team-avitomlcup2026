import json

import numpy as np
import pytest
import torch

from avito_ranker.extras import semantic_id as sid
from avito_ranker.nn.ranker import (
    FeedBatcher,
    FeedRanker,
    HistoryFeedRanker,
    listwise_loss,
    ranker_from_hparams,
    save_ranker,
    load_ranker_checkpoint,
    score_store,
    train_ranker,
)
from avito_ranker.nn.semantic_id import SemanticIdInput, sid_hparams
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _toy_hist


def test_residual_kmeans_equals_brute_force_and_is_deterministic():
    rng = np.random.default_rng(0)
    x = sid.unit_rows(rng.normal(size=(600, 8)).astype(np.float32))
    books, energy = sid.fit_codebooks(x, levels=3, k=5, iters=12, seed=3)
    assert books.shape == (3, 5, 8) and len(energy) == 3 and all(0 <= e <= 1.0001 for e in energy)
    assert energy[0] > energy[1] > energy[2]
    codes = sid.encode(x, books, chunk=97)
    assert codes.dtype == np.uint8 and codes.shape == (600, 3)
    want = np.empty_like(codes)
    for i in range(600):
        r = x[i].clone()
        for l in range(3):
            d = ((books[l] - r) ** 2).sum(1)
            want[i, l] = int(d.argmin())
            r = r - books[l][want[i, l]]
    assert np.array_equal(codes, want)
    books2, _ = sid.fit_codebooks(x, levels=3, k=5, iters=12, seed=3)
    assert torch.equal(books, books2)
    books3, _ = sid.fit_codebooks(x, levels=3, k=5, iters=12, seed=4)
    assert not torch.equal(books, books3)
    assert sid.code_usage(codes, 5) == [1.0, 1.0, 1.0]
    wide, _ = sid.fit_codebooks(x, levels=1, k=300, iters=2, seed=0)
    wide_codes = sid.encode(x, wide)
    assert wide_codes.dtype == np.uint16 and int(wide_codes.max()) < 300
    with pytest.raises(ValueError):
        sid.fit_codebooks(x, levels=1, k=65537, iters=1, seed=0)


def test_kmeans_reseeds_empty_clusters():
    x = torch.tensor([[0.0, 0.0], [0.0, 0.1], [10.0, 10.0], [10.0, 10.1], [20.0, 20.0]])
    c = sid.kmeans(x, 3, iters=5, gen=torch.Generator().manual_seed(0))
    a = sid.assign(x, c)
    assert len(torch.unique(a)) == 3 and torch.isfinite(c).all()


def test_item_vocab_and_index_brute_force():
    ids = np.array([5, 5, 5, 9, 9, 1, 7, 7, 7, 7, 3])
    vocab = sid.item_vocab(ids, min_count=2)
    assert vocab.tolist() == [5, 7, 9]
    idx = sid.item_index(np.array([9, 1, 7, 5, 42, 3]), vocab)
    assert idx.tolist() == [3, 0, 2, 1, 0, 0] and idx.dtype == np.int32
    assert sid.item_index(np.array([1, 2]), sid.item_vocab(ids, min_count=99)).tolist() == [0, 0]


def _stores(tmp_path):
    train = _toy_store(60, seed=1)
    val = _toy_store(30, seed=2)
    val.emb = train.emb.copy()
    train.save(tmp_path / 'feeds_train.npz')
    val.save(tmp_path / 'feeds_val.npz')
    return train, val


def test_build_attach_and_batcher_codes(tmp_path):
    train, val = _stores(tmp_path)
    info = sid.build_store_sid(
        tmp_path, ('train', 'val'), levels=2, k=8, min_count=2, sample=250, iters=6, seed=0, log=lambda *a: None
    )
    assert (
        (tmp_path / 'sid_codebooks.npz').exists()
        and (tmp_path / 'sid_train.npz').exists()
        and (tmp_path / 'sid_val.npz').exists()
    )
    assert json.loads((tmp_path / 'sid.json').read_text())['levels'] == 2 and info['splits']['val'][
        'store_rows'
    ] == len(val.target)
    sid.attach_sid(train, tmp_path, 'train')
    sid.attach_sid(val, tmp_path, 'val')
    assert train.sid.codes.shape == (train.emb.shape[0], 2) and val.sid.codes.shape == (val.emb.shape[0], 2)
    assert np.array_equal(train.sid.codes, val.sid.codes)
    assert train.sid.levels == 2 and train.sid.k == 8 and train.sid.vocab == val.sid.vocab == info['vocab']

    vocab = sid.item_vocab(train.item_id, 2)
    assert np.array_equal(train.sid.items, sid.item_index(train.item_id, vocab))
    assert np.array_equal(val.sid.items, sid.item_index(val.item_id, vocab)) and (train.sid.items > 0).any()

    train.item_tok[3] = -1
    b = FeedBatcher(train, torch.device('cpu'), sid=True).batch(np.array([0, 1]), pos_fill=0.0)
    rows = np.arange(train.offsets[0], train.offsets[2])
    want_codes = train.sid.codes[np.maximum(train.item_tok[rows], 0)].astype(np.int64) + 1
    want_codes[train.item_tok[rows] < 0] = 0
    got = b['sid']['codes'][b['valid']].numpy()
    assert np.array_equal(got, want_codes) and (got[3 - train.offsets[0]] == 0).all()
    assert np.array_equal(b['sid']['items'][b['valid']].numpy(), train.sid.items[rows])
    assert b['sid']['codes'].shape == (2, b['valid'].shape[1], 2)

    sub = train.subset(train.feed_id[[1, 2]])
    assert (
        np.array_equal(sub.sid.items, train.sid.items[train.offsets[1] : train.offsets[3]])
        and sub.sid.codes is train.sid.codes
    )

    other = _toy_store(60, seed=1)
    other.item_id = other.item_id + 1
    with pytest.raises(ValueError, match='another feeds_train'):
        sid.attach_sid(other, tmp_path, 'train')
    released = _toy_store(60, seed=1)
    released.emb = None
    with pytest.raises(ValueError, match='released'):
        sid.attach_sid(released, tmp_path, 'train')
    with pytest.raises(FileNotFoundError):
        sid.attach_sid(_toy_store(60, seed=1), tmp_path, 'test')
    with pytest.raises(ValueError, match='no attached'):
        FeedBatcher(_toy_store(10), torch.device('cpu'), sid=True)
    with pytest.raises(ValueError, match='not saved'):
        train.save(tmp_path / 'again.npz')


def test_table_indices_prefix_hash_and_missing():
    blk = SemanticIdInput(d=8, levels=3, k=4, dim=2, vocab=0, prefix_bits=8)
    codes = torch.tensor([[[2, 3, 1], [2, 0, 1], [0, 3, 1], [4, 4, 4]]])
    i1, i2, i3 = blk.table_indices(codes)
    assert i1.tolist() == [[2, 2, 0, 4]]
    assert i2.tolist() == [[(2 - 1) * 4 + (3 - 1) + 1, 0, 0, 3 * 4 + 3 + 1]]
    assert i3[0, 1] == 0 and i3[0, 2] == 0 and 1 <= i3[0, 0] <= 256 and 1 <= i3[0, 3] <= 256
    p0, p3 = (2 - 1) * 16 + (3 - 1) * 4 + 0, 3 * 16 + 3 * 4 + 3
    assert i3[0, 0] == (p0 * 1_000_003 + 12_345) % 256 + 1 and i3[0, 3] == (p3 * 1_000_003 + 12_345) % 256 + 1
    assert blk(codes, None).shape == (1, 4, 8) and torch.all(blk(codes, None) == 0)
    with pytest.raises(ValueError):
        SemanticIdInput(d=8, levels=0, k=4, dim=2, vocab=0)
    with pytest.raises(ValueError):
        blk(codes[..., :2], None)
    assert sid_hparams(None)['levels'] == 0
    with pytest.raises(ValueError):
        sid_hparams({'levels': 1, 'bogus': 2})


def _batch_with_sid(store, hist=None):
    return FeedBatcher(store, torch.device('cpu'), hist, sid=True).batch(np.array([0, 1, 2]), pos_fill=0.0)


def test_model_with_block_starts_as_without_and_then_learns(tmp_path):
    train, _ = _stores(tmp_path)
    sid.build_store_sid(
        tmp_path, ('train',), levels=2, k=8, min_count=2, sample=250, iters=4, seed=0, log=lambda *a: None
    )
    sid.attach_sid(train, tmp_path, 'train')
    spec = {'levels': 2, 'k': 8, 'dim': 4, 'vocab': train.sid.vocab, 'prefix_bits': 8}
    hist = _toy_hist(train)
    for cls, kw in ((FeedRanker, {}), (HistoryFeedRanker, {'n_layers': 1, 'n_heads': 2, 'max_hist': hist.max_len})):
        torch.manual_seed(0)
        plain = cls(train.x.shape[1], d=32, hidden=(64,), dropout=0.0, **kw)
        torch.manual_seed(0)
        with_sid = cls(train.x.shape[1], d=32, hidden=(64,), dropout=0.0, sid=spec, **kw)
        ps, pw = dict(plain.named_parameters()), dict(with_sid.named_parameters())
        assert set(pw) - set(ps) == {n for n in pw if n.startswith('sid_in.')} and set(ps) <= set(pw)
        for n, p in ps.items():
            assert torch.equal(p, pw[n]), n
        b = _batch_with_sid(train, hist if cls is HistoryFeedRanker else None)
        plain.eval()
        with_sid.eval()
        assert torch.allclose(plain.score(b), with_sid.score(b), atol=1e-6)
        with pytest.raises(ValueError, match="no 'sid'"):
            with_sid.score({k: v for k, v in b.items() if k != 'sid'})

        with_sid.train()
        opt = torch.optim.SGD(with_sid.parameters(), lr=0.1)
        for _ in range(5):
            loss = listwise_loss(with_sid.score(b), b['target'], b['valid'])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with_sid.eval()
        assert with_sid.sid_in.proj.weight.abs().sum() > 0 and not torch.allclose(
            plain.score(b), with_sid.score(b), atol=1e-6
        )
        assert torch.all(with_sid.sid_in.tables[0].weight[0] == 0)


def test_train_ranker_checkpoint_roundtrip_and_old_hparams(tmp_path):
    train, val = _stores(tmp_path)
    sid.build_store_sid(
        tmp_path, ('train', 'val'), levels=2, k=8, min_count=2, sample=250, iters=4, seed=0, log=lambda *a: None
    )
    es, rep = np.arange(0, 10), {'rest': np.arange(10, 30)}
    with pytest.raises(ValueError, match='no attached'):
        train_ranker(
            train,
            val,
            es,
            rep,
            fills=[0.0],
            d=16,
            hidden=(32,),
            epochs=1,
            batch_feeds=16,
            eval_every=10,
            device='cpu',
            sid={'levels': 2, 'k': 8, 'dim': 4, 'items': True},
        )
    sid.attach_sid(train, tmp_path, 'train')
    sid.attach_sid(val, tmp_path, 'val')
    with pytest.raises(ValueError, match='do not fit'):
        train_ranker(
            train,
            val,
            es,
            rep,
            fills=[0.0],
            d=16,
            hidden=(32,),
            epochs=1,
            batch_feeds=16,
            eval_every=10,
            device='cpu',
            sid={'levels': 3, 'k': 8, 'dim': 4, 'items': True},
        )
    model, res = train_ranker(
        train,
        val,
        es,
        rep,
        fills=[0.0],
        d=16,
        hidden=(32,),
        dropout=0.0,
        epochs=2,
        batch_feeds=16,
        lr=3e-3,
        eval_every=10,
        device='cpu',
        seed=0,
        sid={'levels': 2, 'k': 8, 'dim': 4, 'items': True},
    )
    assert model.sid_in is not None and model.sid_in.vocab == train.sid.vocab and np.isfinite(res['val_scores']).all()
    hp = {
        'n_num': train.n_num,
        'd': 16,
        'dropout': 0.0,
        'layers': 2,
        'heads': 4,
        'columns': train.columns,
        'sid': model.sid_in.spec(),
    }
    save_ranker(model, tmp_path / 'm.pt', hp)
    hp2, state = load_ranker_checkpoint(tmp_path / 'm.pt')
    rebuilt = (
        ranker_from_hparams(hp2, state, hidden=(32,)) if 'hidden' in ranker_from_hparams.__code__.co_varnames else None
    )
    if rebuilt is None:
        rebuilt = FeedRanker(train.n_num, d=16, hidden=(32,), dropout=0.0, sid=hp2['sid'])
        rebuilt.load_state_dict(state)
    rebuilt.eval()
    model.eval()
    vb = FeedBatcher(val, torch.device('cpu'), sid=True)
    assert np.allclose(score_store(model, vb, None, [0.0], 8), score_store(rebuilt, vb, None, [0.0], 8), atol=1e-6)
    old = ranker_from_hparams(
        {'n_num': train.n_num, 'd': 16, 'dropout': 0.0, 'layers': 2, 'heads': 4, 'columns': train.columns}
    )
    assert old.sid_in is None
