import numpy as np
import polars as pl
import torch

from avito_ranker.nn.encode import attach_nn, encode_candidates
from avito_ranker.nn.histories import HistoryStore, _right_align
from avito_ranker.nn.model import HistoryEncoder
from avito_ranker.nn.pretrain import pretrain


def _toy_store(n=300, L=16, n_items=200, dim=128, seed=0, with_candidates=False):
    """Items live in 4 clusters; a user's events stay in one cluster, so the next item is predictable."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(4, dim))
    emb = (centers[np.arange(n_items) % 4] * 40 + rng.normal(size=(n_items, dim)) * 10).clip(-127, 127).astype(np.int8)
    cluster = rng.integers(0, 4, n)
    length = rng.integers(2, L + 1, n).astype(np.int16)
    tok = np.full((n, L), -1, np.int32)
    for i in range(n):
        items = rng.choice(np.flatnonzero(np.arange(n_items) % 4 == cluster[i]), length[i])
        tok[i, L - length[i] :] = items
    valid = tok >= 0
    etype = (rng.integers(0, 11, (n, L)) * valid).astype(np.int8)
    store = HistoryStore(
        feed_id=np.arange(n, dtype=np.int64),
        tok=tok,
        etype=etype,
        source=(rng.integers(0, 32, (n, L)) * valid).astype(np.int8),
        cat=(rng.integers(0, 128, (n, L)) * valid).astype(np.int8),
        length=length,
        emb=emb,
    )
    if with_candidates:
        store.cand_feed = np.repeat(np.arange(n, dtype=np.int64), 5)
        store.cand_item = rng.integers(0, 10_000, n * 5).astype(np.int64)
        store.cand_tok = rng.integers(0, n_items, n * 5).astype(np.int32)
        store.cand_tok[::7] = -1
    return store, cluster


def test_right_align_reverses_and_pads():
    s = pl.Series([[5, 4, 3], [9], [], [2, 1]])
    out = _right_align(s, 4, np.int64, -1)
    np.testing.assert_array_equal(out, [[-1, 3, 4, 5], [-1, -1, -1, 9], [-1] * 4, [-1, -1, 1, 2]])
    out = _right_align(pl.Series([[7, 6, 5, 4, 3]]), 3, np.int64, -1)
    np.testing.assert_array_equal(out, [[5, 6, 7]])


def test_encoder_is_causal_and_handles_empty_rows():
    torch.manual_seed(0)
    m = HistoryEncoder(d=32, n_layers=1, n_heads=2, max_len=8).eval()
    B, L = 3, 8
    e = torch.nn.functional.normalize(torch.randn(B, L, 128), dim=-1)
    codes = [torch.randint(0, 5, (B, L)) for _ in range(3)]
    valid = torch.ones(B, L, dtype=torch.bool)
    valid[0, :3] = False
    valid[2] = False
    h1 = m(e, *codes, valid)
    e2 = e.clone()
    e2[:, -1] = torch.nn.functional.normalize(torch.randn(B, 128), dim=-1)
    h2 = m(e2, *codes, valid)
    assert torch.allclose(h1[:, :-1], h2[:, :-1], atol=1e-5)
    assert not torch.allclose(h1[:, -1], h2[:, -1])
    assert torch.isfinite(h1).all()
    u = m.user_vectors(e, *codes, valid)
    assert torch.allclose(u[2], torch.zeros(32)) and abs(float(u[1].norm()) - 1) < 1e-4


def test_pretraining_learns_cluster_structure(tmp_path):
    store, _ = _toy_store()
    model = HistoryEncoder(d=32, n_layers=1, n_heads=2, max_len=store.max_len)
    log = pretrain(
        store, model, tmp_path, epochs=20, batch_size=64, lr=3e-3, n_neg=64, device='cpu', seed=0, log_every=10
    )
    first, last = log[0]['loss'], log[-1]['loss']

    assert last < first - 0.5, (first, last)
    assert (tmp_path / 'encoder.pt').exists()


def test_encode_matches_manual_cosine_and_attach_fills_missing():
    torch.manual_seed(0)
    store, _ = _toy_store(n=40, with_candidates=True)
    model = HistoryEncoder(d=32, n_layers=1, n_heads=2, max_len=store.max_len).eval()
    scores = encode_candidates(store, model, batch_size=16)
    assert scores.shape == (200, 3)

    i = int(np.flatnonzero((store.cand_feed == 5) & (store.cand_tok >= 0))[0])
    tok = store.tok[5:6]
    e = (
        torch.nn.functional.normalize(torch.from_numpy(store.emb[np.maximum(tok, 0)]).float(), dim=-1)
        * torch.from_numpy(tok >= 0)[..., None].float()
    )
    to = lambda a: torch.from_numpy(a[5:6].astype(np.int64))
    with torch.no_grad():
        u = model.user_vectors(e, to(store.etype), to(store.source), to(store.cat), torch.from_numpy(tok >= 0))[0]
        v = model.item_tower(
            torch.nn.functional.normalize(torch.from_numpy(store.emb[store.cand_tok[i]]).float(), dim=-1)
        )
    assert abs(float((u * v).sum()) - float(scores['nn_cos'][i])) < 1e-4
    assert float(scores.filter(pl.Series(store.cand_tok < 0))['nn_cos'].abs().max()) == 0.0
    frame = pl.DataFrame(
        {'feed_id': [5, 5, 6], 'item_id': [int(store.cand_item[i]), 123456789, int(store.cand_item[30])]}
    ).with_columns(pl.all().cast(pl.Int32))
    out = attach_nn(frame, scores)
    assert out['nn_cos'][1] == 0.0 and abs(float(out['nn_cos'][0]) - float(scores['nn_cos'][i])) < 1e-6
