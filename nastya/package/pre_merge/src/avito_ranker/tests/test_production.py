import math

import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.nn.production import PositionTower, absolute_positions, pos_hparams, production_order_loss
from avito_ranker.nn.ranker import (
    FeedBatcher,
    FeedRanker,
    HistoryFeedRanker,
    load_ranker_checkpoint,
    ndcg_of,
    ranker_from_hparams,
    save_ranker,
    score_store,
    train_ranker,
)
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _toy_hist
from tests.test_numeric import _cli_setup


def _manual_pl(scores, pos, depth):
    order = np.argsort(pos)
    s, p = np.asarray(scores, float)[order], np.asarray(pos)[order]
    steps = [math.log(np.exp(s[k:]).sum()) - s[k] for k in range(len(s) - 1) if p[k] < depth]
    return np.mean(steps) if steps else None


def test_production_order_loss_matches_a_hand_computation_with_shuffled_rows_padding_and_truncation():
    rng = np.random.default_rng(0)
    m = torch.tensor([50, 9, 31, 2])
    pos_lists = [[0, 3, 7, 12, 35, 49], [8, 2, 5], [30, 29, 0, 1], [1]]
    L = max(map(len, pos_lists))
    scores = torch.tensor(rng.normal(size=(4, L)), dtype=torch.float32)
    pos_rel = torch.zeros(4, L)
    valid = torch.zeros(4, L, dtype=torch.bool)
    for i, pl_ in enumerate(pos_lists):
        pos_rel[i, : len(pl_)] = torch.tensor(pl_, dtype=torch.float32) / (m[i] - 1)
        valid[i, : len(pl_)] = True
    scores[~valid] = 1e3
    depth = 10
    expected = [_manual_pl(scores[i, : len(p)].numpy(), p, depth) for i, p in enumerate(pos_lists)]

    assert expected[3] is None
    want = np.mean([e for e in expected if e is not None])
    got = production_order_loss(scores, pos_rel, m, valid, depth)
    assert got.item() == pytest.approx(want, rel=1e-5)

    np.testing.assert_array_equal(
        absolute_positions(pos_rel.half(), m)[valid].numpy(),
        np.concatenate([np.asarray(p, np.float32) for p in pos_lists]),
    )


def test_production_order_loss_prefers_the_production_order_and_handles_batches_without_steps():
    m = torch.tensor([20])
    pos_rel = (torch.arange(8, dtype=torch.float32) / 19).unsqueeze(0)
    valid = torch.ones(1, 8, dtype=torch.bool)
    agree = -torch.arange(8, dtype=torch.float32).unsqueeze(0) * 2.0
    assert production_order_loss(agree, pos_rel, m, valid) < production_order_loss(-agree, pos_rel, m, valid)
    s = torch.zeros(1, 8, requires_grad=True)
    production_order_loss(s, pos_rel, m, valid).backward()
    assert torch.isfinite(s.grad).all() and s.grad[0, 0] < 0 < s.grad[0, -1]
    s2 = torch.randn(2, 3, requires_grad=True)
    v2 = torch.tensor([[True, False, False], [True, True, False]])
    out = production_order_loss(s2, torch.tensor([[0.0, 0, 0], [0.5, 1.0, 0]]), torch.tensor([5, 81]), v2, depth=30)
    assert out.item() == 0.0
    out.backward()
    assert torch.all(s2.grad == 0)


def test_production_order_loss_does_not_depend_on_batch_padding_when_pos_rel_exceeds_one():
    m = torch.tensor([6, 40])
    pos = [[0, 13, 21, 2, 17], [0, 1, 2, 3, 4, 5, 6, 7]]
    L = 8
    rng = np.random.default_rng(3)
    scores = torch.tensor(rng.normal(size=(2, L)), dtype=torch.float32)
    pos_rel = torch.zeros(2, L)
    valid = torch.zeros(2, L, dtype=torch.bool)
    for i, p in enumerate(pos):
        pos_rel[i, : len(p)] = torch.tensor(p, dtype=torch.float32) / (m[i] - 1)
        valid[i, : len(p)] = True
    assert pos_rel[0].max() > 2
    alone = production_order_loss(scores[:1, :5], pos_rel[:1, :5], m[:1], valid[:1, :5])
    want = _manual_pl(scores[0, :5].numpy(), pos[0], 30)
    assert alone.item() == pytest.approx(want, rel=1e-5)
    padded = production_order_loss(scores[:1], pos_rel[:1], m[:1], valid[:1])
    assert padded.item() == pytest.approx(want, rel=1e-5)
    both = production_order_loss(scores, pos_rel, m, valid)
    assert both.item() == pytest.approx((want + _manual_pl(scores[1].numpy(), pos[1], 30)) / 2, rel=1e-5)


def test_default_model_is_unchanged_and_tower_model_ignores_the_position_at_inference():
    torch.manual_seed(0)
    old = HistoryFeedRanker(2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=6)
    keys = set(old.state_dict())
    assert old.pos_input and old.pos_tower is None and old.aux_out is None
    assert not any(k.startswith(('pos_tower', 'aux_out')) for k in keys) and old.num[0].in_features == 3
    torch.manual_seed(0)
    tower = HistoryFeedRanker(
        2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=6, pos_mode='tower', aux_head=True
    ).eval()
    assert tower.num[0].in_features == 2 and tower.aux_out.in_features == tower.head[-1].in_features
    store = _toy_store(10, seed=1)
    hist = _toy_hist(store, L=6)
    bt = FeedBatcher(store, torch.device('cpu'), hist)
    b0, b1 = bt.batch(np.arange(4), pos_fill=0.0), bt.batch(np.arange(4))
    assert torch.equal(b1['m'], torch.from_numpy(store.m[:4].astype(np.int64)))
    with torch.no_grad():
        assert torch.equal(tower.score(b0), tower.score(b1))
        o = tower.outputs(b1)
        assert torch.allclose(o['score'], tower.score(b1), atol=1e-6) and o['aux'].shape == o['score'].shape
        assert not torch.allclose(tower.click_logits(o['score'], b0), tower.click_logits(o['score'], b1))
        old.eval()
        assert not torch.equal(old.score(b0), old.score(b1))

    np.testing.assert_array_equal(score_store(tower, bt, None, [0.0]), score_store(tower, bt, None, [0.0, 0.25, 0.75]))


def test_observation_dropout_and_validation():
    torch.manual_seed(0)
    model = FeedRanker(2, d=8, hidden=(16,), dropout=0.0, pos_mode='tower').train()
    store = _toy_store(6, seed=2)
    b = FeedBatcher(store, torch.device('cpu')).batch(np.arange(6))
    score = model.score(b)
    g = model.pos_tower(b['pos_rel'], b['m'])
    mixed = model.click_logits(score, b, pos_dropout=0.5) - score
    kept = torch.isclose(mixed, g)
    assert kept.any() and (~kept).any() and torch.all(mixed[~kept] == 0)
    model.eval()
    assert torch.allclose(model.click_logits(score, b, pos_dropout=0.5), score + g)
    with pytest.raises(ValueError, match='aux_head needs'):
        FeedRanker(2, pos_mode='input', aux_head=True)
    with pytest.raises(ValueError, match='pos_mode must be'):
        FeedRanker(2, pos_mode='exposure')
    for bad in (
        {'pos_mode': 'input', 'pos_dropout': 0.1},
        {'pos_mode': 'tower', 'pos_dropout': 1.0},
        {'pos_mode': 'tower', 'aux_weight': -1},
        {'aux_depth': 0, 'pos_mode': 'none'},
        {'pos_mode': 'tower', 'aux_wieght': 1.0},
    ):
        with pytest.raises(ValueError):
            train_ranker(store, store, np.arange(2), {}, [0.0], d=8, hidden=(16,), epochs=1, device='cpu', position=bad)


@pytest.mark.parametrize('pos_mode,aux', [('tower', True), ('none', True), ('tower', False)])
def test_position_settings_rebuild_from_the_checkpoint(tmp_path, pos_mode, aux):
    torch.manual_seed(0)
    model = HistoryFeedRanker(
        2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=6, pos_mode=pos_mode, aux_head=aux
    ).eval()
    hp = {
        'n_num': 2,
        'd': 16,
        'dropout': 0.0,
        'layers': 1,
        'heads': 2,
        'history': True,
        'pos_mode': pos_mode,
        'aux_head': aux,
    }
    save_ranker(model, tmp_path / 'm.pt', hp)
    rebuilt = ranker_from_hparams(*load_ranker_checkpoint(tmp_path / 'm.pt'), max_hist=6).eval()
    store = _toy_store(12, seed=5)
    hist = _toy_hist(store, L=6)
    for out in ('score', 'aux') if aux else ('score',):
        np.testing.assert_array_equal(
            score_store(model, FeedBatcher(store, torch.device('cpu'), hist), None, [0.0], output=out),
            score_store(rebuilt, FeedBatcher(store, torch.device('cpu'), hist), None, [0.0], output=out),
        )
    assert pos_hparams({})['pos_mode'] == 'input'
    with pytest.raises(RuntimeError):
        ranker_from_hparams({**hp, 'pos_mode': 'input', 'aux_head': False}, model.state_dict(), max_hist=6)


def _production_toy(n_feeds, seed):
    store = _toy_store(n_feeds, seed=seed)
    rng = np.random.default_rng(seed)
    x0 = store.x[:, 0].astype(np.float32)
    r = 3 * x0 + rng.normal(scale=0.5, size=len(x0))
    pos_rel = np.zeros(len(x0), np.float16)
    target = np.zeros(len(x0), np.int8)
    for g in range(store.n_feeds):
        a, b = store.offsets[g], store.offsets[g + 1]
        rank = np.empty(b - a, np.int64)
        rank[np.argsort(-r[a:b])] = np.arange(b - a)
        pos_rel[a:b] = rank / max(b - a - 1, 1)
        logit = r[a:b] - 1.0 * rank
        target[a + int(np.argmax(logit + rng.gumbel(size=b - a)))] = 1
    store.pos_rel, store.target = pos_rel, target
    return store


def test_production_order_head_learns_the_production_ranking():
    train, val = _production_toy(300, seed=11), _production_toy(80, seed=12)
    feeds = np.arange(val.n_feeds)
    model, res = train_ranker(
        train,
        val,
        feeds,
        {'all': feeds},
        [0.0],
        d=16,
        hidden=(32,),
        dropout=0.0,
        epochs=4,
        batch_feeds=16,
        lr=3e-3,
        eval_every=50,
        device='cpu',
        seed=0,
        position={'pos_mode': 'tower', 'aux_weight': 1.0, 'aux_depth': 30},
    )
    assert model.aux_out is not None and 'aux_all' in res and res['aux_val_scores'].shape == val.target.shape
    aux = res['aux_val_scores']
    corr = np.corrcoef(aux, val.x[:, 0].astype(np.float32))[0, 1]
    assert corr > 0.6, corr
    assert 'aux_loss' in res['log'][-1] and np.isfinite(res['log'][-1]['aux_loss'])
    rnd = ndcg_of(val, feeds, np.random.default_rng(0).random(len(val.target)))[0]
    assert res['all'] > rnd and res['aux_all'] > rnd


def test_nn_train_tower_with_aux_writes_both_score_files_and_rescore_reproduces(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    r = CliRunner().invoke(
        main,
        [
            '--config',
            str(cfg),
            'nn-train',
            '--label',
            'T',
            '--history',
            '--epochs',
            '1',
            '--pos-mode',
            'tower',
            '--pos-dropout',
            '0.2',
            '--aux-weight',
            '0.5',
        ],
    )
    assert r.exit_code == 0, r.output
    assert 'position tower dropout 0.2 | production-order head weight 0.5 depth 30' in r.output
    assert 'production-order head alone' in r.output
    stem = 'T_b_hist_tower_pd0.2_aux0.5_s0'
    hp, _ = load_ranker_checkpoint(out / f'{stem}.pt')
    assert (hp['pos_mode'], hp['pos_dropout'], hp['aux_weight'], hp['aux_depth'], hp['aux_head']) == (
        'tower',
        0.2,
        0.5,
        30,
        True,
    )
    for split in ('val', 'test'):
        assert (out / f'{stem}_{split}.parquet').exists() and (out / f'{stem}_aux_{split}.parquet').exists()
    log = pl.read_csv(tmp_path / 'art' / 'experiments.csv')
    assert log['variant'][0] == 'b_hist_tower_pd0.2_aux0.5_s0' and 'production-order head' in log['notes'][0]
    r2 = CliRunner().invoke(
        main, ['--config', str(cfg), 'rescore', '--model', str(out / f'{stem}.pt'), '--split', 'val', '--label', 're']
    )
    assert r2.exit_code == 0, r2.output
    np.testing.assert_allclose(
        pl.read_parquet(out / 're_val.parquet')['score'].to_numpy(),
        pl.read_parquet(out / f'{stem}_val.parquet')['score'].to_numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    bad = CliRunner().invoke(
        main, ['--config', str(cfg), 'nn-train', '--history', '--epochs', '1', '--aux-weight', '0.5']
    )
    assert bad.exit_code != 0 and 'needs --pos-mode tower or none' in bad.output


def test_nn_train_position_defaults_keep_the_original_model():
    from avito_ranker.cli import _nn_train_cfg, _pos_tag

    tc = _nn_train_cfg({})
    assert (tc['pos_mode'], tc['aux_weight']) == ('input', 0.0)
    po = {k: tc[k] for k in ('pos_mode', 'pos_dropout', 'aux_weight', 'aux_depth')}
    assert _pos_tag(po) == ''
    assert _pos_tag({**po, 'pos_mode': 'none', 'aux_weight': 1.0, 'aux_depth': 50}) == '_nopos_aux1d50'
