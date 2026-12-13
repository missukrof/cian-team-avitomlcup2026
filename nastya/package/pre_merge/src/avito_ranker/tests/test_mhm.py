import math

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn.functional as F
from click.testing import CliRunner

from avito_ranker.nn.mhm import masked_item_infonce, mhm_hparams, sample_history_mask
from avito_ranker.nn.ranker import (
    FeedBatcher,
    HistoryFeedRanker,
    load_ranker_checkpoint,
    ranker_from_hparams,
    save_ranker,
    score_store,
    train_ranker,
)
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _toy_hist
from tests.test_numeric import _cli_setup


def test_mask_sampling_respects_validity_rate_and_cap():
    torch.manual_seed(0)
    valid = torch.rand(64, 50) < 0.8
    m = sample_history_mask(valid, 0.15)
    assert not (m & ~valid).any()
    assert abs(m.sum().item() / valid.sum().item() - 0.15) < 0.02
    capped = sample_history_mask(valid, 0.5, max_tokens=100)
    assert capped.sum().item() == 100 and not (capped & ~valid).any()
    for bad, msg in (
        ({'mhm_rate': 0.0}, 'rate'),
        ({'mhm_rate': 1.0}, 'rate'),
        ({'mhm_weight': -1}, 'weight'),
        ({'mhm_wieght': 1}, 'unknown'),
    ):
        with pytest.raises(ValueError, match=msg):
            mhm_hparams(bad)
    assert mhm_hparams(None) == {'mhm_weight': 0.0, 'mhm_rate': 0.15}


def test_infonce_matches_a_hand_computation_and_skips_duplicate_items():
    torch.manual_seed(1)
    pred, target = torch.randn(5, 8), F.normalize(torch.randn(5, 8), dim=-1)
    tok = torch.tensor([10, 11, 10, 12, 13])
    log_tau = torch.tensor(math.log(0.2))
    q = F.normalize(pred, dim=-1)
    logits = (q @ target.T / 0.2).numpy()
    want = []
    for i in range(5):
        keep = [j for j in range(5) if j == i or tok[j] != tok[i]]
        row = logits[i, keep]
        want.append(-(logits[i, i] - np.log(np.exp(row - row.max()).sum()) - row.max()))
    assert masked_item_infonce(pred, target, tok, log_tau).item() == pytest.approx(np.mean(want), rel=1e-5)
    perfect = masked_item_infonce(target * 50, target, torch.arange(5), torch.tensor(math.log(0.05)))
    assert perfect.item() < 0.05
    empty = torch.zeros(0, 8, requires_grad=True)
    out = masked_item_infonce(empty, torch.zeros(0, 8), torch.zeros(0, dtype=torch.long), log_tau)
    out.backward()
    assert out.item() == 0.0


def test_masked_pass_and_default_model_unchanged():
    store = _toy_store(10, seed=3)
    hist = _toy_hist(store, L=6)
    b = FeedBatcher(store, torch.device('cpu'), hist).batch(np.arange(6))
    torch.manual_seed(0)
    plain = HistoryFeedRanker(2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=6).eval()
    torch.manual_seed(0)
    with_mhm = HistoryFeedRanker(2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=6, mhm=True).eval()
    extra = set(with_mhm.state_dict()) - set(plain.state_dict())
    assert extra == {'mhm_mask', 'mhm_proj.weight', 'mhm_proj.bias', 'mhm_log_tau'} and plain.mhm_proj is None
    shared = {k: v for k, v in with_mhm.state_dict().items() if k not in extra}
    assert all(torch.equal(v, plain.state_dict()[k]) for k, v in shared.items())
    with torch.no_grad():
        assert torch.equal(plain.score(b), with_mhm.score(b))
        cv, cs, hs = with_mhm._encode(b)
        assert torch.equal(torch.cat([cv, cs], -1), with_mhm.representation(b)) and hs.shape[:2] == b['h_valid'].shape
        none = torch.zeros_like(b['h_valid'])
        assert torch.allclose(torch.cat(with_mhm._encode(b, none)[:2], -1), with_mhm.representation(b), atol=1e-6)
        allm = with_mhm._encode(b, b['h_valid'].clone())[1]
        assert not torch.allclose(allm, cs)
    with_mhm.train()
    out = with_mhm.outputs_mhm(b, 0.5)
    assert (
        set(out) == {'score', 'aux', 'fate', 'mhm', 'kdh', 'hidden'}
        and out['score'].shape == b['valid'].shape
        and torch.isfinite(out['mhm'])
    )
    assert out['aux'] is None and out['fate'] is None
    out['mhm'].backward()
    assert with_mhm.mhm_proj.weight.grad is not None and with_mhm.mhm_mask.grad is not None
    with pytest.raises(ValueError, match='without mhm'):
        plain.outputs_mhm(b, 0.5)


def _fit(train, val, htr, hva, mhm=None, epochs=2):
    feeds = np.arange(val.n_feeds)
    return train_ranker(
        train,
        val,
        feeds[:15],
        {'all': feeds},
        [0.0],
        d=16,
        hidden=(32,),
        dropout=0.0,
        epochs=epochs,
        batch_feeds=8,
        lr=3e-3,
        eval_every=10,
        device='cpu',
        seed=0,
        hist_train=htr,
        hist_val=hva,
        n_layers=1,
        n_heads=2,
        mhm=mhm,
    )


def test_training_default_unchanged_mhm_learns_and_checkpoint_rebuilds(tmp_path):
    train, val = _toy_store(80, seed=4), _toy_store(30, seed=5)
    htr, hva = _toy_hist(train, L=8), _toy_hist(val, L=8)
    _, plain = _fit(train, val, htr, hva)
    _, zero = _fit(train, val, htr, hva, {'mhm_weight': 0.0})
    np.testing.assert_array_equal(zero['val_scores'], plain['val_scores'])
    assert 'mhm_loss' not in plain['log'][-1]
    _, res = _fit(train, val, htr, hva, {'mhm_weight': 1.0, 'mhm_rate': 0.3}, epochs=4)
    losses = [r['mhm_loss'] for r in res['log'] if 'mhm_loss' in r]
    assert len(losses) >= 3 and losses[-1] < losses[0], losses
    assert np.isfinite(res['val_scores']).all()
    torch.manual_seed(3)
    model = HistoryFeedRanker(2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=8, mhm=True).eval()
    hp = {'n_num': 2, 'd': 16, 'dropout': 0.0, 'layers': 1, 'heads': 2, 'history': True, 'mhm': True}
    save_ranker(model, tmp_path / 'm.pt', hp)
    rebuilt = ranker_from_hparams(*load_ranker_checkpoint(tmp_path / 'm.pt'), max_hist=8).eval()
    np.testing.assert_array_equal(
        score_store(model, FeedBatcher(val, torch.device('cpu'), hva), None, [0.0]),
        score_store(rebuilt, FeedBatcher(val, torch.device('cpu'), hva), None, [0.0]),
    )
    with pytest.raises(ValueError, match='history stores'):
        train_ranker(
            train, val, np.arange(5), {}, [0.0], d=8, hidden=(16,), epochs=1, device='cpu', mhm={'mhm_weight': 0.5}
        )


def test_cli_mhm_flags_and_names(tmp_path):
    from avito_ranker.cli import _mhm_tag, _nn_train_cfg, main

    out, cfg = _cli_setup(tmp_path)
    r = CliRunner().invoke(
        main,
        [
            '--config',
            str(cfg),
            'nn-train',
            '--label',
            'H',
            '--history',
            '--epochs',
            '1',
            '--num-emb',
            'ple',
            '--pos-mode',
            'tower',
            '--pos-dropout',
            '0.3',
            '--aux-weight',
            '0.5',
            '--mhm-weight',
            '0.2',
        ],
    )
    assert r.exit_code == 0, r.output
    assert 'masked history modelling weight 0.2 rate 0.15' in r.output and ' mhm ' in r.output
    stem = 'H_b_hist_ple_tower_pd0.3_aux0.5_mhm0.2_s0'
    hp, _ = load_ranker_checkpoint(out / f'{stem}.pt')
    assert (hp['mhm'], hp['mhm_weight'], hp['mhm_rate']) == (True, 0.2, 0.15)
    assert (out / f'{stem}_val.parquet').exists() and (out / f'{stem}_test.parquet').exists()
    log = pl.read_csv(tmp_path / 'art' / 'experiments.csv')
    assert log['variant'][-1] == 'b_hist_ple_tower_pd0.3_aux0.5_mhm0.2_s0' and 'mhm w 0.2' in log['notes'][-1]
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
    bad = CliRunner().invoke(main, ['--config', str(cfg), 'nn-train', '--epochs', '1', '--mhm-weight', '0.2'])
    assert bad.exit_code != 0 and 'needs --history' in bad.output
    tc = _nn_train_cfg({})
    assert _mhm_tag(mhm_hparams({k: tc[k] for k in ('mhm_weight', 'mhm_rate')})) == ''
    assert _mhm_tag(mhm_hparams({'mhm_weight': 0.5, 'mhm_rate': 0.3})) == '_mhm0.5r0.3'


def test_scores_are_fp32_under_bf16_autocast_and_unchanged_without_it():
    """The final layer runs in fp32 (): under bf16 autocast the scores of one feed no longer collide."""
    store = _toy_store(40, seed=6)
    hist = _toy_hist(store, L=6)
    b = FeedBatcher(store, torch.device('cpu'), hist).batch(np.arange(40))
    torch.manual_seed(0)
    model = HistoryFeedRanker(
        2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=6, pos_mode='tower', aux_head=True
    ).eval()
    with torch.no_grad():
        plain = model.score(b)
        assert torch.equal(plain, model.head(model.representation(b)).squeeze(-1))
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            s32 = model.score(b)
            s16 = model.head(model.representation(b)).squeeze(-1)
            out = model.outputs(b)
    assert s32.dtype == torch.float32 and out['score'].dtype == torch.float32 and out['aux'].dtype == torch.float32
    v = b['valid']
    assert torch.unique(s32[v]).numel() > torch.unique(s16.float()[v]).numel()
    assert torch.allclose(s32, plain, atol=0.05)
