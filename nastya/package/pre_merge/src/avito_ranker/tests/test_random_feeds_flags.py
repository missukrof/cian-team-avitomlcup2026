import json

import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.nn.production import POS_DEFAULTS, PositionTower, absolute_positions
from avito_ranker.nn.ranker import listwise_loss, load_ranker_checkpoint, train_ranker
from avito_ranker.nn.tricks import click_loss, listwise_terms, tricks_hparams
from tests.test_numeric import _cli_setup


def test_tower_without_pos_end_is_the_original_three_input_tower():
    assert POS_DEFAULTS['pos_end'] is False
    torch.manual_seed(0)
    a = PositionTower()
    torch.manual_seed(0)
    b = PositionTower(pos_end=False)
    assert a.net[0].in_features == 3 and all(
        torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())
    )
    pos_rel = torch.tensor([[0.0, 0.5, 1.0]], dtype=torch.float16)
    m = torch.tensor([3])
    assert torch.equal(a(pos_rel, m), a(pos_rel, m, torch.ones(1, 3, dtype=torch.bool)))


def test_pos_end_input_is_the_distance_to_the_last_valid_slot():
    t = PositionTower(pos_end=True)
    assert t.net[0].in_features == 4
    m = torch.tensor([11, 11])
    pos = torch.tensor([[0.0, 4.0, 7.0, 10.0], [2.0, 3.0, 9.0, 0.0]])
    valid = torch.tensor([[True, True, True, False], [True, True, True, False]])
    pos_rel = (pos / 10.0).half()
    assert torch.equal(absolute_positions(pos_rel, m), pos)
    seen = {}
    t.net[0].register_forward_hook(lambda mod, inp, out: seen.update(x=inp[0]))
    t(pos_rel, m, valid)
    d = seen['x'][..., 3] * np.log1p(300)
    expect = torch.log1p(torch.tensor([[7.0, 3.0, 0.0, 0.0], [7.0, 6.0, 0.0, 9.0]]))
    assert torch.allclose(d[valid], expect[valid], atol=1e-4)


def test_click_loss_external_feed_weight_is_a_weighted_mean():
    g = torch.Generator().manual_seed(1)
    s = torch.randn(3, 5, generator=g)
    target = torch.tensor([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 1, 0]])
    valid = torch.ones(3, 5, dtype=torch.bool)
    b = {
        'target': target,
        'valid': valid,
        'feeds': torch.tensor([0, 1, 2]),
        'pos_rel': torch.zeros(3, 5),
        'x': torch.zeros(3, 5, 1),
    }
    fw = torch.tensor([1.0, 3.0, 0.0])
    terms, _ = listwise_terms(s, target, valid)
    got = click_loss(s, b, tricks_hparams({}), feed_w=fw)
    assert got.item() == pytest.approx(((terms * fw).sum() / fw.sum()).item(), rel=1e-6)
    ones = click_loss(s, b, tricks_hparams({}), feed_w=torch.ones(3))
    assert ones.item() == pytest.approx(listwise_loss(s, target, valid).item(), rel=1e-6)


def _toy():
    from tests.test_nn_ranker import _toy_store

    return _toy_store(160, seed=4), _toy_store(40, seed=5)


def test_train_ranker_feed_weight_and_pos_end_train_and_validate():
    train, val = _toy()
    feeds = np.arange(val.n_feeds)
    common = dict(
        d=8,
        hidden=(16,),
        dropout=0.0,
        epochs=1,
        batch_feeds=40,
        lr=3e-3,
        eval_every=2,
        device='cpu',
        seed=0,
        position={'pos_mode': 'tower', 'pos_dropout': 0.3},
        averaging={'final': 'last'},
    )
    _, ref = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], **common)
    _, ones = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], feed_weight=np.ones(train.n_feeds), **common)
    _, twos = train_ranker(
        train, val, feeds[:10], {'all': feeds}, [0.0], feed_weight=np.full(train.n_feeds, 2.0), **common
    )
    assert np.array_equal(ones['val_scores'], twos['val_scores']), (
        'the weights are normalised in the batch: a constant scale is a no-op'
    )
    assert np.allclose(ones['val_scores'], ref['val_scores'], atol=0.02), (
        'unit weights ~ the plain click loss (same losses, fp order differs)'
    )
    w = np.where(np.arange(train.n_feeds) % 2 == 0, 3.0, 0.5)
    _, wr = train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], feed_weight=w, **common)
    assert np.isfinite(wr['val_scores']).all() and not np.allclose(wr['val_scores'], ref['val_scores'])
    with pytest.raises(ValueError):
        train_ranker(train, val, feeds[:10], {'all': feeds}, [0.0], feed_weight=np.ones(3), **common)
    _, pe = train_ranker(
        train, val, feeds[:10], {'all': feeds}, [0.0], **{**common, 'position': {'pos_mode': 'tower', 'pos_end': True}}
    )
    assert np.isfinite(pe['val_scores']).all()
    with pytest.raises(ValueError):
        train_ranker(
            train,
            val,
            feeds[:10],
            {'all': feeds},
            [0.0],
            **{**common, 'position': {'pos_mode': 'input', 'pos_end': True}},
        )


def test_cli_flags_tag_the_run_exclude_feeds_and_reload_the_pos_end_checkpoint(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    args = ['--config', str(cfg), 'nn-train', '--label', 'T', '--history', '--epochs', '1', '--pos-mode', 'tower']
    r = CliRunner().invoke(main, args + ['--pos-end'])
    assert r.exit_code == 0, r.output
    pt = out / 'T_b_hist_tower_pe_s0.pt'
    assert pt.exists(), sorted(p.name for p in out.glob('T_*.pt'))
    hp, state = load_ranker_checkpoint(pt)
    assert hp['pos_end'] is True and state['pos_tower.net.0.weight'].shape[1] == 4
    r = CliRunner().invoke(
        main, ['--config', str(cfg), 'rescore', '--model', str(pt), '--split', 'val', '--label', 'pe_r']
    )
    assert r.exit_code == 0, r.output
    assert (out / 'pe_r_val.parquet').exists()
    assert (
        CliRunner()
        .invoke(main, ['--config', str(cfg), 'nn-train', '--label', 'T', '--history', '--epochs', '1', '--pos-end'])
        .exit_code
        == 2
    )

    from avito_ranker.nn.feeds import FeedStore

    fids = None
    for p in out.glob('feeds_train*.npz'):
        fids = np.load(p)['feed_id']
    assert fids is not None
    ex = tmp_path / 'ex.parquet'
    pl.DataFrame({'feed_id': fids[::3].astype(np.int64)}).write_parquet(ex)
    r = CliRunner().invoke(main, args + ['--exclude-feeds', str(ex)])
    assert r.exit_code == 0, r.output
    assert 'excluded train feeds' in r.output and any(
        p.name.startswith('T_b_hist_tower_ex') for p in out.glob('T_*.pt')
    )
    wf = tmp_path / 'w.parquet'
    pl.DataFrame({'feed_id': fids.astype(np.int64), 'w': np.full(len(fids), 2.0)}).write_parquet(wf)
    r = CliRunner().invoke(main, args + ['--feed-weight-file', str(wf)])
    assert r.exit_code == 0, r.output
    assert 'feed weights' in r.output and any('_fww' in p.name for p in out.glob('T_*.pt'))
    assert CliRunner().invoke(main, args + ['--feed-weight-file', str(wf), '--feed-weight-col', 'nope']).exit_code == 2
