import json

import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.nn.feeds import FeedStore
from avito_ranker.nn.finetune import finetune, split_feeds
from avito_ranker.nn.ranker import FeedBatcher, HistoryFeedRanker, random_display_positions, save_ranker, train_ranker
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _toy_hist


def test_random_display_positions_are_a_permutation_per_feed():
    lengths = np.array([5, 1, 3, 7])
    rng = np.random.default_rng(0)
    p = random_display_positions(lengths, rng)
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    for s, m in zip(starts, lengths):
        np.testing.assert_allclose(np.sort(p[s : s + m]), np.linspace(0, 1, m) if m > 1 else [0.0], atol=1e-6)
    q = random_display_positions(lengths, rng)
    assert not np.array_equal(p, q)
    np.testing.assert_array_equal(random_display_positions(lengths, np.random.default_rng(0)), p)


def test_batcher_random_positions_and_exclusive_options():
    store = _toy_store(12)
    b = FeedBatcher(store, torch.device('cpu'))
    t = b.batch(np.array([0, 1, 2]), pos_rng=np.random.default_rng(1))
    v = t['pos_rel'][t['valid']]
    assert float(v.min()) == 0.0 and float(v.max()) == 1.0
    with pytest.raises(ValueError, match='mutually exclusive'):
        b.batch(np.array([0]), pos_fill=0.0, pos_rng=np.random.default_rng(0))


def test_split_feeds_modes():
    day = np.array([20718, 20720, 20719, 20721, 20718])
    a, b = split_feeds(day, 20720, 'val-a')
    np.testing.assert_array_equal(a, [0, 2, 4])
    np.testing.assert_array_equal(b, [1, 3])
    a2, b2 = split_feeds(day, 20720, 'val-b')
    np.testing.assert_array_equal(a2, [1, 3])
    np.testing.assert_array_equal(b2, [0, 2, 4])
    allf, none = split_feeds(day, 20720, 'all')
    np.testing.assert_array_equal(allf, np.arange(5)) and none is None
    with pytest.raises(ValueError):
        split_feeds(day, 20720, 'val')


def _shifted_val(n_feeds: int, seed: int) -> FeedStore:
    s = _toy_store(n_feeds, seed=seed)
    target = np.zeros_like(s.target)
    x1 = s.x[:, 1].astype(np.float32)
    for g in range(s.n_feeds):
        a, b = s.offsets[g], s.offsets[g + 1]
        target[a + int(np.argmax(x1[a:b]))] = 1
    s.target = target
    return s


@pytest.mark.parametrize('pos_mode', ['perm', 'fill-batch'])
def test_finetune_learns_the_val_relationship_and_reports_held_out_gain(pos_mode):
    torch.manual_seed(0)
    train, es_store = _toy_store(160, seed=1), _toy_store(40, seed=2)
    th, eh = _toy_hist(train, L=6, signal=False), _toy_hist(es_store, L=6, signal=False)
    model, _ = train_ranker(
        train,
        es_store,
        np.arange(20),
        {'x': np.arange(20, 40)},
        [0.0],
        d=16,
        hidden=(32,),
        dropout=0.0,
        epochs=2,
        batch_feeds=16,
        lr=3e-3,
        eval_every=10,
        device='cpu',
        seed=0,
        hist_train=th,
        hist_val=eh,
        n_layers=1,
        n_heads=2,
    )
    val = _shifted_val(200, seed=3)
    vh = _toy_hist(val, L=6, signal=False)
    tr, held = split_feeds(val.day, 20720, 'val-a')
    res = finetune(
        model,
        val,
        vh,
        tr,
        held,
        [0.0, 0.5],
        torch.device('cpu'),
        epochs=15,
        lr=3e-3,
        batch_feeds=16,
        pos_mode=pos_mode,
        seed=0,
        log=lambda *_: None,
    )
    assert len(res.epochs) == 15 and not model.training
    d, se = res.delta
    assert d > 0.1 and d > 4 * se, (d, se, res.base_heldout.mean(), res.heldout.mean())


def _cli_setup(tmp_path):
    out = tmp_path / 'nn'
    out.mkdir()
    val, test = _shifted_val(120, seed=5), _toy_store(30, seed=6)
    for name, s in (('val', val), ('test', test)):
        s.save(out / f'feeds_{name}.npz')
        _toy_hist(s, L=6, signal=False).save(out / f'hist_{name}.npz')
    torch.manual_seed(0)
    model = HistoryFeedRanker(2, d=16, dropout=0.1, n_layers=1, n_heads=2, max_hist=6)
    hp = {
        'n_num': 2,
        'd': 16,
        'dropout': 0.1,
        'layers': 1,
        'heads': 2,
        'columns': val.columns,
        'history': True,
        'masked': [],
        'hist_suffix': '',
    }
    save_ranker(model, out / 'NN_b_hist_s0.pt', hp)
    cfg = tmp_path / 'configs' / 'c.yaml'
    cfg.parent.mkdir()
    cfg.write_text(
        f'paths:\n  data_root: {tmp_path}\n  artifacts: {tmp_path / "art"}\n  template: {tmp_path / "t.parquet"}\n'
        f'validation:\n  val_b_from_day: 20720\nlgbm: {{}}\nnn:\n  out_dir: {out}\n  device: cpu\n'
    )
    return out, cfg, val, test


def test_nn_finetune_cli_writes_scores_heldout_checkpoint_and_log(tmp_path):
    from avito_ranker.cli import main

    out, cfg, val, test = _cli_setup(tmp_path)
    args = [
        '--config',
        str(cfg),
        'nn-finetune',
        '--model',
        str(out / 'NN_b_hist_s0.pt'),
        '--epochs',
        '2',
        '--lr',
        '1e-3',
        '--batch-feeds',
        '16',
    ]
    r = CliRunner().invoke(main, args + ['--on', 'val-a', '--label', 'ft'])
    assert r.exit_code == 0, r.output
    assert 'held-out val-B' in r.output
    scores = pl.read_parquet(out / 'ft_val.parquet')
    held = pl.read_parquet(out / 'ft_heldout_val.parquet')
    test_scores = pl.read_parquet(out / 'ft_test.parquet')
    assert scores.height == len(val.target) and test_scores.height == len(test.target)
    val_b_ids = set(val.feed_id[val.day >= 20720].tolist())
    assert set(held['feed_id'].to_list()) == val_b_ids
    log = pl.read_csv(tmp_path / 'art' / 'experiments.csv')
    assert (
        log['exp'][0] == 'ft'
        and log['variant'][0] == 'ft-val-a'
        and 0 < log['val_b'][0] <= 1
        and 'paired' in log['notes'][0]
    )
    info = json.loads((out / 'ft_log.json').read_text())
    assert (
        info['finetune']['on'] == 'val-a' and info['finetune']['pos_mode'] == 'fill-batch' and len(info['epochs']) == 2
    )

    r2 = CliRunner().invoke(
        main, ['--config', str(cfg), 'rescore', '--model', str(out / 'ft.pt'), '--split', 'val', '--label', 're']
    )
    assert r2.exit_code == 0, r2.output
    np.testing.assert_allclose(
        pl.read_parquet(out / 're_val.parquet')['score'].to_numpy(), scores['score'].to_numpy(), rtol=1e-5, atol=1e-6
    )

    r3 = CliRunner().invoke(main, ['--config', str(cfg), 'nn-finetune', '--model', str(out / 'ft.pt'), '--on', 'all'])
    assert r3.exit_code != 0 and 'already fine-tuned' in r3.output


def test_nn_finetune_cli_on_all_val_has_no_heldout(tmp_path):
    from avito_ranker.cli import main

    out, cfg, val, _ = _cli_setup(tmp_path)
    r = CliRunner().invoke(
        main,
        [
            '--config',
            str(cfg),
            'nn-finetune',
            '--model',
            str(out / 'NN_b_hist_s0.pt'),
            '--on',
            'all',
            '--epochs',
            '1',
            '--pos-mode',
            'perm',
        ],
    )
    assert r.exit_code == 0, r.output
    label = 'NN_b_hist_s0_ft-all-perm-s0'
    assert (out / f'{label}_val.parquet').exists() and (out / f'{label}_test.parquet').exists()
    assert not (out / f'{label}_heldout_val.parquet').exists()
    row = pl.read_csv(tmp_path / 'art' / 'experiments.csv').row(0, named=True)
    assert row['variant'] == 'ft-all' and row['val_b'] is None and 'no held-out set' in row['notes']
