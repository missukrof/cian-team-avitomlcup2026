import numpy as np
import polars as pl
import pytest
import torch
import torch.nn as nn
from click.testing import CliRunner

from avito_ranker.nn.averaging import WeightAverage, avg_hparams, build_averages, candidate_names, swapped_weights
from avito_ranker.nn.ranker import train_ranker
from tests.test_nn_ranker import _toy_store
from tests.test_numeric import _cli_setup


def _set(model: nn.Module, value: float) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(value)


def _avg_value(avg: WeightAverage) -> float:
    vals = torch.cat([t.flatten() for t in avg.avg.values()])
    assert torch.allclose(vals, vals[0])
    return float(vals[0])


def test_ema_matches_a_hand_computation_with_the_early_decay_ramp():
    model = nn.Linear(3, 2)
    ema = WeightAverage(model, 'ema', 0.9, total_steps=100)
    values = [1.0, 5.0, -2.0, 4.0, 0.5, 3.0, 7.0, 2.0, 1.0, 6.0, -1.0, 2.5, 8.0, 0.0, 3.0]
    want, n = None, 0
    for step, v in enumerate(values, start=1):
        _set(model, v)
        ema.update(model, step)
        if n == 0:
            want = v
        else:
            decay = min(0.9, (1 + n) / (10 + n))
            want = decay * want + (1 - decay) * v
        n += 1
        assert _avg_value(ema) == pytest.approx(want, rel=1e-6)
    assert ema.name == 'ema0.9' and ema.n == len(values)


def test_swa_is_the_mean_of_the_points_from_the_start_share_and_always_gets_one_point():
    model = nn.Linear(2, 1)
    swa = WeightAverage(model, 'swa', 0.5, total_steps=10)
    late = WeightAverage(model, 'swa', 0.99, total_steps=10)
    for step in range(1, 11):
        _set(model, float(step))
        swa.update(model, step)
        late.update(model, step)
    assert swa.start_step == 5 and swa.n == 5 and _avg_value(swa) == pytest.approx(np.mean([6, 7, 8, 9, 10]))
    assert late.n == 1 and _avg_value(late) == pytest.approx(10.0)
    with pytest.raises(RuntimeError, match='no update yet'):
        WeightAverage(model, 'swa', 0.5, total_steps=10).state_dict(model)


def test_state_dict_averages_parameters_only_and_keeps_dtypes_and_buffers():
    model = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4))
    ema = WeightAverage(model, 'ema', 0.5, total_steps=10)
    _set(model, 1.0)
    ema.update(model, 1)
    _set(model, 3.0)
    ema.update(model, 2)
    model[1].running_mean.fill_(7.0)
    state = ema.state_dict(model)
    assert set(state) == set(model.state_dict())
    assert torch.allclose(state['0.weight'], torch.full((4, 2), 2 / 11 * 1 + 9 / 11 * 3))
    assert torch.equal(state['1.running_mean'], torch.full((4,), 7.0))
    assert state['1.num_batches_tracked'].dtype == torch.long and state['0.weight'].dtype == torch.float32
    state['1.running_mean'].fill_(0.0)
    assert model[1].running_mean[0] == 7.0


def test_swapped_weights_restores_weights_and_mode_even_after_an_error():
    model = nn.Linear(2, 2).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    other = {k: torch.zeros_like(v) for k, v in before.items()}
    model.eval()
    with swapped_weights(model, other):
        assert torch.all(model.weight == 0)
        model.train()
    assert not model.training and torch.equal(model.weight, before['weight'])
    with pytest.raises(KeyError):
        with swapped_weights(model, other):
            raise KeyError('boom')
    assert torch.equal(model.bias, before['bias'])


def test_settings_validation_and_names():
    assert avg_hparams(None) == {'ema_decays': (), 'swa_starts': (), 'final': 'best'}
    s = avg_hparams({'ema_decays': [0.9995], 'swa_starts': [0.5, 0.75], 'final': 'swa0.75'})
    assert candidate_names(s['ema_decays'], s['swa_starts']) == ['best', 'last', 'ema0.9995', 'swa0.5', 'swa0.75']
    assert avg_hparams({'final': 'last'})['final'] == 'last'
    for bad, msg in (
        ({'ema_decays': [1.0]}, 'decay'),
        ({'swa_starts': [1.0]}, 'SWA start'),
        ({'swa_starts': [-0.1]}, 'SWA start'),
        ({'final': 'ema0.9'}, 'final must be'),
        ({'ema_decays': [0.9, 0.9]}, 'duplicate'),
        ({'emadecays': [0.9]}, 'unknown'),
    ):
        with pytest.raises(ValueError, match=msg):
            avg_hparams(bad)
    with pytest.raises(ValueError, match='duplicate'):
        build_averages(nn.Linear(1, 1), 10, swa_starts=[0.5, 0.50])


def _train(train, val, averaging):
    feeds = np.arange(val.n_feeds)
    return train_ranker(
        train,
        val,
        feeds[:20],
        {'all': feeds},
        [0.0, 0.5],
        d=8,
        hidden=(16,),
        dropout=0.1,
        epochs=3,
        batch_feeds=8,
        lr=3e-3,
        eval_every=10,
        device='cpu',
        seed=0,
        averaging=averaging,
    )


def test_train_ranker_keeps_the_default_path_and_reproduces_every_weight_set_as_final():
    train, val = _toy_store(64, seed=1), _toy_store(40, seed=2)
    _, plain = _train(train, val, None)
    assert 'variants' not in plain and 'final' not in plain and 'avg_es' not in plain['log'][-1]
    av = {'ema_decays': [0.9], 'swa_starts': [0.5]}
    _, res = _train(train, val, av)

    np.testing.assert_array_equal(res['val_scores'], plain['val_scores'])
    assert res['final'] == 'best' and res['best_step'] == plain['best_step'] and res['val_a_es'] == plain['val_a_es']
    assert set(res['variants']) == {'last', 'ema0.9', 'swa0.5'}
    assert all(set(r['avg_es']) <= {'ema0.9', 'swa0.5'} for r in res['log'] if 'avg_es' in r)
    assert 'swa0.5' in res['log'][-1]['avg_es'] and 'ema0.9' in res['log'][0]['avg_es']
    assert not np.allclose(res['variants']['ema0.9']['val_scores'], res['val_scores'])
    for name in ('ema0.9', 'last'):
        model, fin = _train(train, val, {**av, 'final': name})
        np.testing.assert_allclose(fin['val_scores'], res['variants'][name]['val_scores'], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(fin['variants']['best']['val_scores'], plain['val_scores'])
        assert fin['val_a_es'] == pytest.approx(res['variants'][name]['val_a_es']) and fin['all'] == pytest.approx(
            res['variants'][name]['all']
        )
        assert not model.training
    _, last_only = _train(train, val, {'final': 'last'})
    assert set(last_only['variants']) == {'best'}
    np.testing.assert_allclose(last_only['val_scores'], res['variants']['last']['val_scores'], rtol=1e-6, atol=1e-7)


def test_nn_train_writes_every_weight_set_and_rescore_reproduces_a_side_checkpoint(tmp_path):
    from avito_ranker.cli import main
    from avito_ranker.nn.ranker import load_ranker_checkpoint

    out, cfg = _cli_setup(tmp_path)
    r = CliRunner().invoke(
        main,
        [
            '--config',
            str(cfg),
            'nn-train',
            '--label',
            'W',
            '--history',
            '--epochs',
            '2',
            '--ema-decay',
            '0.9',
            '--swa-start',
            '0.5',
        ],
    )
    assert r.exit_code == 0, r.output
    assert 'weights best (also scored: last, ema0.9, swa0.5)' in r.output and 'weights ema0.9: val-B' in r.output
    stem = 'W_b_hist_wa_s0'
    for name in ('', '_last', '_ema0.9', '_swa0.5'):
        for split in ('val', 'test'):
            assert (out / f'{stem}{name}_{split}.parquet').exists(), (name, split)
        assert (out / f'{stem}{name}.pt').exists()
    assert load_ranker_checkpoint(out / f'{stem}_ema0.9.pt')[0]['weights'] == 'ema0.9'
    log = pl.read_csv(tmp_path / 'art' / 'experiments.csv')
    assert log['variant'][0] == 'b_hist_wa_s0' and '| swa0.5 val-A-ft' in log['notes'][0]
    r2 = CliRunner().invoke(
        main,
        ['--config', str(cfg), 'rescore', '--model', str(out / f'{stem}_swa0.5.pt'), '--split', 'val', '--label', 're'],
    )
    assert r2.exit_code == 0, r2.output
    np.testing.assert_allclose(
        pl.read_parquet(out / 're_val.parquet')['score'].to_numpy(),
        pl.read_parquet(out / f'{stem}_swa0.5_val.parquet')['score'].to_numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    bad = CliRunner().invoke(
        main, ['--config', str(cfg), 'nn-train', '--history', '--epochs', '1', '--final', 'ema0.9']
    )
    assert bad.exit_code != 0 and 'final must be one of' in bad.output


def test_nn_train_averaging_defaults_keep_old_variant_names():
    from avito_ranker.cli import _avg_desc, _avg_tag, _nn_train_cfg

    tc = _nn_train_cfg({})
    av = avg_hparams({k: tc[k] for k in ('ema_decays', 'swa_starts', 'final')})
    assert _avg_tag(av) == '' and _avg_desc(av) == 'best val-A-es checkpoint'
    assert _avg_tag(avg_hparams({'ema_decays': [0.9995], 'final': 'ema0.9995'})) == '_wa_ema0.9995'
    assert _avg_tag(avg_hparams({'final': 'last'})) == '_wa_last'
