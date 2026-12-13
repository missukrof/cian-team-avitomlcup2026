import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.e4 import E4, E4Store

CFG = dict(
    n_x=5,
    d=24,
    heads=4,
    layers=1,
    decoder_layers=1,
    lmax=32,
    dropout=0,
    metrics=4,
    metric_dim=8,
    numeric_encoding=True,
    time_context=True,
    cross_relations=True,
    calibrated=True,
    aux=True,
)


def _pair(rank=16):
    torch.manual_seed(17)
    control = E4(**CFG).eval()
    torch.manual_seed(17)
    model = E4(**CFG, hyper=rank).eval()
    return control, model


def test_starts_exactly_as_the_control(env):
    st = E4Store(C.STORE / 'val', 32)
    b = st.batch(np.arange(8), 'cpu')
    control, model = _pair()
    shared = control.state_dict()
    for key, value in shared.items():
        torch.testing.assert_close(value, model.state_dict()[key], atol=0, rtol=0)
    assert {k for k in model.state_dict() if k not in shared} == {
        k for k in model.state_dict() if k.startswith(('hyper_in.', 'hyper_g1.', 'hyper_g2.'))
    }
    s, order = model(b, return_aux=True)
    s0, order0 = control(b, return_aux=True)
    torch.testing.assert_close(s, s0, atol=0, rtol=0)
    torch.testing.assert_close(order, order0, atol=0, rtol=0)
    assert model.cfg['hyper'] == 16 and 'hyper' not in control.cfg


def test_gains_receive_gradients(env):
    st = E4Store(C.STORE / 'val', 32)
    b = st.batch(np.arange(8), 'cpu')
    _, model = _pair(4)
    model.train()
    s = model(b)
    s[b['c_valid']].square().mean().backward()
    for layer in (model.hyper_g1, model.hyper_g2):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0


def test_personal_gains_depend_on_the_user_and_keep_set_invariance(env):
    st = E4Store(C.STORE / 'val', 32)
    _, model = _pair(8)
    with torch.no_grad():
        for layer in (model.hyper_g1, model.hyper_g2):
            layer.weight.normal_(0, 0.5)
    control, _ = _pair(8)
    one = st.batch(np.array([0]), 'cpu')
    many = st.batch(np.arange(10), 'cpu')
    with torch.no_grad():
        torch.testing.assert_close(model(one)[0], model(many)[0, : st.M[0]], atol=2e-5, rtol=2e-5)

        longer = st.batch(np.array([5]), 'cpu')
        perm = torch.arange(st.M[5] - 1, -1, -1)
        expected = model(longer)[:, perm]
        for field in ('c_valid', 'c_emb', 'c_has', 'c_cat', 'xc', 'pos', 'tgt'):
            if field in longer:
                longer[field] = longer[field][:, perm]
        longer.pop('pos', None)
        longer.pop('tgt', None)
        torch.testing.assert_close(expected, model(longer), atol=2e-5, rtol=2e-5)

        b = st.batch(np.arange(8), 'cpu')
        assert not torch.allclose(model(b)[b['c_valid']], control(b)[b['c_valid']])
        seen = []
        hook = model.hyper_in.register_forward_hook(lambda m, i, o: seen.append(o.detach()))
        model(b)
        hook.remove()
        a = seen[0]
        assert a.shape == (8, 8) and torch.isfinite(a).all()
        assert (a - a[:1]).abs().amax(1)[1:].min() > 0


def test_cfg_roundtrip(env):
    st = E4Store(C.STORE / 'val', 32)
    b = st.batch(np.arange(8), 'cpu')
    _, model = _pair(4)
    with torch.no_grad():
        model.hyper_g2.weight.normal_(0, 0.3)
    loaded = E4.from_cfg(model.cfg).eval()
    loaded.load_state_dict(model.state_dict())
    torch.testing.assert_close(loaded(b), model(b))
    with pytest.raises(ValueError):
        E4(**CFG, hyper=65)


def test_cli_trains_and_exports_with_hyper(env):
    common = [
        '--arch',
        'e4',
        '--train',
        'train_0_1',
        '--tag',
        'ghyper',
        '--lmax',
        '32',
        '--d',
        '24',
        '--heads',
        '4',
        '--layers',
        '1',
        '--decoder_layers',
        '1',
        '--metrics',
        '1',
        '--nearest',
        '4',
        '--metric_bias',
        '--calibrated',
        '--aux',
        '1',
        '--budget',
        '500',
        '--score_budget',
        '500',
        '--cycles',
        '1',
        '--max_steps',
        '6',
        '--warmup',
        '2',
        '--ckpt_every',
        '100',
        '--eval_every',
        '100',
        '--workers',
        '1',
        '--device',
        'cpu',
        '--hyper',
        '4',
        '--score_test',
    ]
    done = train.main(common)
    assert not done['skipped_updates']
    model, cfg = train.load_model('ghyper', 'cpu')
    assert cfg['hyper'] == 4 and model.cfg['hyper'] == 4
    assert model.hyper_g1.weight.abs().sum() > 0
    pred = pl.read_parquet(C.art('e4_ghyper_val.parquet'))
    assert pred['score'].is_finite().all() and pred.select('feed_id', 'item_id').n_unique() == pred.height
    with pytest.raises(SystemExit):
        train.main(['--arch', 'jx', '--train', 'train_0_1', '--tag', 'bad', '--hyper', '4', '--device', 'cpu'])
