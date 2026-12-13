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


def _pair(dropout=0.0, **arm):
    cfg = {**CFG, 'dropout': dropout}
    torch.manual_seed(17)
    control = E4(**cfg).eval()
    torch.manual_seed(17)
    model = E4(**cfg, **arm).eval()
    return control, model


def _shared_equal(control, model):
    shared = control.state_dict()
    for key, value in shared.items():
        torch.testing.assert_close(value, model.state_dict()[key], atol=0, rtol=0)
    return {k for k in model.state_dict() if k not in shared}


def test_refiner_starts_exactly_as_the_control(env):
    b = E4Store(C.STORE / 'val', 32).batch(np.arange(8), 'cpu')
    control, model = _pair(refine_k=8)
    extra = _shared_equal(control, model)
    assert extra and all(k.startswith('refine.') for k in extra)
    s, o = model(b, return_aux=True)
    s0, o0 = control(b, return_aux=True)
    torch.testing.assert_close(s, s0, atol=0, rtol=0)
    torch.testing.assert_close(o, o0, atol=0, rtol=0)
    assert model.cfg['refine_k'] == 8 and 'refine_k' not in control.cfg


def test_refiner_changes_only_the_top_k(env):
    b = E4Store(C.STORE / 'val', 32).batch(np.arange(8), 'cpu')
    control, model = _pair(refine_k=4)
    with torch.no_grad():
        model.refine.out.weight.normal_(0, 1.0)
        model.refine.same_category.fill_(0.5)
        s, s0 = model(b), control(b)
    valid = b['c_valid']
    idx, vk = model.refine.select(s0, valid)
    top = torch.zeros_like(valid).scatter_(1, idx, vk)
    assert torch.equal(s[valid & ~top], s0[valid & ~top])
    assert not torch.allclose(s[top], s0[top])
    assert (s[~valid] <= -1e3).all()


def test_refiner_padding_and_permutation_invariance(env):
    st = E4Store(C.STORE / 'val', 32)
    _, model = _pair(refine_k=6)
    with torch.no_grad():
        model.refine.out.weight.normal_(0, 0.5)
        model.refine.same_category.fill_(0.3)
        torch.testing.assert_close(
            model(st.batch(np.array([0]), 'cpu'))[0],
            model(st.batch(np.arange(10), 'cpu'))[0, : st.M[0]],
            atol=2e-5,
            rtol=2e-5,
        )
        longer = st.batch(np.array([5]), 'cpu')
        perm = torch.arange(st.M[5] - 1, -1, -1)
        expected = model(longer)[:, perm]
        for field in ('c_valid', 'c_emb', 'c_has', 'c_cat', 'xc', 'pos', 'tgt'):
            if field in longer:
                longer[field] = longer[field][:, perm]
        longer.pop('pos', None)
        longer.pop('tgt', None)
        torch.testing.assert_close(expected, model(longer), atol=2e-5, rtol=2e-5)


def test_refiner_learns(env):
    b = E4Store(C.STORE / 'val', 32).batch(np.arange(8), 'cpu')
    _, model = _pair(refine_k=8)
    model.train()
    s = model(b)
    s[b['c_valid']].square().mean().backward()
    assert model.refine.out.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_ensemble_shares_weights_masks_cover_units_and_trains_members(env):
    b = E4Store(C.STORE / 'val', 32).batch(np.arange(8), 'cpu')
    control, model = _pair(ens_heads=4, ens_keep=0.6)
    extra = _shared_equal(control, model)
    assert extra == {'ens.m1', 'ens.m2'}
    for m in (model.ens.m1, model.ens.m2):
        assert m.shape[0] == 4 and (m > 0).any(0).all() and not torch.equal(m[0], m[1])
    s = model(b)
    assert torch.isfinite(s[b['c_valid']]).all() and (s[~b['c_valid']] <= -1e3).all()
    assert model._member_scores is None
    model.train()
    s = model(b)
    members = model._member_scores
    assert len(members) == 4
    torch.testing.assert_close(
        torch.stack(members).float().mean(0)[b['c_valid']], s.float()[b['c_valid']], atol=1e-5, rtol=1e-5
    )
    torch.stack([m[b['c_valid']].square().mean() for m in members]).mean().backward()
    assert model.mlp[3].weight.grad.abs().sum() > 0


def test_no_extra_random_numbers_while_training(env):
    b = E4Store(C.STORE / 'val', 32).batch(np.arange(8), 'cpu')
    for arm in (dict(refine_k=8), dict(ens_heads=3)):
        control, model = _pair(dropout=0.1, **arm)
        states = []
        for net in (control, model):
            net.train()
            torch.manual_seed(5)
            net(b, return_aux=True)
            states.append(torch.get_rng_state())
        assert torch.equal(states[0], states[1]), arm


def test_cfg_roundtrip_and_errors(env):
    b = E4Store(C.STORE / 'val', 32).batch(np.arange(8), 'cpu')
    _, model = _pair(refine_k=8, refine_layers=1, ens_heads=3)
    with torch.no_grad():
        model.refine.out.weight.normal_(0, 0.3)
    loaded = E4.from_cfg(model.cfg).eval()
    loaded.load_state_dict(model.state_dict())
    torch.testing.assert_close(loaded(b), model(b))
    with pytest.raises(ValueError):
        E4(**{**CFG, 'calibrated': False}, refine_k=8)
    both = E4(**CFG, ens_heads=3, hyper=4).eval()
    assert both.cfg['hyper'] == 4 and both.cfg['ens_heads'] == 3


def test_g1_gains_inside_members_start_as_the_plain_ensemble_and_learn(env):
    b = E4Store(C.STORE / 'val', 32).batch(np.arange(8), 'cpu')
    plain, both = _pair(ens_heads=3)[1], None
    torch.manual_seed(17)
    both = E4(**CFG, ens_heads=3, hyper=8).eval()
    for key, value in plain.state_dict().items():
        torch.testing.assert_close(value, both.state_dict()[key], atol=0, rtol=0)
    with torch.no_grad():
        torch.testing.assert_close(both(b), plain(b), atol=0, rtol=0)
    both.train()
    s = both(b)
    torch.stack([m[b['c_valid']].square().mean() for m in both._member_scores]).mean().backward()
    assert both.hyper_g1.weight.grad.abs().sum() > 0 and both.hyper_g2.weight.grad.abs().sum() > 0
    with torch.no_grad():
        both.hyper_g2.weight.normal_(0, 0.5)
        both.eval()
        assert not torch.allclose(both(b)[b['c_valid']], plain(b)[b['c_valid']])


@pytest.mark.parametrize('tag,extra', [('trefine', ['--refine_k', '8']), ('mens', ['--ens_heads', '3'])])
def test_cli_trains_and_exports(env, tag, extra):
    common = [
        '--arch',
        'e4',
        '--train',
        'train_0_1',
        '--tag',
        tag,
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
        '--pos_dropout',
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
        '--score_test',
    ] + extra
    done = train.main(common)
    assert not done['skipped_updates']
    model, cfg = train.load_model(tag, 'cpu')
    if tag == 'trefine':
        assert cfg['refine_k'] == 8 and model.refine.out.weight.abs().sum() > 0
    else:
        assert cfg['ens_heads'] == 3 and model.ens.m1.shape[0] == 3
    pred = pl.read_parquet(C.art(f'e4_{tag}_val.parquet'))
    assert pred['score'].is_finite().all() and pred.select('feed_id', 'item_id').n_unique() == pred.height
    with pytest.raises(SystemExit):
        train.main(['--arch', 'jx', '--train', 'train_0_1', '--tag', 'bad', '--refine_k', '8', '--device', 'cpu'])


from avito_ranker_v8.crosspop import COUNTS, build as build_crosspop
from avito_ranker_v8.e5 import N_RAW, FusionRanker

BASE5 = dict(
    d=24,
    heads=4,
    dropout=0,
    lmax=32,
    metrics=2,
    metric_dim=8,
    numeric_encoding=True,
    time_context=True,
    calibrated=True,
    aux=True,
    metric_bias=False,
)
E4_5 = dict(BASE5, arch='e4', n_x=N_RAW + len(COUNTS), layers=1, decoder_layers=1, cross_relations=True, nearest=0)
JX_5 = dict(BASE5, arch='jx', n_x=N_RAW, layers=2, nearest=0, relation_form='typed')


def _batch5(idx):
    build_crosspop(chunk=1)
    b = E4Store(C.STORE / 'val', 32, crosspop=True).batch(np.asarray(idx), 'cpu')
    b.pop('xc_alt', None)
    return b


def test_fusion_refiner_starts_as_the_plain_fusion_and_moves_only_the_top(env):
    b = _batch5(np.arange(8))
    torch.manual_seed(3)
    plain = FusionRanker(e4=E4_5, jx=JX_5, gate='router').eval()
    torch.manual_seed(3)
    full = FusionRanker(e4=E4_5, jx=JX_5, gate='router', refine_k=6).eval()
    extra = _shared_equal(plain, full)
    assert extra and all(k.startswith('refine.') for k in extra)
    with torch.no_grad():
        torch.testing.assert_close(full(b), plain(b), atol=0, rtol=0)
        full.refine.out.weight.normal_(0, 1.0)
        s, s0 = full(b), plain(b)
    valid = b['c_valid']
    idx, vk = full.refine.select(s0, valid)
    top = torch.zeros_like(valid).scatter_(1, idx, vk)
    assert torch.equal(s[valid & ~top], s0[valid & ~top]) and not torch.allclose(s[top], s0[top])
    assert full.refine.inp.in_features == 2 * 24 + 3 + 6
    loaded = FusionRanker.from_cfg(full.cfg).eval()
    loaded.load_state_dict(full.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(loaded(b), s)


def test_e7v2_assembly_trains_and_exports(env):
    build_crosspop(chunk=1)
    args = [
        '--arch',
        'e5',
        '--train',
        'train_0_1',
        '--train',
        'train_1_2',
        '--tag',
        'e7v2s',
        '--calibrated',
        '--crosspop',
        '--stats_drop',
        '0.3',
        '--numeric_encoding',
        '--time_context',
        '--metrics',
        '2',
        '--metric_dim',
        '8',
        '--cross_relations',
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
        '--jx_layers',
        '2',
        '--click_form',
        'vs_negatives',
        '--aux',
        '5',
        '--aux_form',
        'listsm',
        '--pos_dropout',
        '1',
        '--cdrop',
        '0.5',
        '--budget',
        '600',
        '--score_budget',
        '600',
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
        '--score_test',
        '--e5_gate',
        'router',
        '--refine_k',
        '8',
        '--ens_heads',
        '3',
    ]
    done = train.main(args)
    assert not done['skipped_updates']
    net, cfg = train.load_model('e7v2s', 'cpu')
    assert (
        cfg['refine_k'] == 8 and 'refine_k' not in cfg['e4'] and cfg['e4']['ens_heads'] == 3 and cfg['gate'] == 'router'
    )
    assert net.refine.out.weight.abs().sum() > 0 and net.collab.ens is not None and net.router_w is not None
    for prefix in ('e5', 'e5c', 'e5j'):
        pred = pl.read_parquet(C.art(f'{prefix}_e7v2s_val.parquet'))
        assert pred['score'].is_finite().all() and pred.select('feed_id', 'item_id').n_unique() == pred.height


def test_e7v3_assembly_with_g1_trains_and_exports(env):
    build_crosspop(chunk=1)
    args = [
        '--arch',
        'e5',
        '--train',
        'train_0_1',
        '--train',
        'train_1_2',
        '--tag',
        'e7v3s',
        '--calibrated',
        '--crosspop',
        '--stats_drop',
        '0.3',
        '--numeric_encoding',
        '--time_context',
        '--metrics',
        '2',
        '--metric_dim',
        '8',
        '--cross_relations',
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
        '--jx_layers',
        '2',
        '--click_form',
        'vs_negatives',
        '--aux',
        '5',
        '--aux_form',
        'listsm',
        '--pos_dropout',
        '1',
        '--cdrop',
        '0.5',
        '--budget',
        '600',
        '--score_budget',
        '600',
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
        '--score_test',
        '--e5_gate',
        'maturity',
        '--refine_k',
        '8',
        '--ens_heads',
        '3',
        '--hyper',
        '4',
    ]
    done = train.main(args)
    assert not done['skipped_updates']
    net, cfg = train.load_model('e7v3s', 'cpu')
    assert (
        cfg['refine_k'] == 8
        and 'refine_k' not in cfg['e4']
        and cfg['e4']['ens_heads'] == 3
        and cfg['e4']['hyper'] == 4
        and cfg['gate'] == 'maturity'
    )
    assert (
        net.refine.out.weight.abs().sum() > 0
        and net.collab.ens is not None
        and net.collab.hyper_g1.weight.abs().sum() > 0
    )
    for prefix in ('e5', 'e5c', 'e5j'):
        pred = pl.read_parquet(C.art(f'{prefix}_e7v3s_val.parquet'))
        assert pred['score'].is_finite().all() and pred.select('feed_id', 'item_id').n_unique() == pred.height
