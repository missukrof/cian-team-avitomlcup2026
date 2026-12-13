import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import COUNTS, build as build_crosspop
from avito_ranker_v8.e4 import E4Store
from avito_ranker_v8.e5 import N_RAW, Contour, FusionRanker

BASE = dict(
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
E4_CFG = dict(BASE, arch='e4', n_x=N_RAW + len(COUNTS), layers=1, decoder_layers=1, cross_relations=True, nearest=0)
JX_CFG = dict(BASE, arch='jx', n_x=N_RAW, layers=2, nearest=0, relation_form='typed')


def store(env):
    build_crosspop(chunk=1)
    return E4Store(C.STORE / 'val', 32, crosspop=True)


def model(gate='maturity', seed=3):
    torch.manual_seed(seed)
    return FusionRanker(e4=E4_CFG, jx=JX_CFG, gate=gate).eval()


def batch(st, idx):
    b = st.batch(np.asarray(idx), 'cpu')
    b.pop('xc_alt', None)
    return b


def test_scores_ignore_batch_padding_and_candidate_order(env):
    st = store(env)
    net = model()
    with torch.no_grad():
        net.gate_net[2].weight.normal_(0, 0.5)
        whole = net(batch(st, np.arange(10)))
        for i in (0, 1, 5):
            alone = net(batch(st, [i]))
            torch.testing.assert_close(alone[0], whole[i, : st.M[i]], atol=3e-5, rtol=3e-5)
        one = batch(st, [5])
        perm = torch.arange(st.M[5] - 1, -1, -1)
        expected = net(one)[:, perm]
        for field in ('c_valid', 'c_emb', 'c_has', 'c_cat', 'xc', 'pos', 'tgt'):
            one[field] = one[field][:, perm]
        torch.testing.assert_close(net(one), expected, atol=3e-5, rtol=3e-5)


def test_content_contour_never_reads_pop6_and_gate_starts_at_half(env):
    st = store(env)
    b = batch(st, np.arange(8))
    assert b['xc'].shape[-1] == N_RAW + len(COUNTS) and float(b['xc'][..., N_RAW:].abs().sum()) > 0
    for gate in ('maturity', 'fixed'):
        net = model(gate)
        with torch.no_grad():
            p = net.parts(b)
            v = b['c_valid']
            torch.testing.assert_close(p['gate'][v], torch.full_like(p['gate'][v], 0.5))
            torch.testing.assert_close(
                p['score'][v], 0.5 * (p['s_e'].float() + p['s_j'].float())[v], atol=1e-5, rtol=1e-5
            )
            shifted = dict(b, xc=torch.cat([b['xc'][..., :N_RAW], b['xc'][..., N_RAW:] + 1.0], dim=-1))
            q = net.parts(shifted)
            torch.testing.assert_close(q['s_j'], p['s_j'])
            assert not torch.allclose(q['s_e'][v], p['s_e'][v])


def test_maturity_gate_reads_pop6_and_age_inputs(env):
    st = store(env)
    b = batch(st, np.arange(6))
    net = model()
    m = net.maturity(b)
    assert m.shape[-1] == net.n_gate == len(COUNTS) + 4
    cold = (b['xc'][..., N_RAW:].abs().sum(-1) == 0) & b['c_valid']
    assert torch.equal(m[..., len(COUNTS)][b['c_valid']] == 1, cold[b['c_valid']])
    assert float(m[~b['c_valid']].abs().sum()) == 0
    aged = FusionRanker(e4={**E4_CFG, 'pop_age': True}, jx=JX_CFG, pop_age=True)
    assert aged.n_gate == len(COUNTS) + 6
    b2 = dict(b, pop_age=torch.full((b['xc'].shape[0],), 7.0), pop_cover=torch.full((b['xc'].shape[0],), 10.0))
    m2 = aged.maturity(b2)
    torch.testing.assert_close(m2[..., -2][b['c_valid']], torch.full_like(m2[..., -2][b['c_valid']], 0.7))
    with pytest.raises(ValueError):
        FusionRanker(e4={**E4_CFG, 'n_x': N_RAW}, jx=JX_CFG)
    with pytest.raises(ValueError):
        FusionRanker(e4=E4_CFG, jx={**JX_CFG, 'n_x': N_RAW + len(COUNTS)})


def test_gradients_reach_both_contours_gate_and_order_heads(env):
    st = store(env)
    b = batch(st, np.arange(10))
    net = model().train()
    p = net.parts(b)
    v = b['c_valid']
    target = b['tgt'].float()
    loss = sum(((p[k].float() - target) ** 2)[v].mean() for k in ('score', 's_e', 's_j'))
    loss = loss + p['order_e'][v].square().mean() + p['order_j'][v].square().mean()
    loss.backward()
    assert all(p_.grad is None or torch.isfinite(p_.grad).all() for p_ in net.parameters())
    assert net.gate_net[2].weight.grad.abs().sum() > 0
    for part in (net.collab, net.content):
        assert sum(float(q.grad.abs().sum()) for q in part.parameters() if q.grad is not None) > 0
        assert all(q.grad is not None for q in part.aux_out.parameters())


def test_config_roundtrip_and_contour_views(env):
    st = store(env)
    b = batch(st, np.arange(5))
    net = model()
    loaded = FusionRanker.from_cfg(net.cfg)
    loaded.load_state_dict(net.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(loaded(b), net(b))
        p = net.parts(b)
        torch.testing.assert_close(Contour(net, 'collab')(b), p['s_e'])
        torch.testing.assert_close(Contour(net, 'content')(b), p['s_j'])
    with pytest.raises(ValueError):
        Contour(net, 'both')


COMMON = [
    '--arch',
    'e5',
    '--train',
    'train_0_1',
    '--train',
    'train_1_2',
    '--tag',
    'e5s',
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
    '2',
    '--continuous_lr',
    '--max_steps',
    '8',
    '--warmup',
    '2',
    '--ckpt_every',
    '4',
    '--eval_every',
    '100',
    '--workers',
    '1',
    '--device',
    'cpu',
    '--official_eval',
]


@pytest.mark.parametrize('gate', ['maturity', 'fixed'])
def test_training_resume_and_three_member_files(env, gate):
    build_crosspop(chunk=1)
    args = COMMON + ['--e5_gate', gate, '--tag', f'e5{gate[0]}']
    tag = f'e5{gate[0]}'
    assert train.main(args + ['--stop_at', '4']) == {'stopped_at': 4}
    done = train.main(args + ['--resume', '--score_test'])
    assert not done['skipped_updates'] and set(done['cycles']) == {'c1', 'c2'} and 'all' in done
    assert {'ema_collab', 'ema_content'} <= set(done['cycles']['c2'])
    net, cfg = train.load_model(tag, 'cpu')
    assert isinstance(net, FusionRanker) and cfg['arch'] == 'e5' and cfg['gate'] == gate and cfg['jx']['n_x'] == N_RAW
    files = {}
    for prefix in ('e5', 'e5c', 'e5j'):
        for split in ('val', 'test'):
            pred = pl.read_parquet(C.art(f'{prefix}_{tag}_{split}.parquet'))
            assert pred['score'].is_finite().all() and pred.select('feed_id', 'item_id').n_unique() == pred.height
            files[prefix, split] = pred
    fused, ce, cj = (files[p, 'val']['score'].to_numpy() for p in ('e5', 'e5c', 'e5j'))
    if gate == 'fixed':
        g = float(torch.sigmoid(net.gate_bias.detach()))
        np.testing.assert_allclose(fused, g * ce + (1 - g) * cj, atol=2e-5)
    train.main(['--predict_e4', tag, '--device', 'cpu', '--workers', '1', '--score_budget', '600'])
    again = pl.read_parquet(C.art(f'e5_{tag}_val.parquet'))
    np.testing.assert_allclose(again['score'].to_numpy(), files['e5', 'val']['score'].to_numpy(), atol=1e-6)


@pytest.mark.parametrize(
    'bad',
    [
        ['--calibrated', '--metrics', '2', '--metric_dim', '8'],
        ['--calibrated', '--crosspop', '--stats', '--metrics', '2', '--metric_dim', '8'],
        ['--calibrated', '--crosspop', '--metrics', '2', '--metric_dim', '8', '--nearest', '4'],
        ['--crosspop', '--metrics', '2', '--metric_dim', '8'],
    ],
)
def test_cli_rejects_incompatible_e5_flags(env, bad):
    with pytest.raises(SystemExit):
        train.main(['--arch', 'e5', '--train', 'train_0_1', '--device', 'cpu'] + bad)


def test_feature_mixer_permutes_tokens_and_is_per_candidate():
    from avito_ranker_v8.e4 import FeatureMixer

    torch.manual_seed(0)
    fm = FeatureMixer(n_in=37, d=16, tokens=4, dt=8).eval()
    h = torch.randn(3, 5, 4, 8)
    once = fm.mix(h)
    assert not torch.equal(once, h)
    torch.testing.assert_close(fm.mix(once), h)
    torch.testing.assert_close(once[..., 1, :2], h[..., 0, 2:4])
    x = torch.randn(2, 6, 37)
    y = fm(x)
    assert y.shape == (2, 6, 16)
    x2 = x.clone()
    x2[0, 3] += 5.0
    y2 = fm(x2)
    assert not torch.allclose(y2[0, 3], y[0, 3])
    mask = torch.ones(2, 6, dtype=torch.bool)
    mask[0, 3] = False
    torch.testing.assert_close(y2[mask], y[mask])
    with pytest.raises(ValueError):
        FeatureMixer(n_in=10, d=8, tokens=3, dt=8)


def test_mixer_arm_keeps_every_other_initial_weight():
    torch.manual_seed(5)
    plain = FusionRanker(e4=E4_CFG, jx=JX_CFG)
    torch.manual_seed(5)
    mixed = FusionRanker(e4={**E4_CFG, 'feature_mixer': 4}, jx={**JX_CFG, 'feature_mixer': 4})
    a, b = plain.state_dict(), mixed.state_dict()
    shared = [k for k in a if '.f_mlp.' not in k]
    assert shared and all(k in b and torch.equal(a[k], b[k]) for k in shared)
    assert any('.f_mlp.w1' in k for k in b)


def test_stage2_scaled_e5_with_mixer_trains_and_exports(env):
    build_crosspop(chunk=1)
    tag = 'e5big'
    args = [a for a in COMMON]
    for flag, value in (
        ('--tag', tag),
        ('--d', '32'),
        ('--heads', '4'),
        ('--layers', '2'),
        ('--decoder_layers', '2'),
        ('--jx_layers', '3'),
        ('--cycles', '3'),
    ):
        args[args.index(flag) + 1] = value
    done = train.main(args + ['--feature_mixer', '8', '--score_test'])
    assert not done['skipped_updates'] and set(done['cycles']) == {'c1', 'c2', 'c3'}
    net, cfg = train.load_model(tag, 'cpu')
    assert cfg['e4']['feature_mixer'] == 8 and cfg['jx']['feature_mixer'] == 8
    assert type(net.collab.f_mlp).__name__ == 'FeatureMixer' and type(net.content.f_mlp).__name__ == 'FeatureMixer'
    for prefix in ('e5', 'e5c', 'e5j'):
        assert pl.read_parquet(C.art(f'{prefix}_{tag}_val.parquet'))['score'].is_finite().all()
