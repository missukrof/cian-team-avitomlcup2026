import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import COUNTS, build as build_crosspop
from avito_ranker_v8.e4 import E4, E4Store, click_vs_negatives
from avito_ranker_v8.e5 import FusionRanker
from avito_ranker_v8.e7 import (
    N_ROUTER,
    REGIMES,
    GroupDRO,
    click_per_feed,
    ndcg_lambda_loss,
    regime_groups,
    router_features,
)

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


def _batch(n=8):
    st = E4Store(C.STORE / 'val', 32)
    return st, st.batch(np.arange(n), 'cpu')


def test_intents_start_as_control_up_to_a_feed_constant(env):
    st, b = _batch()
    torch.manual_seed(17)
    control = E4(**CFG).eval()
    torch.manual_seed(17)
    model = E4(**CFG, intents=4).eval()
    shared = control.state_dict()
    for key, value in shared.items():
        torch.testing.assert_close(value, model.state_dict()[key], atol=0, rtol=0)
    assert {k for k in model.state_dict() if k not in shared} == {
        'intents.score.weight',
        'intents.score.bias',
        'intents.prior.weight',
        'intents.prior.bias',
    }
    with torch.no_grad():
        s, order = model(b, return_aux=True)
        s0, order0 = control(b, return_aux=True)
    v = b['c_valid']
    shift = (s - s0).masked_fill(~v, 0).sum(1) / v.sum(1)
    torch.testing.assert_close((s - s0)[v], shift[:, None].expand_as(s)[v], atol=2e-5, rtol=0)
    torch.testing.assert_close(order, order0, atol=0, rtol=0)
    tgt = b['tgt']
    torch.testing.assert_close(click_vs_negatives(s, tgt, v), click_vs_negatives(s0, tgt, v), atol=2e-5, rtol=0)
    assert model.cfg['intents'] == 4 and 'intents' not in control.cfg
    with pytest.raises(ValueError):
        E4(**{**CFG, 'calibrated': False}, intents=4)


def test_intents_learn_per_user_and_ignore_padding(env):
    st, b = _batch()
    torch.manual_seed(3)
    model = E4(**CFG, intents=4).eval()
    s = model(b)
    v = b['c_valid']
    s[v].square().mean().backward()
    assert model.intents.score.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.intents.score.weight.normal_(0, 0.5)
        model.intents.prior.weight.normal_(0, 0.5)
        whole = model(b)
        for i in (0, 3):
            alone = model(st.batch(np.array([i]), 'cpu'))
            torch.testing.assert_close(alone[0], whole[i, : st.M[i]], atol=3e-5, rtol=3e-5)
        pi = model.intents.weights(torch.randn(5, CFG['d']))
        assert pi.shape == (5, 4) and not torch.allclose(pi[0], pi[1])
        log_mass = torch.logsumexp(whole.masked_fill(~v, -torch.inf), dim=1)
        torch.testing.assert_close(log_mass, torch.zeros_like(log_mass), atol=1e-4, rtol=0)


def test_click_per_feed_is_the_click_loss():
    torch.manual_seed(0)
    s = torch.randn(4, 7)
    v = torch.ones(4, 7, dtype=torch.bool)
    v[1, 5:] = False
    t = torch.zeros(4, 7)
    t[0, 2] = 1
    t[1, 0] = 1
    t[1, 4] = 1
    t[3, :] = 1
    per = click_per_feed(s, t, v)
    torch.testing.assert_close(per.mean(), click_vs_negatives(s, t, v))
    assert float(per[2]) == 0 and float(per[3]) == 0


def test_ndcg_lambda_loss_by_hand_and_direction():
    s = torch.tensor([[3.0, 2.0, 1.0, -5.0]], requires_grad=True)
    t = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    v = torch.tensor([[True, True, True, False]])
    loss = ndcg_lambda_loss(s, t, v)
    d = 1 / np.log2(np.arange(1, 4) + 1)
    w = np.array([abs(d[1] - d[0]), abs(d[1] - d[2])])
    w = w / w.sum()
    want = w[0] * np.log1p(np.exp(3 - 2)) + w[1] * np.log1p(np.exp(1 - 2))
    assert abs(float(loss.detach()) - want) < 1e-6
    loss.backward()
    assert s.grad[0, 1] < 0 and s.grad[0, 0] > 0 and s.grad[0, 3] == 0
    padded = ndcg_lambda_loss(
        torch.tensor([[3.0, 2.0, 1.0, 99.0, 99.0]]),
        torch.tensor([[0.0, 1.0, 0.0, 0.0, 1.0]]),
        torch.tensor([[True, True, True, False, False]]),
    )
    assert abs(float(padded) - want) < 1e-6
    none = ndcg_lambda_loss(
        torch.zeros(2, 3, requires_grad=True), torch.zeros(2, 3), torch.ones(2, 3, dtype=torch.bool)
    )
    assert float(none) == 0.0


def test_regime_groups_first_match():
    B, M, L = 6, 130, 4
    valid = torch.zeros(B, M, dtype=torch.bool)
    for i, m in enumerate([10, 10, 10, 130, 60, 10]):
        valid[i, :m] = True
    target = torch.zeros(B, M)
    target[:, 0] = 1
    c_cat = torch.full((B, M), 5)
    c_cat[1, 0] = 9
    h_cat = torch.full((B, L), 5)
    h_valid = torch.ones(B, L, dtype=torch.bool)
    h_valid[0] = False
    pop = torch.ones(B, M, len(COUNTS))
    pop[2, 0] = 0
    g = regime_groups(valid, target, c_cat, h_cat, h_valid, pop)
    assert [REGIMES[k] for k in g.tolist()] == [
        'no_history',
        'new_category_click',
        'cold_click',
        'long_feed',
        'mid_feed',
        'short_feed',
    ]
    h_cat0 = h_cat.clone()
    h_cat0[1] = 0
    c_cat0 = c_cat.clone()
    c_cat0[1, 0] = 0
    h_valid0 = h_valid.clone()
    h_valid0[1, 1:] = False
    assert regime_groups(valid, target, c_cat0, h_cat0, h_valid0, pop)[1] == 5
    h_cat1 = h_cat.clone()
    h_cat1[1, 1:] = 0
    assert regime_groups(valid, target, c_cat0, h_cat1, h_valid0, pop)[1] == 1


def test_group_dro_weights_state_and_normalisation():
    dro = GroupDRO(alpha=0.5, tau=1.0, beta=0.5)
    group = torch.tensor([0, 1, 1, 5, 5, 5])
    torch.testing.assert_close(dro.weights(group), torch.ones(6))
    valid = torch.ones(6, 11, dtype=torch.bool)
    target = torch.zeros(6, 11)
    target[:, 0] = 1
    loss = torch.tensor([1.0, 3.0, 3.0, 0.5, 0.5, 0.5])
    dro.update(group, loss, valid, target)
    w = dro.weights(group)
    assert abs(float(w.mean()) - 1) < 1e-6 and w[1] > w[0] > w[3]
    q = dro.q()
    assert abs(float(q.sum()) - 1) < 1e-9 and q[2] == q[3]
    again = GroupDRO(alpha=0.5, tau=1.0, beta=0.5)
    again.load(dro.state())
    torch.testing.assert_close(again.weights(group), w)
    long_valid = torch.ones(6, 101, dtype=torch.bool)
    long_target = torch.zeros(6, 101)
    long_target[:, 0] = 1
    flat = GroupDRO(alpha=1.0)
    flat.update(
        torch.tensor([3, 3, 3, 5, 5, 5]),
        torch.cat([torch.full((3,), float(np.log(101))), torch.full((3,), float(np.log(11)))]),
        torch.cat([long_valid[:3], torch.nn.functional.pad(valid[:3], (0, 90))]),
        torch.cat([long_target[:3], torch.nn.functional.pad(target[:3], (0, 90))]),
    )
    assert abs(float(flat.q()[3] - flat.q()[5])) < 1e-9
    with pytest.raises(ValueError):
        GroupDRO(alpha=0)


E4_CFG = dict(CFG, metrics=2, arch='e4', n_x=5 + len(COUNTS), nearest=0, metric_bias=False)
JX_CFG = dict(CFG, metrics=2, arch='jx', n_x=5, layers=2, nearest=0, relation_form='typed', metric_bias=False)


def test_router_starts_as_the_maturity_gate(env):
    build_crosspop(chunk=1)
    st = E4Store(C.STORE / 'val', 32, crosspop=True)
    b = st.batch(np.arange(8), 'cpu')
    b.pop('xc_alt', None)
    torch.manual_seed(26)
    gate = FusionRanker(e4=E4_CFG, jx=JX_CFG, gate='maturity').eval()
    torch.manual_seed(26)
    router = FusionRanker(e4=E4_CFG, jx=JX_CFG, gate='router').eval()
    shared = gate.state_dict()
    for key, value in shared.items():
        torch.testing.assert_close(value, router.state_dict()[key], atol=0, rtol=0)
    assert set(router.state_dict()) - set(shared) == {'router_w'}
    with torch.no_grad():
        gate.gate_net[2].weight.normal_(0, 0.5)
        router.gate_net[2].weight.copy_(gate.gate_net[2].weight)
        p, q = gate.parts(b), router.parts(b)
        torch.testing.assert_close(q['gate'], p['gate'], atol=0, rtol=0)
        router.router_w.normal_(0, 0.5)
        r = router.parts(b)
    v = b['c_valid']
    assert not torch.allclose(r['gate'][v], p['gate'][v])
    f = router_features(p['s_e'], p['s_j'], v)
    assert f.shape[-1] == N_ROUTER and float(f[~v].abs().sum()) == 0
    top = p['s_e'].masked_fill(~v, -1e9).argmax(1)
    torch.testing.assert_close(f[torch.arange(8), top, 3], torch.ones(8))
    cfg = {**router.cfg}
    assert FusionRanker.from_cfg(cfg).router_w is not None


E7_ARGS = [
    '--arch',
    'e4',
    '--train',
    'train_0_1',
    '--train',
    'train_1_2',
    '--calibrated',
    '--crosspop',
    '--stats_drop',
    '0.3',
    '--cdrop',
    '0.5',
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
    '--click_form',
    'vs_negatives',
    '--aux',
    '5',
    '--aux_form',
    'listsm',
    '--pos_dropout',
    '1',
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
MODULES = ['--intents', '4', '--dro', '0.5', '--ndcg_loss', '0.5']


def test_cli_modules_train_resume_identically_and_export(env):
    build_crosspop(chunk=1)
    straight = train.main(E7_ARGS + MODULES + ['--tag', 'e7a'])
    assert not straight['skipped_updates']
    assert train.main(E7_ARGS + MODULES + ['--tag', 'e7b', '--stop_at', '4']) == {'stopped_at': 4}
    resumed = train.main(E7_ARGS + MODULES + ['--tag', 'e7b', '--resume', '--score_test'])
    a, _ = train.load_model('e7a', 'cpu')
    b, cfg = train.load_model('e7b', 'cpu')
    for key, value in a.state_dict().items():
        torch.testing.assert_close(value, b.state_dict()[key], atol=1e-6, rtol=1e-5)
    assert cfg['intents'] == 4 and b.intents is not None and b.intents.score.weight.abs().sum() > 0
    assert resumed['cycles']['c2']['ema'] == straight['cycles']['c2']['ema']
    pred = pl.read_parquet(C.art('e4_e7b_val.parquet'))
    assert pred['score'].is_finite().all() and pred.select('feed_id', 'item_id').n_unique() == pred.height


def test_cli_each_module_alone_and_router_e5(env):
    build_crosspop(chunk=1)
    for extra, tag in ((['--dro', '0.5'], 'e7d'), (['--ndcg_loss', '0.5'], 'e7o')):
        done = train.main(E7_ARGS + extra + ['--tag', tag, '--max_steps', '4', '--cycles', '1'])
        assert not done['skipped_updates']
    e5 = [x for x in E7_ARGS]
    e5[e5.index('e4')] = 'e5'
    done = train.main(
        e5
        + [
            '--jx_layers',
            '2',
            '--e5_gate',
            'router',
            '--tag',
            'e7r',
            '--max_steps',
            '4',
            '--cycles',
            '1',
            '--score_test',
        ]
    )
    assert not done['skipped_updates']
    net, cfg = train.load_model('e7r', 'cpu')
    assert cfg['gate'] == 'router' and net.router_w is not None
    for prefix in ('e5', 'e5c', 'e5j'):
        assert pl.read_parquet(C.art(f'{prefix}_e7r_val.parquet'))['score'].is_finite().all()


@pytest.mark.parametrize(
    'bad',
    [
        ['--arch', 'jx', '--intents', '4'],
        ['--arch', 'e4', '--intents', '4'],
        ['--arch', 'e4', '--calibrated', '--intents', '1'],
        ['--arch', 'e4', '--calibrated', '--dro', '0.5'],
        ['--arch', 'e4', '--calibrated', '--crosspop', '--click_form', 'vs_negatives', '--dro', '1.5'],
        ['--arch', 'e4', '--calibrated', '--ndcg_loss', '0.5'],
        ['--arch', 'e4', '--calibrated', '--click_form', 'vs_negatives', '--ndcg_loss', '-1'],
    ],
)
def test_cli_rejects_bad_module_flags(env, bad):
    with pytest.raises(SystemExit):
        train.main(['--train', 'train_0_1', '--device', 'cpu', '--metrics', '2', '--metric_dim', '8'] + bad)


def test_cli_e5_with_every_module_trains_and_exports(env):
    build_crosspop(chunk=1)
    e5 = [x for x in E7_ARGS]
    e5[e5.index('e4')] = 'e5'
    done = train.main(
        e5
        + MODULES
        + [
            '--jx_layers',
            '2',
            '--e5_gate',
            'router',
            '--tag',
            'e7all',
            '--max_steps',
            '4',
            '--cycles',
            '1',
            '--score_test',
        ]
    )
    assert not done['skipped_updates']
    net, cfg = train.load_model('e7all', 'cpu')
    assert cfg['e4']['intents'] == 4 and net.collab.intents is not None and net.router_w is not None
    for prefix in ('e5', 'e5c', 'e5j'):
        assert pl.read_parquet(C.art(f'{prefix}_e7all_val.parquet'))['score'].is_finite().all()
