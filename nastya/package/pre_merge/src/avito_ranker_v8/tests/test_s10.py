import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import COUNTS, build as build_crosspop
from avito_ranker_v8.e4 import E4Store
from avito_ranker_v8.e5 import N_RAW, Contour, FusionRanker
from avito_ranker_v8.s10 import privileged_kd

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


@pytest.fixture(scope='module')
def st(env):
    build_crosspop(chunk=1)
    return E4Store(C.STORE / 'val', 32, crosspop=True)


def _batch(st, idx):
    b = st.batch(np.asarray(idx), 'cpu')
    b.pop('xc_alt', None)
    return b


def _net(content_hyper=0, seed=3):
    torch.manual_seed(seed)
    jx = dict(JX_CFG, **({'hyper': content_hyper} if content_hyper else {}))
    return FusionRanker(e4=E4_CFG, jx=jx).eval()


def test_content_gains_start_paired_with_the_control(st):
    b = _batch(st, np.arange(8))
    control, arm = _net(), _net(16)
    for key, value in control.state_dict().items():
        torch.testing.assert_close(value, arm.state_dict()[key], atol=0, rtol=0)
    extra = {k for k in arm.state_dict() if k not in control.state_dict()}
    assert extra and all(k.startswith('content.hyper_') for k in extra)
    with torch.no_grad():
        p, p0 = arm.parts(b), control.parts(b)
    for k in ('score', 's_e', 's_j'):
        torch.testing.assert_close(p[k], p0[k], atol=0, rtol=0)
    assert FusionRanker.from_cfg(arm.cfg).content.cfg['hyper'] == 16


def test_content_gains_depend_on_the_user_and_keep_batch_invariance(st):
    arm = _net(8)
    with torch.no_grad():
        for layer in (arm.content.hyper_g1, arm.content.hyper_g2):
            layer.weight.normal_(0, 0.5)
        whole = Contour(arm, 'content')(_batch(st, np.arange(10)))
        for i in (0, 4):
            alone = Contour(arm, 'content')(_batch(st, [i]))
            torch.testing.assert_close(alone[0], whole[i, : st.M[i]], atol=3e-5, rtol=3e-5)
        b = _batch(st, np.arange(6))
        with_gains = Contour(arm, 'content')(b)
        for layer in (arm.content.hyper_g1, arm.content.hyper_g2):
            layer.weight.zero_()
        assert (with_gains - Contour(arm, 'content')(b))[b['c_valid']].abs().max() > 1e-4


def test_content_contour_still_reads_no_pop6(st):
    arm = _net(8)
    b = _batch(st, np.arange(6))
    b2 = dict(b)
    b2['xc'] = b['xc'].clone()
    b2['xc'][..., N_RAW:] = torch.rand_like(b2['xc'][..., N_RAW:]) * 5
    with torch.no_grad():
        torch.testing.assert_close(Contour(arm, 'content')(b), Contour(arm, 'content')(b2), atol=0, rtol=0)


def test_privileged_kd_values_mask_and_gradient():
    valid = torch.tensor([[True, True, True, False], [True, False, False, False]])
    t = torch.tensor([[2.0, 0.0, -1.0, 9.0], [1.0, 0, 0, 0]], requires_grad=True)
    s = torch.tensor([[0.0, 0.0, 0.0, -9.0], [3.0, 0, 0, 0]], requires_grad=True)
    loss = privileged_kd(t, s, valid)
    p = torch.softmax(torch.tensor([2.0, 0.0, -1.0]), 0)
    want = float((p * (p.log() - torch.log_softmax(torch.zeros(3), 0))).sum())
    assert abs(float(loss) - want) < 1e-6
    loss.backward()
    assert t.grad is None or float(t.grad.abs().sum()) == 0
    assert float(s.grad[0, :3].abs().sum()) > 0 and float(s.grad[0, 3]) == 0 and float(s.grad[1].abs().sum()) == 0
    same = privileged_kd(s.detach(), s.detach().clone(), valid)
    assert abs(float(same)) < 1e-7


COMMON = [
    '--arch',
    'e5',
    '--train',
    'train_0_1',
    '--train',
    'train_1_2',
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
    '--hyper',
    '4',
]


def test_trainer_resume_export_and_predict(st):
    args = COMMON + ['--tag', 's10t', '--content_hyper', '4', '--pi_kd', '0.5']
    assert train.main(args + ['--stop_at', '4']) == {'stopped_at': 4}
    done = train.main(args + ['--resume', '--score_test'])
    assert not done['skipped_updates']
    net, cfg = train.load_model('s10t', 'cpu')
    assert cfg['jx']['hyper'] == 4 and cfg['e4']['hyper'] == 4 and net.content.cfg['hyper'] == 4
    first = pl.read_parquet(C.art('e5j_s10t_val.parquet'))
    assert first['score'].is_finite().all() and C.art('e5j_s10t_test.parquet').exists()
    train.main(['--predict_e4', 's10t', '--device', 'cpu', '--workers', '1', '--score_budget', '600'])
    np.testing.assert_allclose(
        pl.read_parquet(C.art('e5j_s10t_val.parquet'))['score'].to_numpy(), first['score'].to_numpy(), atol=1e-6
    )


def test_privileged_term_moves_only_through_the_content_contour(st):
    base = COMMON + ['--content_hyper', '4']
    train.main(base + ['--tag', 's10a', '--pi_kd', '0.5'])
    train.main(base + ['--tag', 's10b'])
    a, _ = train.load_model('s10a', 'cpu')
    b, _ = train.load_model('s10b', 'cpu')
    flat = lambda m: torch.cat([p.detach().flatten() for p in m.parameters()])
    assert (flat(a.content) - flat(b.content)).abs().max() > 1e-5


@pytest.mark.parametrize('extra', [['--arch', 'e4', '--pi_kd', '0.5'], ['--content_hyper', '99'], ['--pi_kd', '-1']])
def test_trainer_rejects_bad_combinations(st, extra):
    args = COMMON + ['--tag', 'bad']
    if extra[0] == '--arch':
        args[args.index('--arch') + 1] = extra[1]
        extra = extra[2:]
    with pytest.raises(SystemExit):
        train.main(args + extra)
