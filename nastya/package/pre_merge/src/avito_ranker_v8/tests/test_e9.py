import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import COUNTS, build as build_crosspop
from avito_ranker_v8.e4 import E4Store, click_vs_negatives
from avito_ranker_v8.e5 import N_RAW, FusionRanker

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
]
E9 = ['--complement', '1.0', '--content_deep', '0.5']


def test_complement_gradient_reaches_only_the_content_contour(env):
    build_crosspop(chunk=1)
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True)
    b = st.batch(np.arange(12), 'cpu')
    torch.manual_seed(4)
    net = FusionRanker(e4=E4_CFG, jx=JX_CFG)
    p = net.parts(b)
    v = b['c_valid']
    cm = click_vs_negatives(p['s_e'].detach().float() + p['s_j'].float(), b['tgt'], v)
    cm.backward()
    collab = [q.grad for q in net.collab.parameters()]
    content = [q.grad for q in net.content.parameters() if q.requires_grad]
    assert all(g is None or float(g.abs().sum()) == 0 for g in collab)
    assert sum(float(g.abs().sum()) for g in content if g is not None) > 0
    gate = (
        [q.grad for q in net.parameters() if q is not None and any(q is r for r in (net.gate_net or []).parameters())]
        if net.gate_net
        else []
    )
    assert all(g is None or float(g.abs().sum()) == 0 for g in gate)


def test_complement_is_a_residual_on_the_collab_score(env):
    s_e = torch.tensor([[8.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    s_j = torch.zeros(2, 4, requires_grad=True)
    tgt = torch.tensor([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
    v = torch.ones(2, 4, dtype=torch.bool)
    loss = click_vs_negatives(s_e + s_j, tgt, v)
    loss.backward()
    assert float(s_j.grad[0].abs().sum()) < 0.01 * float(s_j.grad[1].abs().sum())


@pytest.mark.parametrize(
    'bad',
    [
        ['--arch', 'e4', '--calibrated', '--crosspop', '--metrics', '2', '--metric_dim', '8', '--complement', '1'],
        ['--arch', 'e4', '--calibrated', '--crosspop', '--metrics', '2', '--metric_dim', '8', '--content_deep', '0.5'],
        COMMON[:2] + ['--calibrated', '--crosspop', '--metrics', '2', '--metric_dim', '8', '--complement', '-1'],
    ],
)
def test_cli_rejects_bad_flags(env, bad):
    with pytest.raises(SystemExit):
        train.main(['--train', 'train_0_1', '--device', 'cpu'] + [x for x in bad if x not in ('--train', 'train_0_1')])


def test_default_path_bit_for_bit_and_no_new_random_numbers(env):
    build_crosspop(chunk=1)
    train.main(COMMON + ['--tag', 'e9old', '--stop_at', '4'])
    train.main(COMMON + ['--tag', 'e9same', '--content_deep', '1.0', '--stop_at', '4'])
    train.main(COMMON + E9 + ['--tag', 'e9new', '--stop_at', '4'])
    old, same, new = (
        torch.load(C.art(f'ckpt_{t}.pt'), map_location='cpu', weights_only=False) for t in ('e9old', 'e9same', 'e9new')
    )
    for k in old['model']:
        torch.testing.assert_close(same['model'][k], old['model'][k], atol=0, rtol=0)
    assert torch.equal(new['torch_rng'], old['torch_rng'])
    differs = [k for k in old['model'] if not torch.equal(new['model'][k], old['model'][k])]
    assert any(k.startswith('content.') for k in differs)


def test_e9_trains_resumes_and_exports_three_members(env):
    build_crosspop(chunk=1)
    args = COMMON + E9 + ['--tag', 'e9t']
    assert train.main(args + ['--stop_at', '4']) == {'stopped_at': 4}
    done = train.main(args + ['--resume', '--score_test'])
    assert not done['skipped_updates'] and set(done['cycles']) == {'c1', 'c2'}
    for prefix in ('e5', 'e5c', 'e5j'):
        for split in ('val', 'test'):
            pred = pl.read_parquet(C.art(f'{prefix}_e9t_{split}.parquet'))
            assert pred['score'].is_finite().all() and pred.select('feed_id', 'item_id').n_unique() == pred.height
    net, cfg = train.load_model('e9t', 'cpu')
    assert isinstance(net, FusionRanker) and 'complement' not in cfg


def test_trainer_path_stopgrad_and_term_present(env):
    build_crosspop(chunk=1)
    one = [x for x in COMMON]
    one[one.index('--ckpt_every') + 1] = '1'
    train.main(one + ['--content_deep', '0.5', '--tag', 'e9z', '--lr', '0', '--stop_at', '1'])
    train.main(one + ['--content_deep', '0.5', '--tag', 'e9a', '--stop_at', '1'])
    train.main(one + E9 + ['--tag', 'e9b', '--stop_at', '1'])
    z, a, b = (
        torch.load(C.art(f'ckpt_{t}.pt'), map_location='cpu', weights_only=False)['model']
        for t in ('e9z', 'e9a', 'e9b')
    )

    def rel(prefix):
        ks = [k for k in a if k.startswith(prefix) and a[k].is_floating_point()]
        step = max(float((a[k] - z[k]).abs().max()) for k in ks)
        return max(float((a[k] - b[k]).abs().max()) for k in ks) / step

    assert rel('collab.') < 0.2 and rel('gate_net.') < 0.2
    assert rel('content.') > 0.5
