import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import COUNTS, build as build_crosspop
from avito_ranker_v8.e4 import E4Store, click_vs_negatives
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
WIDE = dict(JX_CFG, d=48, heads=4)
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
SF = [
    '--jx_d',
    '48',
    '--accum',
    '2',
    '--refine_k',
    '8',
    '--refine_layers',
    '1',
    '--content_hyper',
    '4',
    '--pi_kd',
    '0.5',
    '--complement',
    '1.0',
    '--content_deep',
    '0.5',
    '--content_sibling',
    '--content_intents',
    '4',
]


@pytest.fixture(scope='module')
def st(env):
    build_crosspop(chunk=1)
    return E4Store(C.STORE / 'train_0_1', 32, crosspop=True)


def test_split_batch_partitions_the_feeds(st):
    b = st.batch(np.arange(13), 'cpu')
    chunks = train.split_batch(b, 3)
    assert [round(w * 13) for w, _ in chunks] == [5, 4, 4] and abs(sum(w for w, _ in chunks) - 1) < 1e-12
    for key, value in b.items():
        if torch.is_tensor(value) and value.dim() >= 1:
            torch.testing.assert_close(torch.cat([sub[key] for _, sub in chunks]), value, atol=0, rtol=0)
    assert len(train.split_batch(b, 50)) == 13
    bad = dict(b, table=torch.zeros(7, 3))
    with pytest.raises(ValueError, match='not per feed'):
        train.split_batch(bad, 2)


def _losses(net, b):
    p = net.parts(b)
    v, y = b['c_valid'], b['tgt']
    return (
        click_vs_negatives(p['score'], y, v)
        + click_vs_negatives(p['s_e'].float(), y, v)
        + click_vs_negatives(p['s_j'].float(), y, v)
        + click_vs_negatives(p['s_e'].detach().float() + p['s_j'].float(), y, v)
    )


@pytest.mark.parametrize('jx', [JX_CFG, WIDE])
def test_accumulated_gradient_equals_whole_batch(st, jx):
    b = st.batch(np.arange(16), 'cpu')
    torch.manual_seed(3)
    net = FusionRanker(e4=E4_CFG, jx=jx, refine_k=8, refine_layers=1).train()
    _losses(net, b).backward()
    whole = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}
    net.zero_grad(set_to_none=True)
    for w, sub in train.split_batch(b, 3):
        (_losses(net, sub) * w).backward()
    assert whole
    for k, g in whole.items():
        torch.testing.assert_close(net.get_parameter(k).grad, g, atol=2e-6, rtol=1e-4)


def test_wider_content_contour_keeps_the_e5_guarantees(st):
    torch.manual_seed(5)
    net = FusionRanker(e4=E4_CFG, jx=WIDE, refine_k=8, refine_layers=1).eval()
    assert net.content.d == 48 and net.collab.d == 24 and net.refine.inp.in_features == 24 + 48 + 3 + net.refine.n_extra
    cfg = FusionRanker.from_cfg(net.cfg).cfg
    assert cfg['jx']['d'] == 48 and cfg['e4']['d'] == 24
    with torch.no_grad():
        b = st.batch(np.arange(6), 'cpu')
        b2 = dict(b, xc=b['xc'].clone())
        b2['xc'][..., N_RAW:] = torch.rand_like(b2['xc'][..., N_RAW:]) * 5
        torch.testing.assert_close(Contour(net, 'content')(b), Contour(net, 'content')(b2), atol=0, rtol=0)
        whole = net(st.batch(np.arange(10), 'cpu'))
        for i in (0, 4, 9):
            alone = net(st.batch(np.array([i]), 'cpu'))
            torch.testing.assert_close(alone[0], whole[i, : st.M[i]], atol=5e-5, rtol=5e-5)


@pytest.mark.parametrize(
    'bad', [['--accum', '0'], ['--accum', '2', '--dro', '0.5'], ['--jx_d', '50', '--heads', '4'], ['--jx_heads', '5']]
)
def test_cli_rejects_bad_flags(env, bad):
    args = list(COMMON)
    for i in range(0, len(bad), 2):
        if bad[i] in args:
            args[args.index(bad[i]) + 1] = bad[i + 1]
        else:
            args += bad[i : i + 2]
    with pytest.raises(SystemExit):
        train.main(args + ['--tag', 'bad'])


def test_accum_one_is_the_old_path(env):
    build_crosspop(chunk=1)
    train.main(COMMON + ['--tag', 'acc0', '--stop_at', '4'])
    train.main(COMMON + ['--tag', 'acc1', '--accum', '1', '--stop_at', '4'])
    a, b = (torch.load(C.art(f'ckpt_{t}.pt'), map_location='cpu', weights_only=False) for t in ('acc0', 'acc1'))
    for k in a['model']:
        torch.testing.assert_close(b['model'][k], a['model'][k], atol=0, rtol=0)
    assert torch.equal(a['torch_rng'], b['torch_rng'])


def test_sf398_trains_resumes_and_exports_three_members(env):
    build_crosspop(chunk=1)
    args = COMMON + SF + ['--tag', 'sft']
    assert train.main(args + ['--stop_at', '4']) == {'stopped_at': 4}
    done = train.main(args + ['--resume', '--score_test'])
    assert not done['skipped_updates'] and set(done['cycles']) == {'c1', 'c2'}
    files = {}
    for prefix in ('e5', 'e5c', 'e5j'):
        for split in ('val', 'test'):
            pred = pl.read_parquet(C.art(f'{prefix}_sft_{split}.parquet'))
            assert pred['score'].is_finite().all() and pred.select('feed_id', 'item_id').n_unique() == pred.height
        files[prefix] = pl.read_parquet(C.art(f'{prefix}_sft_val.parquet'))
    net, cfg = train.load_model('sft', 'cpu')
    assert cfg['jx']['d'] == 48 and cfg['e4']['d'] == 24 and cfg['jx']['hyper'] == 4 and cfg['refine_k'] == 8
    assert (
        cfg['jx']['content_sibling']
        and cfg['jx']['intents'] == 4
        and net.content.sib is not None
        and net.content.intents is not None
    )
    train.main(['--predict_e4', 'sft', '--device', 'cpu', '--workers', '1', '--score_budget', '600'])
    np.testing.assert_allclose(
        pl.read_parquet(C.art('e5_sft_val.parquet'))['score'].to_numpy(), files['e5']['score'].to_numpy(), atol=1e-6
    )


def test_accum_step_equals_guarded_step(st):
    import copy

    b = st.batch(np.arange(16), 'cpu')
    torch.manual_seed(8)
    one = FusionRanker(e4=E4_CFG, jx=WIDE, refine_k=8, refine_layers=1).train()
    two = copy.deepcopy(one)
    o1, o2 = (torch.optim.SGD(n.parameters(), lr=0.05) for n in (one, two))
    p1, p2 = ([p for p in n.parameters() if p.requires_grad] for n in (one, two))
    assert train.guarded_step(_losses(one, b), o1, p1, [], 1, print)
    loss, terms, moved = train.accum_step(b, lambda sub: (_losses(two, sub), {'x': 1.0}), 3, o2, p2, [], 1, print)
    assert moved and terms == {'x': 1.0}
    torch.testing.assert_close(loss, _losses(copy.deepcopy(one), b).detach() * 0 + loss)
    for (k, a), c in zip(one.named_parameters(), two.parameters()):
        torch.testing.assert_close(c, a, atol=2e-7, rtol=1e-5, msg=k)


def test_accum_step_skips_a_non_finite_chunk(st):
    b = st.batch(np.arange(8), 'cpu')
    torch.manual_seed(9)
    net = FusionRanker(e4=E4_CFG, jx=JX_CFG)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    opt = torch.optim.SGD(net.parameters(), lr=0.05)
    calls = []

    def step_loss(sub):
        calls.append(1)
        loss = _losses(net, sub)
        return (loss * float('nan') if len(calls) == 2 else loss), {}

    skipped = []
    _, _, moved = train.accum_step(b, step_loss, 3, opt, [p for p in net.parameters()], skipped, 7, print)
    assert not moved and skipped == [7]
    for k, v in net.state_dict().items():
        torch.testing.assert_close(v, before[k], atol=0, rtol=0)


def test_refiner_reads_the_wide_content_vector(st):
    torch.manual_seed(11)
    net = FusionRanker(e4=E4_CFG, jx=WIDE, refine_k=8, refine_layers=1).train()
    with torch.no_grad():
        net.refine.out.weight.normal_(0, 0.5)
    b = st.batch(np.arange(10), 'cpu')
    p = net.parts(b)
    click_vs_negatives(p['score'], b['tgt'], b['c_valid']).backward()
    g = net.refine.inp.weight.grad
    assert float(g[:, :24].abs().sum()) > 0 and float(g[:, 24 : 24 + 48].abs().sum()) > 0


@pytest.mark.parametrize('extra', [dict(content_sibling=True), dict(intents=4), dict(content_sibling=True, intents=4)])
def test_content_modules_start_as_the_arm_without_them(st, extra):
    b = st.batch(np.arange(10), 'cpu')
    torch.manual_seed(21)
    base = FusionRanker(e4=E4_CFG, jx=dict(WIDE, hyper=4), refine_k=8, refine_layers=1).eval()
    torch.manual_seed(21)
    full = FusionRanker(e4=E4_CFG, jx=dict(WIDE, hyper=4, **extra), refine_k=8, refine_layers=1).eval()
    sd = full.state_dict()
    for key, value in base.state_dict().items():
        torch.testing.assert_close(sd[key], value, atol=0, rtol=0)
    with torch.no_grad():
        p, p0 = full.parts(b), base.parts(b)
        for k in ('score', 's_e', 's_j', 'gate'):
            torch.testing.assert_close(p[k], p0[k], atol=2e-5, rtol=1e-5)
        for name, prm in full.content.named_parameters():
            if name.startswith(('sib.', 'intents.')):
                prm.normal_(0, 0.3)
        moved = full.parts(b)['s_j']
        v = b['c_valid']
        assert float((moved - p0['s_j']).abs()[v].max()) > 1e-3
        b2 = dict(b, xc=b['xc'].clone())
        b2['xc'][..., N_RAW:] = torch.rand_like(b2['xc'][..., N_RAW:]) * 5
        torch.testing.assert_close(Contour(full, 'content')(b), Contour(full, 'content')(b2), atol=0, rtol=0)
        for i in (0, 6):
            alone = Contour(full, 'content')(st.batch(np.array([i]), 'cpu'))
            torch.testing.assert_close(alone[0], moved[i, : st.M[i]], atol=5e-5, rtol=5e-5)


def test_content_siblings_are_the_s9_features_of_f1_f5():
    from avito_ranker_v8.s9 import sibling_features

    xc = torch.tensor([[[0.2] * 5, [0.6] * 5, [0.9] * 5, [0.5] * 5]])
    cat = torch.tensor([[3, 3, 3, 7]])
    ce = torch.nn.functional.normalize(torch.tensor([[[1.0, 0], [0, 1.0], [1.0, 1.0], [1.0, 0]]]), dim=-1)
    ce = torch.cat([ce, torch.zeros(1, 4, 126)], dim=-1)
    out = sibling_features(xc, cat, ce, torch.ones(1, 4, dtype=torch.bool), torch.ones(1, 4, dtype=torch.bool))
    assert out.shape == (1, 4, 8)
    scaled = 2 * torch.tensor([0.2, 0.6, 0.9]) - 1
    z = (scaled - scaled.mean()) / scaled.std(unbiased=False)
    torch.testing.assert_close(out[0, :3, 0], z, atol=1e-5, rtol=1e-5)
    assert float(out[0, 3, 0]) == 0.0
    torch.testing.assert_close(out[0, :, 5], torch.log1p(torch.tensor([3.0, 3, 3, 1])) / 4)
    torch.testing.assert_close(out[0, :, 6], torch.tensor([0.75, 0.75, 0.75, 0.25]))
    torch.testing.assert_close(
        out[0, 0, 7], torch.nn.functional.cosine_similarity(ce[0, 0], ce[0, 1] + ce[0, 2], dim=0)
    )


def _recipe(arm: str, tmp_path, **env_vars) -> list[str]:
    import os
    import pathlib
    import subprocess

    stub, out = tmp_path / f'py_{arm}.sh', tmp_path / f'argv_{arm}.txt'
    stub.write_text(f'#!/bin/sh\nprintf \'%s\\n\' "$@" > {out}\n')
    stub.chmod(0o755)
    script = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'run_e4.sh'
    inherited = {k: v for k, v in os.environ.items() if not k.startswith(('SF_', 'KD_', 'E7V2_', 'AA_', 'DU_'))}
    env = dict(inherited, PYTHON=str(stub), E4_TRAIN_STORES='train_0_1', **{k: str(v) for k, v in env_vars.items()})
    subprocess.run(['bash', str(script), arm, '90'], check=True, env=env)
    argv = out.read_text().splitlines()
    assert argv[:2] == ['-m', 'avito_ranker_v8.train']
    return argv[2:]


def _last(argv: list[str], flag: str) -> str:
    """the value argparse keeps: run_e4.sh puts shared defaults first and the arm's flags after them"""
    return argv[len(argv) - 1 - argv[::-1].index(flag) + 1]


SHRINK = [
    '--d',
    '24',
    '--heads',
    '4',
    '--lmax',
    '32',
    '--layers',
    '1',
    '--decoder_layers',
    '1',
    '--metrics',
    '2',
    '--metric_dim',
    '8',
    '--pop_age',
    '2',
    '4',
    '--refine_k',
    '8',
    '--refine_layers',
    '1',
    '--hyper',
    '4',
    '--content_hyper',
    '4',
    '--feature_mixer',
    '4',
    '--budget',
    '600',
    '--score_budget',
    '600',
    '--cycles',
    '2',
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
    '--amp',
    'off',
    '--gate',
    '0',
]


@pytest.mark.parametrize('arm', ['sf398', 'sfbase'])
def test_run_e4_recipe_trains_with_the_stage0_flags(env, tmp_path, arm):
    from avito_ranker_v8 import agepop

    build_crosspop(chunk=1)
    agepop.build(ages=(2, 4), ks=(0, 4, 7), chunk=1)
    stage0 = dict(SF_PIKD=0.5, SF_COMPLEMENT=1.0, SF_INTENTS=4, SF_ACCUM=2, SF_JX_D=48, SF_JX_HEADS=4, SF_JX_LAYERS=2)
    argv = _recipe(arm, tmp_path, **stage0)
    assert _last(argv, '--budget') == '90000' and _last(argv, '--accum') == '2'
    assert ('--content_sibling' in argv) == (arm == 'sf398') and ('--jx_d' in argv) == (arm == 'sf398')
    for flag, value in (
        ('--pi_kd', '0.5'),
        ('--complement', '1.0'),
        ('--content_deep', '0.5'),
        ('--content_intents', '4'),
    ):
        assert _last(argv, flag) == value
    off = _recipe(arm, tmp_path)
    assert not {'--pi_kd', '--complement', '--content_deep', '--content_intents'} & set(off)
    assert _last(off, '--accum') == '1'
    if arm == 'sfbase':
        argv += ['--jx_layers', '2']
    tag = f'rec_{arm}'
    argv[argv.index('--tag') + 1] = tag
    done = train.main(argv + SHRINK)
    assert not done['skipped_updates']
    _, cfg = train.load_model(tag, 'cpu')
    assert cfg['jx']['d'] == (48 if arm == 'sf398' else 24) and cfg['jx']['hyper'] == 4 and cfg['jx']['intents'] == 4
    assert bool(cfg['jx'].get('content_sibling')) == (arm == 'sf398') and cfg['pop_age'] and cfg['refine_k'] == 8
    for prefix in ('e5', 'e5c', 'e5j'):
        for split in ('val', 'test', 'val_k4', 'val_k7'):
            pred = pl.read_parquet(C.art(f'{prefix}_{tag}_{split}.parquet'))
            assert pred['score'].is_finite().all() and pred.select('feed_id', 'item_id').n_unique() == pred.height, (
                prefix,
                split,
            )
