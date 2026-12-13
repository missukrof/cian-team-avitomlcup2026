import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import build as build_crosspop
from avito_ranker_v8.e4 import E4, E4Store
from avito_ranker_v8.s9 import GroupTokenTower, category_tokens, feature_groups, n_sibling, sibling_features

CFG = dict(
    n_x=5,
    d=24,
    heads=4,
    layers=1,
    decoder_layers=2,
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
TOWER = dict(sibling=True, group_tokens=24)
FULL = dict(TOWER, hier_slate=True, hyper_blocks=4, cat_head=True)


def _model(seed=17, **kw):
    torch.manual_seed(seed)
    return E4(**CFG, **kw).eval()


def _batch(n=8, start=0):
    return E4Store(C.STORE / 'val', 32).batch(np.arange(start, start + n), 'cpu')


def _randomize(model, std=0.3):
    """zero-initialised S9 outputs get weights, so the modules actually act (tests of invariance / effect)"""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith(('hier.', 'block_gains.', 'cat_logit.')) and p.dim() >= 1:
                p.normal_(0, std)


def test_sibling_features_by_hand():
    xc = torch.tensor([[[0.5, 0, 0, 0, 0], [1.0, 0, 0, 0, 0], [0.0, 0, 0, 0, 0], [0.7, 0, 0, 0, 0]]])
    cat = torch.tensor([[3, 3, 5, 3]])
    ce = torch.nn.functional.normalize(torch.tensor([[[1.0, 0], [1.0, 0.1], [0, 1.0], [0, 0]]]), dim=-1)
    ce = torch.nn.functional.pad(ce, (0, 126))
    has = torch.tensor([[True, True, True, False]])
    valid = torch.tensor([[True, True, True, False]])
    out = sibling_features(xc, cat, ce, has, valid)
    assert out.shape == (1, 4, 5 + 3) and torch.equal(out[0, 3], torch.zeros(8))
    a, b = 2 * 0.5 - 1, 2 * 1.0 - 1
    torch.testing.assert_close(out[0, :2, 0], torch.tensor([(a - 0.5) / 0.5, (b - 0.5) / 0.5]))
    assert out[0, 2, :5].abs().sum() == 0
    torch.testing.assert_close(out[0, :3, 5], torch.log1p(torch.tensor([2.0, 2.0, 1.0])) / 4)
    torch.testing.assert_close(out[0, :3, 6], torch.tensor([2 / 3, 2 / 3, 1 / 3]))
    assert out[0, 0, 7] > 0.99 and out[0, 2, 7] == 0


def test_sibling_features_permutation_equivariant(env):
    b = _batch(6)
    perm = torch.randperm(b['c_valid'].shape[1])
    ce = torch.nn.functional.normalize(b['c_emb'].float(), dim=-1) * b['c_has'].unsqueeze(-1)
    out = sibling_features(b['xc'], b['c_cat'], ce, b['c_has'], b['c_valid'])
    out_p = sibling_features(
        b['xc'][:, perm], b['c_cat'][:, perm], ce[:, perm], b['c_has'][:, perm], b['c_valid'][:, perm]
    )
    torch.testing.assert_close(out[:, perm], out_p, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(out).all()


def test_feature_groups_cover_the_layout():
    for n_x, m, ne, age, sib in ((5, 4, True, False, True), (17, 4, True, True, True), (11, 2, False, False, False)):
        g = feature_groups(n_x, m, ne, age, sib)
        cols = sorted(c for k, v in g.items() if not k.startswith('_') for c in v)
        assert cols == list(range(g['_total']))
        assert ('siblings' in g) == sib and (len(g['siblings']) == n_sibling(n_x) if sib else True)


def test_modules_start_as_the_tower_arm_and_share_weights(env):
    b = _batch()
    base, full = _model(**TOWER), _model(**FULL)
    for key, value in base.state_dict().items():
        torch.testing.assert_close(value, full.state_dict()[key], atol=0, rtol=0)
    extra = {k for k in full.state_dict() if k not in base.state_dict()}
    assert extra and all(k.startswith(('hier.', 'block_gains.', 'cat_logit.')) for k in extra)
    with torch.no_grad():
        s, o = full(b, return_aux=True)
        s0, o0 = base(b, return_aux=True)
    torch.testing.assert_close(s, s0, atol=0, rtol=0)
    torch.testing.assert_close(o, o0, atol=0, rtol=0)


def test_tower_keeps_every_other_weight_of_the_plain_e4(env):
    plain, tower = _model(), _model(**TOWER)
    for key, value in plain.state_dict().items():
        if not key.startswith('f_mlp.'):
            torch.testing.assert_close(value, tower.state_dict()[key], atol=0, rtol=0)
    assert isinstance(tower.f_mlp, GroupTokenTower)


def test_s9_modules_receive_gradients(env):
    b = _batch()
    model = _model(**FULL).train()
    s, _ = model(b, return_aux=True)
    s[b['c_valid']].square().mean().backward()
    last = f'f_mlp.inp.{len(model.f_mlp.inp) - 1}.weight'
    for name in (
        'hier.0.o_in.weight',
        'hier.0.o_x.weight',
        'block_gains.g.0.weight',
        'block_gains.g.1.weight',
        'cat_logit.mlp.2.weight',
        last,
    ):
        g = dict(model.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name


def test_batch_and_padding_invariance_with_active_modules(env):
    model = _model(**FULL)
    _randomize(model)
    many = _batch(10)
    with torch.no_grad():
        s_many = model(many)
        for i in (0, 3, 7):
            one = _batch(1, start=i)
            s_one = model(one)
            m = int(one['c_valid'].sum())
            torch.testing.assert_close(s_one[0, :m], s_many[i, :m], atol=2e-5, rtol=2e-5)


def test_category_head_is_constant_inside_a_category(env):
    b = _batch()
    with_head, without = _model(**FULL), _model(**{**FULL, 'cat_head': False})
    _randomize(with_head)
    without.load_state_dict({k: v for k, v in with_head.state_dict().items() if not k.startswith('cat_logit.')})
    with torch.no_grad():
        delta = (with_head(b) - without(b)).float()
    cat, valid = b['c_cat'], b['c_valid']
    assert delta[valid].abs().max() > 1e-4
    for r in range(delta.shape[0]):
        for c in cat[r][valid[r]].unique():
            sel = valid[r] & (cat[r] == c)
            assert float(delta[r][sel].max() - delta[r][sel].min()) < 1e-5


def test_category_tokens_ignore_padding():
    x = torch.arange(12, dtype=torch.float32).view(1, 4, 3)
    cat = torch.tensor([[1, 1, 2, 1]])
    valid = torch.tensor([[True, True, True, False]])
    tok, present = category_tokens(x, cat, valid)
    torch.testing.assert_close(tok[0, 1], (x[0, 0] + x[0, 1]) / 2)
    assert present[0].nonzero().squeeze(-1).tolist() == [1, 2]


def test_block_gains_depend_on_the_user(env):
    model = _model(**FULL)
    _randomize(model)
    b = _batch(4)
    with torch.no_grad():
        s = model(b)
        b2 = dict(b)
        b2['u'] = torch.roll(b['u'], 1, dims=0)
        assert not torch.allclose(s, model(b2))


@pytest.fixture(scope='module')
def pop(env):
    build_crosspop(chunk=1)
    return env


def _cli(tag, extra=()):
    return [
        '--arch',
        'e4',
        '--train',
        'train_0_1',
        '--tag',
        tag,
        '--calibrated',
        '--time_context',
        '--numeric_encoding',
        '--crosspop',
        '--lmax',
        '32',
        '--d',
        '24',
        '--heads',
        '4',
        '--layers',
        '1',
        '--decoder_layers',
        '2',
        '--metrics',
        '2',
        '--metric_dim',
        '8',
        '--cross_relations',
        '--click_form',
        'vs_negatives',
        '--aux',
        '5',
        '--pos_dropout',
        '1',
        '--cdrop',
        '0.5',
        '--stats_drop',
        '0.3',
        '--budget',
        '500',
        '--score_budget',
        '500',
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
        '--hyper',
        '4',
        *extra,
    ]


S9_FLAGS = (
    '--sibling',
    '--group_tokens',
    '24',
    '--hier_slate',
    '--hyper_blocks',
    '4',
    '--cat_head',
    '--category_loss',
    '0.5',
    '--ndcg_loss',
    '0.3',
)


def test_trainer_resume_export_and_predict(pop):
    args = _cli('s9t', S9_FLAGS)
    assert train.main(args + ['--stop_at', '4']) == {'stopped_at': 4}
    done = train.main(args + ['--resume', '--score_test'])
    assert not done['skipped_updates']
    model, cfg = train.load_model('s9t', 'cpu')
    assert (
        cfg['sibling']
        and cfg['group_tokens'] == 24
        and cfg['hier_slate']
        and cfg['hyper_blocks'] == 4
        and cfg['cat_head']
    )
    assert (
        isinstance(model.f_mlp, GroupTokenTower)
        and model.f_mlp.T == 4
        and model.hier is not None
        and model.block_gains is not None
        and model.cat_logit is not None
    )
    first = pl.read_parquet(C.art('e4_s9t_val.parquet'))
    assert first['score'].is_finite().all() and C.art('e4_s9t_test.parquet').exists()
    train.main(['--predict_e4', 's9t', '--device', 'cpu', '--workers', '1', '--score_budget', '500'])
    assert pl.read_parquet(C.art('e4_s9t_val.parquet')).equals(first)


def test_trainer_ablation_arm_runs_and_keeps_old_keys_absent(pop):
    train.main(_cli('s9n', ('--group_tokens', '24', '--hyper_blocks', '4', '--cat_head')) + ['--score_test'])
    _, cfg = train.load_model('s9n', 'cpu')
    assert 'sibling' not in cfg and 'hier_slate' not in cfg and cfg['group_tokens'] == 24


@pytest.mark.parametrize(
    'extra', [('--sibling',), ('--group_tokens', '20'), ('--group_tokens', '24', '--feature_mixer', '8')]
)
def test_trainer_rejects_bad_combinations(pop, extra):
    with pytest.raises(SystemExit):
        train.main(_cli('bad', extra))


def test_s9_needs_calibrated_e4(env):
    with pytest.raises(SystemExit):
        train.main(['--arch', 'jx', '--train', 'train_0_1', '--hier_slate', '--device', 'cpu'])
