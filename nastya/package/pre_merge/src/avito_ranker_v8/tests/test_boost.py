from __future__ import annotations

import numpy as np
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import ens_teacher, train
from avito_ranker_v8.crosspop import build as build_crosspop
from avito_ranker_v8.e4 import E4Store

from test_teacher_ow import _e4_args

STORES = ('train_0_1', 'train_1_2')


def _const_teacher(name, value=0.0):
    for t in STORES:
        st = E4Store(C.STORE / t, 32, crosspop=True)
        np.save(C.STORE / t / f'teacher_{name}.npy', np.full(len(st.item), value, np.float16))


@pytest.mark.parametrize(
    'bad',
    [
        ['--boost', '1.0'],
        ['--boost', '-1', '--teacher', 'z'],
        ['--boost', '1.0', '--teacher', 'z', '--kd', '0.5'],
        ['--boost', '1.0', '--teacher', 'z', '--boost_own', '-0.1'],
    ],
)
def test_cli_rejects(env, bad):
    with pytest.raises(SystemExit):
        train.main(_e4_args() + ['--tag', 'bad'] + bad)


def test_boost_needs_e4(env):
    from test_sf import COMMON

    with pytest.raises(SystemExit):
        train.main(COMMON + ['--tag', 'bad', '--boost', '1.0', '--teacher', 'z'])


def test_zero_teacher_without_own_loss_is_the_plain_recipe(env):
    build_crosspop(chunk=1)
    _const_teacher('zero', 0.0)
    train.main(_e4_args() + ['--tag', 'pl0', '--stop_at', '4'])
    train.main(
        _e4_args() + ['--tag', 'pl1', '--stop_at', '4', '--teacher', 'zero', '--boost', '1.0', '--boost_own', '0']
    )
    a, b = (torch.load(C.art(f'ckpt_{t}.pt'), map_location='cpu', weights_only=False) for t in ('pl0', 'pl1'))
    bad = [k for k in a['model'] if not torch.equal(b['model'][k], a['model'][k])]
    assert not bad, bad


def test_feed_constant_teacher_shift_leaves_the_loss(env):
    from avito_ranker_v8.e4 import click_vs_negatives

    build_crosspop(chunk=1)
    _const_teacher('flat', -2.5)
    st = E4Store(C.STORE / STORES[0], 32, seed=0, crosspop=True, teacher='flat')
    b = st.batch(np.arange(12), 'cpu')
    s = torch.randn(b['c_valid'].shape, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(
        click_vs_negatives(s + b['kd'].float(), b['tgt'], b['c_valid']),
        click_vs_negatives(s, b['tgt'], b['c_valid']),
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.fixture(scope='module')
def ens(env):
    build_crosspop(chunk=1)
    train.main(_e4_args() + ['--tag', 'tb4', '--max_steps', '6', '--cycles', '1'])
    ens_teacher.main(
        [
            'tb',
            '--member',
            'tb4:e4',
            '--workers',
            '1',
            '--budget',
            '600',
            '--amp',
            'off',
            '--device',
            'cpu',
            '--train',
            STORES[0],
            '--train',
            STORES[1],
        ]
    )
    return 'tb'


def test_step_loss_is_own_plus_boosted(ens, capsys, monkeypatch):
    seen = []
    real = train.accum_step

    def spy(*args, **kw):
        out = real(*args, **kw)
        seen.append((float(out[0]), out[1]))
        return out

    monkeypatch.setattr(train, 'accum_step', spy)
    args = _e4_args() + [
        '--tag',
        'bst',
        '--teacher',
        ens,
        '--boost',
        '0.7',
        '--boost_own',
        '0.5',
        '--accum',
        '2',
        '--score_test',
    ]
    assert train.main(args + ['--stop_at', '4']) == {'stopped_at': 4}
    done = train.main(args + ['--resume'])
    assert not done['skipped_updates']
    assert 'I585 modules: boost 0.7 over teacher tb, own click weight 0.5' in capsys.readouterr().out
    assert len(seen) == 8
    for total, t in seen:
        assert {'click', 'boost', 'order'} <= set(t), t
        want = 0.5 * t['click'] + t['boost'] + 5 * t['order']
        assert abs(total - want) < 1e-4 * max(1.0, abs(want)), (total, want, t)

    import polars as pl

    for suf in ('val', 'test'):
        f = C.art(f'e4_bst_{suf}.parquet')
        assert pl.read_parquet(f)['score'].is_finite().all(), f


def test_boost_term_uses_the_teacher(ens):
    from avito_ranker_v8.e4 import click_vs_negatives

    st = E4Store(C.STORE / STORES[0], 32, seed=0, crosspop=True, teacher=ens)
    b = st.batch(np.arange(9), 'cpu')
    s = torch.randn(b['c_valid'].shape, generator=torch.Generator().manual_seed(0))
    own = click_vs_negatives(s, b['tgt'], b['c_valid'])
    boosted = click_vs_negatives(s + b['kd'].float(), b['tgt'], b['c_valid'])
    assert torch.isfinite(boosted) and float((own - boosted).abs()) > 1e-4
    assert float(b['kd'][~b['c_valid']].abs().max()) == 0.0
