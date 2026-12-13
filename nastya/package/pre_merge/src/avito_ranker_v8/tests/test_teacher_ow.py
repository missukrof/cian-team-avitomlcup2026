from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.teacher import feed_log_softmax
from avito_ranker_v7.train import score_store
from avito_ranker_v8 import ens_teacher, train
from avito_ranker_v8.crosspop import build as build_crosspop
from avito_ranker_v8.e4 import E4, E4Store, order_loss
from avito_ranker_v8.e5 import Contour

from test_sf import COMMON


def _e4_args():
    args = list(COMMON)
    i = args.index('--jx_layers')
    del args[i : i + 2]
    args[args.index('--arch') + 1] = 'e4'
    return args


def _write_weights(name, fn):
    for t in ('train_0_1', 'train_1_2'):
        st = E4Store(C.STORE / t, 32, crosspop=True)
        np.save(C.STORE / t / f'order_w_{name}.npy', fn(len(st.feed_id)).astype(np.float32))


def test_order_loss_weights():
    g = torch.Generator().manual_seed(0)
    s, pos = torch.randn(4, 7, generator=g), torch.randperm(7).repeat(4, 1)
    v = torch.ones(4, 7, dtype=torch.bool)
    v[3, 1:] = False
    y = torch.zeros(4, 7)
    base = order_loss(s, pos, v, y, 10.0, False)
    torch.testing.assert_close(order_loss(s, pos, v, y, 10.0, False, torch.ones(4)), base, atol=1e-7, rtol=1e-7)
    drop = order_loss(s, pos, v, y, 10.0, False, torch.tensor([1.0, 0.0, 1.0, 1.0]))
    keep = torch.tensor([0, 2])
    torch.testing.assert_close(
        drop, order_loss(s[keep], pos[keep], v[keep], y[keep], 10.0, False), atol=1e-6, rtol=1e-6
    )
    half = order_loss(s, pos, v, y, 10.0, False, torch.tensor([1.0, 0.5, 1.0, 9.0]))
    per = [order_loss(s[i : i + 1], pos[i : i + 1], v[i : i + 1], y[i : i + 1], 10.0, False) for i in range(3)]
    torch.testing.assert_close(half, (per[0] + 0.5 * per[1] + per[2]) / 2.5, atol=1e-6, rtol=1e-6)


def test_store_reads_order_weights(env):
    build_crosspop(chunk=1)
    _write_weights('t1', lambda n: np.linspace(0.1, 1.0, n))
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True, order_w='t1')
    idx = np.array([5, 0, 17])
    np.testing.assert_array_equal(
        st.batch_np(idx)['ow'], np.linspace(0.1, 1.0, len(st.feed_id))[idx].astype(np.float32)
    )
    assert 'ow' not in E4Store(C.STORE / 'train_0_1', 32, crosspop=True).batch_np(idx)
    np.save(C.STORE / 'train_0_1' / 'order_w_bad.npy', np.ones(3, np.float32))
    with pytest.raises(ValueError, match='one finite non-negative weight per feed'):
        E4Store(C.STORE / 'train_0_1', 32, crosspop=True, order_w='bad')


def test_unit_order_weights_keep_the_recipe(env):
    """weights 1 everywhere: the same training as without the flag (up to float rounding of the normaliser)"""
    build_crosspop(chunk=1)
    _write_weights('ones', np.ones)
    train.main(COMMON + ['--tag', 'ow0', '--stop_at', '4'])
    train.main(COMMON + ['--tag', 'ow1', '--stop_at', '4', '--order_weights', 'ones'])
    a, b = (torch.load(C.art(f'ckpt_{t}.pt'), map_location='cpu', weights_only=False) for t in ('ow0', 'ow1'))
    for k in a['model']:
        torch.testing.assert_close(b['model'][k], a['model'][k], atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize(
    'bad',
    [
        ['--kd_mix'],
        ['--kd_deep', '0.3'],
        ['--order_weights', 'x', '--aux_form', 'pair'],
        ['--teacher', 'x', '--kd', '1.5', '--kd_mix'],
    ],
)
def test_cli_rejects(env, bad):
    with pytest.raises(SystemExit):
        train.main(COMMON + ['--tag', 'bad'] + bad)


@pytest.fixture(scope='module')
def teacher(env):
    """a tiny E5 and a tiny E4 trained on the synthetic stores, then the ensemble teacher from three views"""
    build_crosspop(chunk=1)
    train.main(COMMON + ['--tag', 'te5', '--max_steps', '6', '--cycles', '1'])
    train.main(_e4_args() + ['--tag', 'te4', '--max_steps', '6', '--cycles', '1'])
    stores = ['--train', 'train_0_1', '--train', 'train_1_2']
    ens_teacher.main(
        [
            'tt',
            '--member',
            'te5:e5',
            '--member',
            'te5:e5j',
            '--member',
            'te4:e4',
            '--weights',
            '2,1,1',
            '--workers',
            '1',
            '--budget',
            '600',
            '--amp',
            'off',
            '--device',
            'cpu',
        ]
        + stores
    )
    ens_teacher.main(
        ['solo', '--member', 'te5:e5j', '--workers', '1', '--budget', '600', '--amp', 'off', '--device', 'cpu'] + stores
    )
    return stores


def test_teacher_is_the_weighted_log_mean(teacher):
    m5, _ = train.load_model('te5', 'cpu')
    m4, _ = train.load_model('te4', 'cpu')
    for t in ('train_0_1', 'train_1_2'):
        st = E4Store(C.STORE / t, 32, seed=0, crosspop=True)
        c_off = np.asarray(st.c_off, np.int64)
        lps = [
            feed_log_softmax(np.asarray(score_store(net, st, 'cpu', 'off', 1, 600), np.float64), c_off)
            for net in (m5, Contour(m5, 'content'), m4)
        ]
        want = feed_log_softmax((2 * lps[0] + lps[1] + lps[2]) / 4, c_off)
        got = np.load(C.STORE / t / 'teacher_tt.npy')
        assert got.dtype == np.float16 and got.shape == (len(st.item),)
        np.testing.assert_allclose(got.astype(np.float64), want, atol=2e-2, rtol=2e-3)
        sums = np.add.reduceat(np.exp(got.astype(np.float64)), c_off[:-1])
        np.testing.assert_allclose(sums, 1.0, atol=2e-2)
        np.testing.assert_allclose(
            np.load(C.STORE / t / 'teacher_solo.npy').astype(np.float64), lps[1], atol=2e-2, rtol=2e-3
        )
        meta = json.loads((C.STORE / t / 'teacher_tt.json').read_text())
        assert [m['view'] for m in meta['members']] == ['e5', 'e5j', 'e4'] and meta['rows'] == len(st.item)


def test_teacher_skips_up_to_date_stores(teacher, capsys):
    ens_teacher.main(
        ['solo', '--member', 'te5:e5j', '--workers', '1', '--budget', '600', '--amp', 'off', '--device', 'cpu']
        + teacher
    )
    assert capsys.readouterr().out.count('up to date - skipped') == 2


def test_views_are_checked(teacher):
    with pytest.raises(ValueError, match='E5-family'):
        ens_teacher.main(['v', '--member', 'te4:e5j', '--device', 'cpu'] + teacher)


def test_student_trains_with_mix_deep_weights_and_accum(teacher, capsys, monkeypatch):
    _write_weights('w9', lambda n: np.random.default_rng(1).uniform(0, 1, n))
    seen = []
    real = train.accum_step

    def spy(*args, **kw):
        out = real(*args, **kw)
        seen.append((float(out[0]), out[1]))
        return out

    monkeypatch.setattr(train, 'accum_step', spy)
    args = COMMON + [
        '--tag',
        'stu',
        '--teacher',
        'tt',
        '--kd',
        '0.5',
        '--kd_mix',
        '--kd_deep',
        '0.3',
        '--order_weights',
        'w9',
        '--accum',
        '2',
        '--ens_heads',
        '2',
        '--ens_keep',
        '0.75',
        '--ens_member_loss',
        '1.0',
    ]
    assert train.main(args + ['--stop_at', '4']) == {'stopped_at': 4}
    done = train.main(args + ['--resume'])
    assert not done['skipped_updates']
    assert 'I568 modules: order weights w9, teacher tt kd 0.5 (mix True, deep 0.3' in capsys.readouterr().out
    assert len(seen) == 8
    for total, t in seen:
        assert {'kd', 'kd_deep', 'members', 'click_e', 'click_j', 'order', 'order_j'} <= set(t), t

        want = (
            t['click']
            + t['members']
            + t['click_e']
            + t['click_j']
            + 5 * (t['order'] + t['order_j'])
            + 0.5 * (t['kd'] - t['click'])
            + 0.3 * t['kd_deep']
        )
        assert abs(total - want) < 1e-4 * max(1.0, abs(want)), (total, want, t)


def test_teacher_reaches_the_batch_and_a_solo_teacher_is_its_member(teacher):
    from avito_ranker_v2.model import kd_loss
    from avito_ranker_v8.e4 import click_vs_negatives

    st = E4Store(C.STORE / 'train_0_1', 32, seed=0, crosspop=True, teacher='tt')
    b = st.batch(np.arange(9), 'cpu')
    net, _ = train.load_model('te5', 'cpu')
    p = net.parts(b)
    click = click_vs_negatives(p['score'].float(), b['tgt'], b['c_valid'])
    kl = kd_loss(p['score'].float(), b['kd'], b['c_valid'])
    assert torch.isfinite(kl) and kl >= 0 and torch.isfinite(click)
    solo = E4Store(C.STORE / 'train_0_1', 32, seed=0, crosspop=True, teacher='solo')
    bs = solo.batch(np.arange(9), 'cpu')
    pj = net.parts(bs)['s_j'].float()
    assert float(kd_loss(pj, bs['kd'], bs['c_valid'])) < 1e-3


def test_zero_order_weights_silence_both_order_heads(env, monkeypatch):
    build_crosspop(chunk=1)
    _write_weights('zero', np.zeros)
    seen = []
    real = train.accum_step

    def spy(*args, **kw):
        out = real(*args, **kw)
        seen.append(out[1])
        return out

    monkeypatch.setattr(train, 'accum_step', spy)
    train.main(COMMON + ['--tag', 'owz', '--stop_at', '4', '--order_weights', 'zero', '--accum', '2'])
    assert len(seen) == 4 and all(t['order'] == 0 and t['order_j'] == 0 for t in seen), seen


def test_order_weights_from_the_detector_table(env, tmp_path):
    import polars as pl
    from avito_ranker_v8 import order_weights

    build_crosspop(chunk=1)
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True)
    ids = np.asarray(st.feed_id).astype(np.int64)
    rng = np.random.default_rng(3)
    w = rng.uniform(0, 1, len(ids)).astype(np.float32)
    keep = np.ones(len(ids), bool)
    keep[[2, 7]] = False
    perm = rng.permutation(np.flatnonzero(keep))
    table = tmp_path / 't.parquet'
    pl.DataFrame({'feed_id': ids[perm], 'w': w[perm], 'p': 1 - w[perm]}).write_parquet(table)
    with pytest.raises(SystemExit, match='not in the table'):
        order_weights.main(['det', str(table), '--train', 'train_0_1'])
    order_weights.main(['det', str(table), '--train', 'train_0_1', '--max_missing', '0.1'])
    want = np.where(keep, w, 1.0).astype(np.float32)
    np.testing.assert_array_equal(np.load(C.STORE / 'train_0_1' / 'order_w_det.npy'), want)
    st2 = E4Store(C.STORE / 'train_0_1', 32, crosspop=True, order_w='det')
    np.testing.assert_array_equal(st2.batch_np(np.arange(5))['ow'], want[:5])


def test_run_e4_kdstu_recipe_trains(teacher, tmp_path):
    from avito_ranker_v8 import agepop
    from test_sf import SHRINK, _last, _recipe

    agepop.build(ages=(2, 4), ks=(0, 4, 7), chunk=1)
    _write_weights('w9', lambda n: np.random.default_rng(1).uniform(0, 1, n))
    argv = _recipe('kdstu', tmp_path, KD_TEACHER='tt', SF_OW='w9', SF_ACCUM=2)
    assert (
        _last(argv, '--teacher'),
        _last(argv, '--kd'),
        _last(argv, '--kd_deep'),
        _last(argv, '--order_weights'),
    ) == ('tt', '0.5', '0.5', 'w9')
    assert '--kd_mix' in argv and _last(argv, '--budget') == '90000' and _last(argv, '--hyper') == '16'
    plain = _recipe('kdstu', tmp_path)
    assert _last(plain, '--teacher') == 'new4' and '--order_weights' not in plain
    argv[argv.index('--tag') + 1] = 'rec_kdstu'
    done = train.main(argv + SHRINK + ['--jx_layers', '2'])
    assert not done['skipped_updates']
    for prefix in ('e5', 'e5c', 'e5j'):
        assert (C.ART / f'{prefix}_rec_kdstu_val.parquet').exists()


def test_kdstu_with_intents_trains(teacher, tmp_path):
    from avito_ranker_v8 import agepop
    from test_sf import SHRINK, _last, _recipe

    agepop.build(ages=(2, 4), ks=(0, 4, 7), chunk=1)
    argv = _recipe('kdstu', tmp_path, KD_TEACHER='tt', KD_DEEP=0, KD_INTENTS=4)
    assert _last(argv, '--intents') == '4' and _last(argv, '--kd_deep') == '0'
    assert '--intents' not in _recipe('kdstu', tmp_path, KD_TEACHER='tt')
    argv[argv.index('--tag') + 1] = 'rec_kdint'
    done = train.main(argv + SHRINK + ['--jx_layers', '2'])
    assert not done['skipped_updates']
    _, cfg = train.load_model('rec_kdint', 'cpu')
    assert cfg['e4'].get('intents') == 4


def test_intents_with_masked_members_start_as_without(env):
    from test_sf import E4_CFG

    build_crosspop(chunk=1)
    st = E4Store(C.STORE / 'train_0_1', 32, crosspop=True)
    b = st.batch(np.arange(10), 'cpu')
    cfg = dict(E4_CFG, ens_heads=2, ens_keep=0.75, hyper=4)
    torch.manual_seed(0)
    plain = E4.from_cfg(cfg).eval()
    torch.manual_seed(0)
    mixed = E4.from_cfg(dict(cfg, intents=4)).eval()
    mixed.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        a, m = plain(b).float(), mixed(b).float()
    v = b['c_valid']
    d = (m - a).masked_fill(~v, 0)
    shift = d.sum(1, keepdim=True) / v.sum(1, keepdim=True)
    torch.testing.assert_close(d, shift.expand_as(d) * v, atol=1e-4, rtol=1e-4)
