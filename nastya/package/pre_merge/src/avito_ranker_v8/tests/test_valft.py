from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v8 import ens_teacher, train, valft
from avito_ranker_v8.crosspop import build as build_crosspop
from avito_ranker_v8.e4 import E4Store

from test_sf import COMMON
from test_teacher_ow import _e4_args

STORES = ['--train', 'train_0_1', '--train', 'train_1_2']
FT = ['--device', 'cpu', '--amp', 'off', '--workers', '1', '--budget', '600', '--score_budget', '600', '--max_b', '16']


@pytest.fixture(scope='module')
def nets(env):
    build_crosspop(chunk=1)
    train.main(COMMON + ['--tag', 'fv5', '--max_steps', '6', '--cycles', '1', '--score_test'])
    train.main(_e4_args() + ['--tag', 'fv4', '--max_steps', '6', '--cycles', '1', '--score_test'])
    return 'fv5', 'fv4'


def _read(name):
    return pl.read_parquet(C.art(name)).sort('feed_id', 'item_id')


def test_folds(nets):
    st = E4Store(C.STORE / 'val', 32, crosspop=True)
    f = valft.val_folds(st, 'user', 5)
    assert f.shape == (st.n,) and set(np.unique(f)) <= set(range(5)) and len(np.unique(f)) >= 3
    np.testing.assert_array_equal(f, valft.val_folds(st, 'user', 5))
    users = np.asarray(st.user_id).astype(np.int64)
    for u in np.unique(users[users != 0]):
        assert len(np.unique(f[users == u])) == 1
    d = valft.val_folds(st, 'day', 5)
    day = (np.asarray(st.ts).astype(np.int64) + 3 * 3600) // 86400
    np.testing.assert_array_equal(d, (day >= C.VAL_B_DAY).astype(np.int64))
    assert set(np.unique(d)) == {0, 1}


@pytest.mark.parametrize('tag,views', [('fv5', ('e5', 'e5c', 'e5j')), ('fv4', ('e4',))])
def test_lr0_reproduces_the_member(nets, tag, views):
    valft.main([tag, '--out', f'z_{tag}', '--lr', '0', '--k', '3'] + FT)
    for v in views:
        for split in ('val', 'test'):
            got, want = _read(f'{v}_z_{tag}_{split}.parquet'), _read(f'{v}_{tag}_{split}.parquet')
            assert got.height == want.height
            np.testing.assert_array_equal(got['item_id'].to_numpy(), want['item_id'].to_numpy())
            np.testing.assert_allclose(got['score'].to_numpy(), want['score'].to_numpy(), atol=2e-5, rtol=1e-5)


def test_out_of_fold_and_coverage(nets, monkeypatch):
    seen = []
    real = valft.finetune

    def spy(base, st, feeds, a, dev, seed):
        seen.append(set(np.asarray(feeds).tolist()))
        return real(base, st, feeds, a, dev, seed)

    monkeypatch.setattr(valft, 'finetune', spy)
    scored = []
    real_score = valft.score_feeds

    def spy_score(net, st, feeds, *args):
        if st.n < 1000 and len(feeds) < st.n:
            scored.append(set(np.asarray(feeds).tolist()))
        return real_score(net, st, feeds, *args)

    monkeypatch.setattr(valft, 'score_feeds', spy_score)
    meta = valft.main(['fv4', '--out', 'o_fv4', '--lr', '1e-3', '--k', '4', '--epochs', '2'] + FT)
    st = E4Store(C.STORE / 'val', 32, crosspop=True)
    assert len(seen) == meta['K'] == 4
    held = [set(np.flatnonzero(valft.val_folds(st, 'user', 4) == f).tolist()) for f in range(4)]
    for f in range(4):
        assert not (seen[f] & held[f]), 'a fold model trained on its own held-out feeds'
        assert seen[f] | held[f] <= set(range(st.n))
    assert set().union(*held) == set(range(st.n))
    assert all(p['steps'] > 0 for p in meta['per_fold'])
    val = _read('e4_o_fv4_val.parquet')
    base = _read('e4_fv4_val.parquet')
    assert val.height == base.height and val['score'].is_finite().all()
    assert float(np.abs(val['score'].to_numpy() - base['score'].to_numpy()).max()) > 1e-4
    assert json.loads(C.art('valft_o_fv4.json').read_text())['K'] == 4


def test_day_folds_run(nets):
    meta = valft.main(['fv5', '--out', 'd_fv5', '--folds', 'day', '--lr', '1e-3', '--epochs', '1'] + FT)
    assert meta['K'] == 2
    for v in ('e5', 'e5c', 'e5j'):
        assert _read(f'{v}_d_fv5_val.parquet')['score'].is_finite().all()


def test_cli_rejects(nets):
    for bad in (['--k', '1'], ['--ema', '1.0'], ['--lr', '-1']):
        with pytest.raises(SystemExit):
            valft.main(['fv4'] + bad + FT)


def test_incremental_teacher_equals_full_rebuild(nets):
    run = lambda *x: ens_teacher.main(
        list(x) + ['--workers', '1', '--budget', '600', '--amp', 'off', '--device', 'cpu'] + STORES
    )
    run('full3', '--member', 'fv5:e5', '--member', 'fv5:e5j', '--member', 'fv4:e4')
    run('two', '--member', 'fv5:e5', '--member', 'fv5:e5j')
    run('inc3', '--member', 'fv4:e4', '--base', 'two', '--base_weight', '2')
    for t in ('train_0_1', 'train_1_2'):
        full, inc = (np.load(C.STORE / t / f'teacher_{n}.npy').astype(np.float64) for n in ('full3', 'inc3'))
        np.testing.assert_allclose(inc, full, atol=3e-2, rtol=3e-3)
        st = E4Store(C.STORE / t, 32, crosspop=True)
        np.testing.assert_allclose(np.add.reduceat(np.exp(inc), np.asarray(st.c_off[:-1])), 1.0, atol=2e-2)
        meta = json.loads((C.STORE / t / 'teacher_inc3.json').read_text())
        assert meta['members'][0]['base'] == 'two' and [m['view'] for m in meta['members'][0]['base_members']] == [
            'e5',
            'e5j',
        ]

    run('inc_heavy', '--member', 'fv4:e4', '--base', 'two', '--base_weight', '50')
    for t in ('train_0_1',):
        two, inc, heavy = (
            np.load(C.STORE / t / f'teacher_{n}.npy').astype(np.float64) for n in ('two', 'inc3', 'inc_heavy')
        )
        assert np.abs(heavy - two).mean() < np.abs(inc - two).mean()


def test_incremental_teacher_cli(nets):
    for bad in (['--base', 'two'], ['--base_weight', '2'], ['--base', 'x', '--base_weight', '0']):
        with pytest.raises(SystemExit):
            ens_teacher.main(['bad', '--member', 'fv4:e4', '--device', 'cpu'] + bad + STORES)
