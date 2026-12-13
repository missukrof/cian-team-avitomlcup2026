import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cf.feats import cf_inputs, merge
from cf.tables import CFTables
from ln import cluster as CL
from ln import data as D
from ln.feats import build_inputs
from ln.model import Ranker

ROOT = Path(__file__).resolve().parents[2]
TINY = [
    '--d',
    '8',
    '--hidden',
    '16',
    '--batch',
    '64',
    '--n-unif',
    '32',
    '--epochs',
    '1,1,1,1',
    '--min-count',
    '2',
    '--device',
    'cpu',
]


@pytest.fixture(scope='module')
def tables(world):
    out = world['root'] / 'cf_tables'
    paths = []
    for preset in ('dir', 'sym'):
        extra = ['--batch', '256'] if preset == 'sym' else []
        r = subprocess.run(
            [
                sys.executable,
                '-m',
                'cf.embed',
                '--store',
                str(world['store']),
                '--data',
                str(world['data']),
                '--out',
                str(out),
                '--preset',
                preset,
                '--tags',
                world['tags'],
                *TINY,
                *extra,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        paths.append(out / f'cf_{preset}.pt')
    return paths


@pytest.fixture(scope='module')
def batch(world, tables):
    dev = torch.device('cpu')
    tab = D.Tables(world['data'], ['train', 'val', 'test'], dev)
    tr = D.Split(world['store'], world['tags'].split(','), tab.off['train'], dev, with_hitem=True)
    T = [CFTables.from_state(torch.load(p, weights_only=False)) for p in tables]
    fi = torch.tensor([300, 301, 420, 450])
    b = tr.gather(fi)
    cid = CL.corpus_of_day(torch.from_numpy(tr.day_np)[fi], torch.ones(4, dtype=torch.bool))
    t = build_inputs(b, tab, None, torch.zeros(4, dtype=torch.long), None, use_pmi=False, use_expo=False)
    return dict(b=b, t=t, T=T, cid=cid, tr=tr, tab=tab, fi=fi)


def test_tables_have_all_corpora_and_rotations(tables):
    for p in tables:
        T = CFTables.from_state(torch.load(p, weights_only=False))
        assert (T.count[0] == 0).all() and (T.count[4] > 0).any()
        for c in range(5):
            assert torch.allclose(T.rot[c] @ T.rot[c].T, torch.eye(T.d), atol=1e-4)


def test_cf_construction_is_rng_neutral_for_paired_runs(batch):
    n = batch['t']['X'].shape[-1]
    torch.manual_seed(77)
    a = Ranker(n, d=32, heads=4, drop=0.0)
    ra = torch.random.get_rng_state()
    torch.manual_seed(77)
    b = Ranker(n, d=32, heads=4, drop=0.0, cf_n=2, cf_d=8)
    rb = torch.random.get_rng_state()
    sb = b.state_dict()
    for k, v in a.state_dict().items():
        assert torch.equal(v, sb[k]), k
    assert torch.equal(ra, rb)
    assert {k for k in sb if k not in a.state_dict()} == {
        'cf_c.weight',
        'cf_c.bias',
        'cf_h.weight',
        'cf_h.bias',
        'r_cf',
        's_cf',
        's_cfdup',
    }


def test_inputs_are_equivariant_to_the_order_of_candidates(batch):
    b, t, T, cid = batch['b'], batch['t'], batch['T'], batch['cid']
    out = cf_inputs(b, t, T, cid)
    M = b['cm'].shape[1]
    perm = torch.randperm(M, generator=torch.Generator().manual_seed(3))
    cand_keys = ('cm', 'ceidx', 'ccat', 'f', 'tgt', 'pos', 'ci', 'citem')
    bp = {k: (v[:, perm] if k in cand_keys else v) for k, v in b.items()}
    tp = dict(t)
    for k in ('ce', 'cok'):
        tp[k] = t[k][:, perm]
    tp['cos_ch'] = t['cos_ch'][:, perm]
    o2 = cf_inputs(bp, tp, T, cid)
    bad = []
    for j, n in enumerate(out['names']):
        x, y = out['X'][:, perm, j], o2['X'][..., j]
        if n.endswith('_r'):
            ok = ((x - y).abs() < 1e-5).float().mean() >= 0.99
        else:
            ok = torch.allclose(x, y, atol=1e-3 if n.endswith('_z') else 1e-5)
        if not ok:
            bad.append(n)
    assert not bad, bad
    assert torch.allclose(out['ch'][:, :, perm], o2['ch'], atol=1e-5)
    assert torch.allclose(out['S'][:, :, perm][:, :, :, perm], o2['S'], atol=1e-5)


def test_inputs_are_finite_and_zero_without_corpus(batch):
    b, t, T = batch['b'], batch['t'], batch['T']
    out = cf_inputs(b, t, T, torch.tensor([0, 4, 0, 2]))
    assert torch.isfinite(out['X']).all()
    assert (out['zc'][0] == 0).all() and (out['ch'][2] == 0).all()
    assert out['zc'][1].abs().sum() > 0
    assert len(out['names']) == out['X'].shape[-1]


def test_cold_simulation_removes_only_the_free_vectors(batch):
    b, t, T, cid = batch['b'], batch['t'], batch['T'], batch['cid']
    drop = torch.ones_like(b['cm'])
    out = cf_inputs(b, t, T, cid, drop)
    name = T[0].name
    j = out['names'].index(f'{name}_warm')
    assert (out['X'][..., j] == 0).all()
    ref = cf_inputs(b, t, T, cid)
    assert (ref['X'][..., j] > 0).any()


def test_cf_only_replaces_the_attention_priors(batch):
    b, t, T, cid = batch['b'], batch['t'], batch['T'], batch['cid']
    cf = cf_inputs(b, t, T, cid)
    m = merge(t, cf, only=True)
    assert torch.equal(m['cos_ch'], cf['ch'][:, 0]) and torch.equal(m['S'], cf['S'][:, 0])
    m2 = merge(t, cf, only=False)
    assert torch.equal(m2['cos_ch'], t['cos_ch']) and 'rsel' in m2
    model = Ranker(m2['X'].shape[-1], d=32, heads=4, drop=0.0, cf_n=2, cf_d=8)
    model.eval()
    s, o = model(b, m2, torch.ones(4))
    assert torch.isfinite(s[b['cm']]).all()


def _run(world, *args):
    cmd = [
        sys.executable,
        '-m',
        'ln.train',
        *args,
        '--store',
        str(world['store']),
        '--data',
        str(world['data']),
        '--assets',
        str(world['assets']),
        '--device',
        'cpu',
    ]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, 'OMP_NUM_THREADS': '1'})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


FAST = [
    '--tags',
    'train_0_32,train_32_64',
    '--width',
    '32',
    '--max-feeds',
    '32',
    '--budget',
    '1024',
    '--warm',
    '2',
    '--eval-every',
    '6',
    '--ckpt-every',
    '3',
    '--holdout',
    '300000',
    '--epochs',
    '1',
    '--max-steps',
    '6',
    '--no-expo',
]


@pytest.mark.parametrize('arm', ['full', 'only'])
def test_pipeline_fit_and_score(world, tables, arm):
    out = world['root'] / f'cfrun_{arm}'
    cf = ','.join(str(p) for p in tables)
    extra = ['--cf-only'] if arm == 'only' else ['--cf-drop', '0.3', '--cf-count']
    log = _run(world, 'fit', '--out', str(out), '--cf', cf, *extra, *FAST)
    assert 'CF table dir' in log and 'CF table sym' in log and 'FINAL' in log
    _run(world, 'score', '--out', str(out))
    for name in ('val_fresh', 'val_k4', 'val_k7', 'test'):
        s = np.load(out / f'{name}.npy')
        assert np.isfinite(s).all()

    assert not np.allclose(np.load(out / 'val_fresh.npy'), np.load(out / 'val_k7.npy'))


def test_tables_and_covis_stack_as_prior_channels(batch):
    b, t, T, cid = batch['b'], batch['t'], batch['T'], batch['cid']
    cf = cf_inputs(b, t, T, cid)
    B, M = b['cm'].shape
    K = b['hm'].shape[1]
    cv = dict(
        X=torch.zeros(B, M, 3),
        names=['a', 'b', 'c'],
        ch=torch.rand(B, M, K),
        S=torch.rand(B, M, M),
        cu=torch.rand(B, M),
    )
    m = merge(t, cf, only=False, cv=cv)
    assert m['cf_ch'].shape[1] == 3 and m['cf_S'].shape[1] == 3 and m['cf_cu'].shape[1] == 3
    assert torch.equal(m['cf_ch'][:, 2], cv['ch']) and m['X'].shape[-1] == t['X'].shape[-1] + cf['X'].shape[-1] + 3
    model = Ranker(m['X'].shape[-1], d=32, heads=4, drop=0.0, cf_n=2, cf_d=8, cf_np=3)
    model.eval()
    s, _ = model(b, m, torch.ones(B))
    assert torch.isfinite(s[b['cm']]).all()
    only_cv = merge(t, None, only=False, cv=cv)
    model2 = Ranker(only_cv['X'].shape[-1], d=32, heads=4, drop=0.0, cf_n=0, cf_d=0, cf_np=1)
    model2.eval()
    s2, _ = model2(b, only_cv, torch.ones(B))
    assert torch.isfinite(s2[b['cm']]).all() and not hasattr(model2, 'cf_c')
