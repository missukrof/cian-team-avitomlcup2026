import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cf import audience as AU
from cf import corpus as C
from cf.covis import Covis, covis_inputs
from ln import cluster as CL

ROOT = Path(__file__).resolve().parents[2]


def _h(world):
    return C.Histories.load(world['store'], world['tags'].split(','))


def test_no_train_row_sees_a_later_snapshot_of_its_own_user_in_a_donor_slice(world):
    h = _h(world)
    D = C.donor_slices(h, n_target=10**6)
    day = torch.from_numpy(h.day)
    for coin in (True, False):
        cid = CL.corpus_of_day(day, torch.full_like(day, coin, dtype=torch.bool)).numpy()
        for c in (1, 2, 3):
            snap = {}
            for f in D[c]:
                if h.user_id[f] != 0:
                    snap[int(h.user_id[f])] = int(h.ts[f])
            rows = np.flatnonzero(cid == c)
            for r in rows:
                u = int(h.user_id[r])
                if u and u in snap:
                    assert snap[u] <= h.ts[r], f"corpus {c}: row {r} of user {u} would read the user's later snapshot"
            assert (h.day[D[c]] > C.CORPORA[c]).all() and (h.day[D[c]] <= C.CORPORA[c] + C.PERIOD_DAYS).all()


def test_donor_slices_have_the_target_size_and_one_snapshot_per_user(world):
    h = _h(world)
    D = C.donor_slices(h, n_target=20, seed=3)
    for c, f in D.items():
        assert len(f) <= 20
        named = h.user_id[f][h.user_id[f] != 0]
        assert len(np.unique(named)) == len(named)


def test_val_test_slice_keeps_the_earliest_snapshot_per_user(world):
    hv = C.Histories.load(world['store'], ['val'])
    ht = C.Histories.load(world['store'], ['test'])
    hvt = C.merge(hv, ht)
    assert hvt.nf == hv.nf + ht.nf and len(hvt.item) == len(hv.item) + len(ht.item) and hvt.h_off[-1] == len(hvt.item)
    T = C.period_test(hvt)
    for u in np.unique(hvt.user_id[hvt.user_id != 0])[:40]:
        own = np.flatnonzero(hvt.user_id == u)
        chosen = np.intersect1d(own, T)
        assert len(chosen) == 1 and hvt.ts[chosen[0]] == hvt.ts[own].min()
    assert set(np.flatnonzero(hvt.user_id == 0)) <= set(T.tolist())


def _key(c, a, b):
    return (c << 56) | (min(a, b) << 28) | max(a, b)


def test_covis_adds_the_period_slice_of_the_row():
    base = Covis(
        torch.tensor([_key(2, 7, 20)]),
        torch.tensor([3.0]),
        torch.tensor([3], dtype=torch.int32),
        torch.tensor(sorted([(2 << 56) | 7, (2 << 56) | 20])),
        torch.tensor([4, 9], dtype=torch.int32),
        5,
        2,
    )
    per = Covis(
        torch.tensor(sorted([_key(4, 7, 20), _key(4, 50, 20)])),
        torch.tensor([1.0, 2.0]),
        torch.tensor([1, 1], dtype=torch.int32),
        torch.tensor(sorted([(4 << 56) | 7, (4 << 56) | 20, (4 << 56) | 50])),
        torch.tensor([1, 2, 1], dtype=torch.int32),
        5,
        1,
    )
    base.period = per
    b = dict(
        cm=torch.ones(1, 2, dtype=torch.bool),
        hm=torch.ones(1, 1, dtype=torch.bool),
        citem=torch.tensor([[7, 50]]),
        hitem=torch.tensor([[20]]),
        htyp=torch.ones(1, 1, dtype=torch.long),
        hsrc=torch.ones(1, 1, dtype=torch.long),
    )
    j = lambda out, n: out['names'].index(n)
    o4 = covis_inputs(b, base, torch.tensor([2]), sid=torch.tensor([4]))
    k = j(o4, 'cv_max')
    assert torch.allclose(o4['X'][0, :, k], torch.log1p(torch.tensor([3.0 + 1.0, 2.0])))
    assert o4['X'][0, 1, j(o4, 'cv_period_any')] == 1.0
    o0 = covis_inputs(b, base, torch.tensor([2]))
    assert torch.allclose(o0['X'][0, :, k], torch.log1p(torch.tensor([3.0, 0.0])))
    o1 = covis_inputs(b, base, torch.tensor([2]), sid=torch.tensor([1]))
    assert torch.allclose(o1['X'][0, :, k], torch.log1p(torch.tensor([3.0, 0.0])))


def test_audience_pools_corpus_and_slice():
    k = 4
    m1, m2 = F.normalize(torch.tensor([[1.0, 0, 0, 0]]), dim=-1), F.normalize(torch.tensor([[0, 1.0, 0, 0]]), dim=-1)
    cnt = torch.zeros((5, 1), dtype=torch.int32)
    cnt[4] = 10
    mean = torch.zeros((4, 1, k))
    mean[3] = m1
    per = dict(
        keys=torch.tensor(sorted([(4 << 56) | 7, (4 << 56) | 9])),
        n=torch.tensor([5, 3], dtype=torch.int32),
        mean=torch.cat([m2, m2]),
        amin=3,
    )
    au = AU.Audience(torch.tensor([7]), cnt, mean, torch.eye(128)[:, :k], torch.zeros(128), 10, per)
    v, ok, ln, npr = au.lookup(torch.tensor([[7, 9, 11]]), torch.tensor([4]), torch.tensor([4]))
    assert ok.tolist() == [[True, True, False]]
    assert torch.allclose(v[0, 0], F.normalize(10 * m1 + 5 * m2, dim=-1)[0])
    assert torch.allclose(v[0, 1], m2[0]) and npr[0, 1] == 3
    v2, ok2, _, _ = au.lookup(torch.tensor([[9]]), torch.tensor([4]))
    assert not ok2.any()


def _run(module, *args):
    r = subprocess.run(
        [sys.executable, '-m', module, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, 'OMP_NUM_THREADS': '1'},
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_pipeline_with_the_period_channel(world):
    out = world['root'] / 'cf_period'
    tags = world['tags']
    tiny = [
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
    _run(
        'cf.embed',
        '--store',
        str(world['store']),
        '--data',
        str(world['data']),
        '--out',
        str(out),
        '--preset',
        'dir',
        '--tags',
        tags,
        *tiny,
    )
    lc = _run(
        'cf.covis',
        '--store',
        str(world['store']),
        '--out',
        str(out),
        '--tags',
        tags,
        '--window',
        '3',
        '--parts',
        '2',
        '--device',
        'cpu',
    )
    assert 'period slice 4 (val + test)' in lc and 'donors of corpus 3' in lc
    la = _run(
        'cf.audience',
        '--store',
        str(world['store']),
        '--out',
        str(out),
        '--tags',
        tags,
        '--k',
        '8',
        '--amin',
        '2',
        '--device',
        'cpu',
    )
    assert 'audience period slice 4' in la
    run = world['root'] / 'cf_period_run'
    common = [
        '--store',
        str(world['store']),
        '--data',
        str(world['data']),
        '--assets',
        str(world['assets']),
        '--device',
        'cpu',
    ]
    fast = [
        '--tags',
        tags,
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
        '4',
        '--no-expo',
    ]
    log = _run(
        'ln.train',
        'fit',
        '--out',
        str(run),
        '--cf',
        str(out / 'cf_dir.pt'),
        '--cf-covis',
        str(out / 'covis.pt'),
        '--cf-audience',
        str(out / 'audience.pt'),
        '--cf-period',
        '--cf-drop',
        'auto',
        *fast,
        *common,
    )
    assert 'period slices' in log and 'FINAL' in log
    _run('ln.train', 'score', '--out', str(run), *common)
    for name in ('val_fresh', 'val_k4', 'val_k7', 'test'):
        assert np.isfinite(np.load(run / f'{name}.npy')).all()
