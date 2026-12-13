import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cf import audience as AU
from cf import corpus as C
from cf import twins as TW
from cf.covis import Covis, covis_inputs
from cf.tables import CFTables, Prior

ROOT = Path(__file__).resolve().parents[2]


def _vocab_world(seed=0):
    g = torch.Generator().manual_seed(seed)
    vv = F.normalize(torch.randn(12, 128, generator=g), dim=-1)
    vcat = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    vid = torch.arange(1, 13)
    cnt = torch.zeros((5, 12), dtype=torch.long)
    cnt[1:5] = 10
    cnt[1:4, 1] = 1
    return vv, vcat, vid, cnt


def test_twin_search_is_causal_and_never_self():
    vv, vcat, vid, cnt = _vocab_world()
    g = torch.Generator().manual_seed(1)

    qv = F.normalize(
        torch.stack(
            [
                vv[1] + 0.02 * torch.randn(128, generator=g),
                vv[4] + 0.02 * torch.randn(128, generator=g),
                vv[2],
                vv[8] + 0.02 * torch.randn(128, generator=g),
                torch.randn(128, generator=g),
            ]
        ),
        dim=-1,
    )
    qcat = torch.tensor([1, 2, 1, 1, 3])
    qid = torch.tensor([100, 101, 3, 103, 104])
    E = torch.cat([qv, vv])
    twin, best = TW.search(
        E,
        torch.arange(5),
        qcat,
        qid,
        5 + torch.arange(12),
        vcat,
        vid,
        cnt,
        min_count=5,
        tau=0.97,
        n_tables=16,
        bits=8,
        chunk=3,
        log=lambda *a: None,
    )
    assert twin[3, 0] == 2 and (twin[:3, 0] == 0).all()
    assert (twin[:, 1] == 5).all() and (best[:, 1] >= 0.97).all()
    assert (twin[:, 2] != 3).all()
    assert (twin[:, 3] == 0).all() and (twin[:, 4] == 0).all()


def test_twins_lookup_by_corpus():
    tw = TW.Twins(torch.tensor([5, 9]), torch.tensor([[0, 7], [0, 7], [3, 7], [3, 8]]), torch.ones(4, 2), 0.97)
    t, c = tw.lookup(torch.tensor([[5, 9, 4], [5, 9, 0]]), torch.tensor([3, 1]))
    assert t.tolist() == [[3, 7, 0], [0, 7, 0]]
    t0, _ = tw.lookup(torch.tensor([[5, 9]]), torch.tensor([0]))
    assert (t0 == 0).all()


def _tables(d=4):
    items = torch.tensor([3, 7, 8])
    count = torch.zeros((5, 3), dtype=torch.int32)
    count[1:] = 10
    dU = torch.zeros((4, 3, d))
    dU[:, 1] = 1.0
    z = lambda *s: torch.zeros(*s)
    pr = Prior(z(5, 64, 16), z(5, 144, 8), z(5, 8), z(5, 8, d), z(5, d))
    return CFTables(items, count, dU, dU, pr, pr, z(5, 16, d), z(5, 40, d), 5, None, 't')


def test_cold_item_borrows_the_twin_vector():
    T = _tables()
    ids = torch.tensor([[50, 7]])
    content, has, cat = torch.zeros(1, 2, 128), torch.zeros(1, 2, dtype=torch.bool), torch.zeros(1, 2, dtype=torch.long)
    out = T.vectors(ids, content, has, cat, torch.tensor([2]), 'V', twin_ids=torch.tensor([[7, 0]]))
    assert torch.allclose(out['v'][0, 0], torch.ones(4)) and out['twin'].tolist() == [[True, False]]
    out2 = T.vectors(ids, content, has, cat, torch.tensor([2]), 'V')
    assert (out2['v'][0, 0] == 0).all()

    out3 = T.vectors(
        torch.tensor([[3]]),
        content[:, :1],
        has[:, :1],
        cat[:, :1],
        torch.tensor([2]),
        'V',
        drop_warm=torch.tensor([[True]]),
        twin_ids=torch.tensor([[7]]),
    )
    assert (
        bool(out3['twin'].item()) and not bool(out3['warm'].item()) and torch.allclose(out3['v'][0, 0], torch.ones(4))
    )


def test_covis_cold_candidate_reads_its_twin_pairs():
    key = lambda c, a, b: (c << 56) | (min(a, b) << 28) | max(a, b)
    keys = torch.tensor(sorted([key(2, 7, 20), key(2, 8, 20)]))
    cv = Covis(
        keys,
        torch.tensor([3.0, 5.0]),
        torch.tensor([3, 5], dtype=torch.int32),
        torch.tensor(sorted([(2 << 56) | 7, (2 << 56) | 8, (2 << 56) | 20])),
        torch.tensor([4, 6, 9], dtype=torch.int32),
        5,
        2,
    )
    b = dict(
        cm=torch.ones(1, 3, dtype=torch.bool),
        hm=torch.ones(1, 1, dtype=torch.bool),
        citem=torch.tensor([[50, 7, 51]]),
        hitem=torch.tensor([[20]]),
        htyp=torch.ones(1, 1, dtype=torch.long),
        hsrc=torch.ones(1, 1, dtype=torch.long),
    )
    tw = torch.tensor([[8, 0, 0]])
    out = covis_inputs(b, cv, torch.tensor([2]), tw)
    j = out['names'].index('cv_max')
    assert (
        out['X'][0, 0, j] == pytest.approx(np.log1p(5.0))
        and out['X'][0, 1, j] == pytest.approx(np.log1p(3.0))
        and out['X'][0, 2, j] == 0
    )
    assert out['X'][0, :, out['names'].index('cv_twin')].tolist() == [1.0, 0.0, 0.0]
    drop = torch.tensor([[False, True, False]])
    out2 = covis_inputs(b, cv, torch.tensor([2]), tw, drop)
    assert out2['X'][0, 1, j] == 0


def _aud_world(seed=0, n_users=600):
    """two user groups with distinct user embeddings; group g engages with items of group g"""
    rng = np.random.default_rng(seed)
    cent = rng.normal(size=(2, 128)) * 40
    fid, uid, ts, offs, items, U = [], [], [], [0], [], []
    for u in range(1, n_users + 1):
        g = u % 2
        day = int(rng.integers(C.DAY0, C.LAST_DAY + 1))
        H = int(rng.integers(10, 30))
        it = rng.integers(1, 21, H) + 20 * g
        fid.append(u)
        uid.append(u)
        ts.append(day * 86400 - C.MSK + 100)
        items.append(it)
        offs.append(offs[-1] + H)
        U.append(np.clip(cent[g] + rng.normal(size=128) * 8, -127, 127))
    n = offs[-1]
    h = C.Histories(
        np.array(fid, np.int64),
        np.array(uid, np.int64),
        np.array(ts, np.int64),
        C.moscow_day(np.array(ts)),
        np.array(offs, np.int64),
        np.concatenate(items).astype(np.int32),
        np.ones(n, np.uint8),
        np.ones(n, np.uint8),
        np.zeros(n, np.int32),
        np.zeros(n, np.uint8),
        'train',
    )
    return h, np.array(U).astype(np.int8), cent


def test_audience_profiles_match_their_users_and_respect_corpus_counts():
    h, U, cent = _aud_world()
    au = AU.build(h, U, k=8, amin=5, dev=torch.device('cpu'), log=lambda *a: None)
    ids = torch.tensor([[3, 25]])
    b = dict(cm=torch.ones(1, 2, dtype=torch.bool), citem=ids, uemb=torch.from_numpy(U[:1]).float())
    out = AU.audience_inputs(b, au, torch.tensor([4]))
    j = out['names'].index('aud_cos')
    assert out['X'][0, 1, j] > out['X'][0, 0, j] + 0.5

    for c in range(1, 5):
        r = torch.searchsorted(au.items, torch.tensor([3]))
        v, ok, _, _ = au.lookup(torch.tensor([[3]]), torch.tensor([c]))
        assert bool(ok.item()) == bool(au.cnt[c, r].item() >= 5)
    _, ok0, _, _ = au.lookup(ids, torch.tensor([0]))
    assert not ok0.any()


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


def test_cli_builds_and_full_pipeline_with_auto_drop(world):
    out = world['root'] / 'cf_full'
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
    _run(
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
    log_t = _run(
        'cf.twins',
        '--store',
        str(world['store']),
        '--data',
        str(world['data']),
        '--tables',
        str(out / 'cf_dir.pt'),
        '--out',
        str(out),
        '--tags',
        tags,
        '--tau',
        '0.9',
        '--bits',
        '8',
        '--device',
        'cpu',
    )
    assert 'saved' in log_t
    _run(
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
    tw = TW.Twins.from_state(torch.load(out / 'twins.pt', weights_only=False))
    assert (torch.diff(tw.items) > 0).all() and tw.twin.shape == (4, len(tw.items))
    run = world['root'] / 'cf_full_run'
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
        '--cf-twins',
        str(out / 'twins.pt'),
        '--cf-audience',
        str(out / 'audience.pt'),
        '--cf-drop',
        'auto',
        *fast,
        *common,
    )
    assert 'CF cold simulation (auto)' in log and 'CF twins' in log and 'CF audience' in log and 'FINAL' in log
    _run('ln.train', 'score', '--out', str(run), *common)
    assert np.isfinite(np.load(run / 'test.npy')).all() and np.isfinite(np.load(run / 'val_k7.npy')).all()
