import itertools
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch

from cf import covis as CV

ROOT = Path(__file__).resolve().parents[2]


def _seqs(seed=0, n=40):
    rng = np.random.default_rng(seed)
    seqs = [rng.integers(0, 12, rng.integers(0, 15)) for _ in range(n)]
    item = np.concatenate(seqs).astype(np.int64)
    lens = np.array([len(s) for s in seqs])
    off = np.r_[0, np.cumsum(lens)]
    end = np.repeat(off[1:], lens)
    return seqs, item, end


def test_build_matches_brute_force():
    seqs, item, end = _seqs()
    W, min_n = 3, 2
    k, w, n = CV.build_corpus(
        torch.from_numpy(item), None, torch.from_numpy(end), 2, W, min_n, parts=3, chunk=17, log=lambda *a: None
    )
    ref_w, ref_n = defaultdict(float), defaultdict(int)
    for s in seqs:
        for i, j in itertools.combinations(range(len(s)), 2):
            d = j - i
            if d <= W and s[i] > 0 and s[j] > 0 and s[i] != s[j]:
                key = (min(s[i], s[j]), max(s[i], s[j]))
                ref_w[key] += 1.0 / d
                ref_n[key] += 1
    keep = {kk: v for kk, v in ref_n.items() if v >= min_n}
    got = {(int((x >> CV.ID_BITS) & CV.MASK), int(x & CV.MASK)): (float(ww), int(nn)) for x, ww, nn in zip(k, w, n)}
    assert set(got) == set(keep)
    for kk in keep:
        assert abs(got[kk][0] - ref_w[kk]) < 1e-5 and got[kk][1] == ref_n[kk]
    assert ((k >> 56) == 2).all() and (torch.diff(k) > 0).all()


def test_lookup_is_symmetric_and_isolated_by_corpus():
    seqs, item, end = _seqs(1)
    it, en = torch.from_numpy(item), torch.from_numpy(end)
    k2, w2, n2 = CV.build_corpus(it, None, en, 2, 2, 1, 2, log=lambda *a: None)
    k4, w4, n4 = CV.build_corpus(
        it[: len(it) // 2], None, en[: len(it) // 2].clamp_max(len(it) // 2), 4, 2, 1, 2, log=lambda *a: None
    )
    keys = torch.cat([k2, k4])
    o = torch.argsort(keys)
    cv = CV.Covis(
        keys[o],
        torch.cat([w2, w4])[o],
        torch.cat([n2, n4])[o],
        torch.tensor([(2 << 56) | 1]),
        torch.tensor([5], dtype=torch.int32),
        2,
        1,
    )
    a, b = int((k2[0] >> CV.ID_BITS) & CV.MASK), int(k2[0] & CV.MASK)
    ta, tb = torch.tensor([[a]]), torch.tensor([[b]])
    assert float(cv.pair_weight(ta, tb, torch.tensor(2))) == pytest.approx(float(w2[0]))
    assert float(cv.pair_weight(tb, ta, torch.tensor(2))) == pytest.approx(float(w2[0]))
    in4 = bool(((k4 & ((1 << 56) - 1)) == (k2[0] & ((1 << 56) - 1))).any())
    assert (float(cv.pair_weight(ta, tb, torch.tensor(4))) > 0) == in4
    assert float(cv.pair_weight(ta, tb, torch.tensor(0))) == 0.0
    assert float(cv.pair_weight(torch.tensor([[0]]), tb, torch.tensor(2))) == 0.0
    assert (
        float(cv.item_count(torch.tensor([1]), torch.tensor([2]))) == 5.0
        and float(cv.item_count(torch.tensor([1]), torch.tensor([4]))) == 0.0
    )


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


def test_cli_and_pipeline(world):
    out = world['root'] / 'covis'
    _run(
        'cf.covis',
        '--store',
        str(world['store']),
        '--out',
        str(out),
        '--tags',
        world['tags'],
        '--window',
        '3',
        '--min-n',
        '2',
        '--parts',
        '2',
        '--device',
        'cpu',
    )
    cv = CV.Covis.from_state(torch.load(out / 'covis.pt', weights_only=False))
    assert len(cv.keys) > 0 and (torch.diff(cv.keys) > 0).all()
    assert set(torch.unique(cv.keys >> 56).tolist()) <= {1, 2, 3, 4}
    run = world['root'] / 'cvrun'
    fast = [
        '--tags',
        world['tags'],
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
    log = _run('ln.train', 'fit', '--out', str(run), '--cf-covis', str(out / 'covis.pt'), *fast, *common)
    assert 'CF co-visitation' in log and 'FINAL' in log
    _run('ln.train', 'score', '--out', str(run), *common)
    assert np.isfinite(np.load(run / 'test.npy')).all()
