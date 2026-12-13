import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from avito_ranker.extras.teacher_term import add_fm_term, fm_design
from avito_ranker.nn.distill import load_teacher, per_feed_log_softmax, save_teacher, store_fingerprint, teacher_path

VC = SimpleNamespace(val_b_from_day=20720, es_fraction=0.2, seed=7)


def _store(tmp, split, n_feeds, seed, signal):
    rng = np.random.default_rng(seed)
    m = rng.integers(5, 12, n_feeds)
    off = np.r_[0, np.cumsum(m)].astype(np.int64)
    n = int(off[-1])
    fid = np.arange(n_feeds, dtype=np.int64) + (1000 if split == 'train' else 0)
    iid = rng.permutation(n).astype(np.int64)
    cov = (rng.random(n) < 0.3).astype(np.float32)
    adj = rng.normal(size=n).astype(np.float32) * 0.3
    target = np.zeros(n, np.int8)
    base = rng.normal(size=n)
    for g in range(n_feeds):
        a, b = off[g], off[g + 1]
        target[a + int(np.argmax(base[a:b] + signal * adj[a:b] * cov[a:b] + rng.gumbel(size=b - a)))] = 1
    day = np.where(np.arange(n_feeds) < n_feeds // 2, 20718, 20720).astype(np.int16)
    np.savez(tmp / f'feeds_{split}.npz', feed_id=fid, offsets=off, item_id=iid, target=target, day=day)
    logp = per_feed_log_softmax(base, off)
    meta = {
        'name': 'base',
        'split': split,
        'target': 'relevance',
        'positions': 'fills',
        'members': [{'checkpoint': 'm.pt', 'sha1': 'x'}],
        'fingerprint': store_fingerprint(fid, off, iid),
        'n_rows': n,
        'n_feeds': n_feeds,
    }
    save_teacher(teacher_path(tmp, 'base', split), logp, meta)
    src = tmp / f'src_{split}'
    src.mkdir()
    frame = pl.DataFrame(
        {'feed_id': np.repeat(fid, m), 'item_id': iid, 'adj': adj, 'cov': cov, 'obs': np.zeros(n, np.float32)}
    )
    half = frame.height // 2
    frame.slice(0, half).sample(fraction=1.0, shuffle=True, seed=1).sort('feed_id').write_parquet(src / 'a.parquet')
    frame.slice(half).write_parquet(src / 'b.parquet')
    return fid, off, iid, logp, adj, cov, sorted(src.glob('*.parquet'))


def test_fm_design_splits_covered_and_other_rows():
    X = fm_design(np.array([0.5, -0.2, 0.1]), np.array([1.0, 0.0, 1.0]))
    assert X.tolist() == [[0.5, 0.0], [0.0, -0.2], [0.1, 0.0]]


def test_teacher_with_fm_term_is_the_renormalised_sum_and_keeps_the_store_contract(tmp_path):
    vf, vo, vi, vlogp, vadj, vcov, vsrc = _store(tmp_path, 'val', 600, 0, signal=4.0)
    tf, to, ti, tlogp, tadj, tcov, tsrc = _store(tmp_path, 'train', 300, 1, signal=4.0)
    info = add_fm_term(tmp_path, 'base', 'basefm', {'val': vsrc, 'train': tsrc}, VC, log=lambda *_: None)
    w = np.array(info['weights'])
    assert w[0] > 0.5 and abs(w[1]) < abs(w[0])
    assert info['gain']['val_b'] > 0
    for split, (f, o, i, lp, adj, cov) in {
        'val': (vf, vo, vi, vlogp, vadj, vcov),
        'train': (tf, to, ti, tlogp, tadj, tcov),
    }.items():
        new, meta = load_teacher(teacher_path(tmp_path, 'basefm', split), f, o, i)
        want = per_feed_log_softmax(lp.astype(np.float64) + fm_design(adj, cov) @ w, o)
        assert np.allclose(new, want, atol=1e-5)
        assert np.allclose(np.add.reduceat(np.exp(new.astype(np.float64)), o[:-1]), 1.0, atol=1e-4)
        assert meta['target'] == 'relevance' and meta['split'] == split and meta['members'] and meta['name'] == 'basefm'
        assert meta['fm_term']['weights'] == info['weights'] and meta['fm_term']['mean_abs'] > 0
    saved = json.loads((tmp_path / 'fm_layer_basefm.json').read_text())
    assert saved['fitted_on'] == 'val-A-ft' and set(saved['splits']) == {'val', 'train'}
    with pytest.raises(ValueError):
        add_fm_term(tmp_path, 'basefm', 'basefm2', {'val': vsrc}, VC, log=lambda *_: None)


def test_no_signal_gives_small_weights_and_a_missing_row_is_refused(tmp_path):
    vf, vo, vi, vlogp, vadj, vcov, vsrc = _store(tmp_path, 'val', 600, 2, signal=0.0)
    info = add_fm_term(tmp_path, 'base', 'nullfm', {'val': vsrc}, VC, log=lambda *_: None)
    assert max(abs(v) for v in info['weights']) < 0.6 and abs(info['gain']['val_b']) < 0.02
    assert not teacher_path(tmp_path, 'nullfm', 'train').exists()
    pl.read_parquet(vsrc[1]).head(-3).write_parquet(vsrc[1])
    with pytest.raises(ValueError):
        add_fm_term(tmp_path, 'base', 'brokenfm', {'val': vsrc}, VC, log=lambda *_: None)
