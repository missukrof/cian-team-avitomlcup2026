import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gbv import train_gbv as G


def synth(seed=0, nf=600, d=12):
    rng = np.random.default_rng(seed)
    M = rng.integers(8, 30, nf).astype(np.int64)
    n = int(M.sum())
    X = rng.normal(size=(n, d)).astype(np.float32)
    w = rng.normal(size=d)
    code = np.repeat(np.arange(nf), M)
    util = X @ w + rng.gumbel(size=n) * 2.0
    y = np.zeros(n, np.int64)
    starts = np.r_[0, np.cumsum(M)]
    for i in range(nf):
        y[starts[i] + np.argmax(util[starts[i] : starts[i + 1]])] = 1
    return X, y, M, code


def make_D(seed=0):
    X, y, M, _ = synth(seed)
    Xv, yv, Mv, _ = synth(seed + 1, nf=200)
    Xt, _, Mt, _ = synth(seed + 2, nf=150)
    rng = np.random.default_rng(seed)
    nfv, nft = len(Mv), len(Mt)
    return dict(
        X_tr=X,
        y_tr=y,
        M_tr=M,
        fold0=rng.random(len(M)) < 0.5,
        X_val=dict(val=Xv, val_k4=Xv + 0.01, val_k7=Xv + 0.02),
        y_val=yv.astype(np.float32),
        M_val=Mv,
        fid_val=np.arange(1000, 1000 + nfv),
        uid_val=np.arange(1, nfv + 1),
        item_val=np.arange(int(Mv.sum())) + 5,
        ts_val=np.arange(nfv),
        X_te=Xt,
        M_te=Mt,
        fid_te=np.arange(5000, 5000 + nft),
        item_te=np.arange(int(Mt.sum())) + 9,
    )


def test_inject_keeps_feeds_and_adds_only_negatives():
    X, y, M, _ = synth(3, nf=50)
    Xf, yf, Mf = G.inject(X, y, M, 16, 7)
    k = np.minimum(16, np.maximum(4, M // 3))
    assert np.array_equal(Mf, M + k) and len(yf) == len(y) + k.sum() and yf.sum() == y.sum()
    s, sf = np.r_[0, np.cumsum(M)], np.r_[0, np.cumsum(Mf)]
    for i in (0, 17, 49):
        assert (
            np.array_equal(Xf[sf[i] : sf[i] + M[i]], X[s[i] : s[i + 1]]) and (yf[sf[i] + M[i] : sf[i + 1]] == 0).all()
        )
    assert G.inject(X, y, M, 0, 7)[0] is X


def test_rows_of_matches_loops():
    M = np.array([3, 1, 4, 2])
    st = np.r_[0, np.cumsum(M)]
    assert G.rows_of(st, np.array([2, 0])).tolist() == [4, 5, 6, 7, 0, 1, 2]


@pytest.mark.parametrize('name', list(G.ORDER))
def test_variant_fits_and_writes_member_files(tmp_path, name):
    D = make_D()
    a = SimpleNamespace(jobs=2, trees=40, es=20, mlp_epochs=3, device='cpu')
    res = G.run_variant(name, G.VARIANTS[name], D, tmp_path, 't', a)
    assert res['metrics']['val'] > 0.40, res
    for k in ('val', 'val_k4', 'val_k7', 'test'):
        df = pl.read_parquet(tmp_path / f't_{name}_{k}.parquet')
        assert df.columns == ['feed_id', 'item_id', 'score'] and df['score'].is_finite().all()
        assert df.height == (int(D['M_te'].sum()) if k == 'test' else int(D['M_val'].sum()))
    again = G.run_variant(name, G.VARIANTS[name], D, tmp_path, 't', a)
    assert again['metrics'] == res['metrics'] and 'fit' not in D
