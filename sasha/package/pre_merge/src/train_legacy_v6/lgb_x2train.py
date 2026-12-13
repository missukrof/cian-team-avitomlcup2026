"""Новый член LGB с «будущим из train» (09.11, cpu2): аналог X2-train для бустинга. LightGBM lambdarank на подмножестве train дней 11–13
(40 % лент, cup/make_x2train.py): признаки settf9 (X int8 / 32, 204 столбца) + X2 прореженный (54: признаки M1 на пуле 2,8 % лент + флаги NaN,
tte = min(tte, 96)/96 − 1) + категория. Ранняя остановка — 10 % лент подмножества (hash seed 31), метрика ndcg@1000 (≈ полный NDCG ленты).
Параметры — как у lgb_big_bi (127 листьев, lr 0,05, min_data 1000, ff / bagging 0,8, l2 10, усечение 300).
Предсказание: val (X settf9F + X2 x2m1e nat и th) и test (X2 x2m1e nat), сырой скор → <out>/{val_nat,val_th,test}.npy, модель, json.
python cup/lgb_x2train.py --sub ./tmp/akr_cup/x2train/sub --x2 train_X2_thin.npy --vt <settf9F> --x2e <x2m1e> --out ./tmp/akr_cup/lgbx2tr
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def load_split(xdir, x2path, split, cat_name=None):
    X = np.load(Path(xdir) / f'{split}_X.npy', mmap_mode='r')
    X2 = np.load(x2path, mmap_mode='r')
    assert len(X) == len(X2), (split, len(X), len(X2))
    cat = np.load(Path(xdir) / f'{split}_cat.npy').astype(np.float32)
    out = np.empty((len(X), X.shape[1] + X2.shape[1] + 1), np.float32)
    for s in range(0, len(X), 2_000_000):
        e = min(s + 2_000_000, len(X))
        out[s:e, : X.shape[1]] = np.asarray(X[s:e], np.float32) / (32.0 if X.dtype == np.int8 else 1.0)
        out[s:e, X.shape[1] : -1] = np.asarray(X2[s:e], np.float32)
    out[:, -1] = cat
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sub', default='./tmp/akr_cup/x2train/sub')
    ap.add_argument('--x2', default='train_X2_thin.npy')
    ap.add_argument('--vt', required=True, help='каталог settf9F (val_X, val_cat, test_X, test_cat)')
    ap.add_argument('--x2e', required=True, help='каталог x2m1e (nat/val_X2, th/val_X2, nat/test_X2)')
    ap.add_argument('--out', default='./tmp/akr_cup/lgbx2tr')
    ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--rounds', type=int, default=3000)
    a = ap.parse_args()
    import lightgbm as lgb

    O = Path(a.out)
    O.mkdir(parents=True, exist_ok=True)
    S = Path(a.sub)
    off = np.load(S / 'train_off.npy')
    feed = np.load(S / 'train_feed.npy')
    y = (np.load(S / 'train_y.npy') > 0).astype(np.float32)
    X = load_split(S, S / a.x2, 'train')
    n = np.diff(off)
    va_feed = (pl.Series(feed.astype(np.uint64)).hash(seed=31) % 10).to_numpy() == 0
    va_rows = np.repeat(va_feed, n)
    log('train', X.shape, 'feeds', len(feed), 'val feeds', int(va_feed.sum()), 'pos', float(y.mean()))
    nf = X.shape[1]
    params = dict(
        objective='lambdarank',
        metric='ndcg',
        eval_at=[1000],
        num_leaves=127,
        min_data_in_leaf=1000,
        learning_rate=0.05,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=10.0,
        lambdarank_truncation_level=300,
        max_bin=255,
        num_threads=a.threads,
        verbosity=-1,
        seed=0,
    )
    dtr = lgb.Dataset(X[~va_rows], y[~va_rows], group=n[~va_feed], categorical_feature=[nf - 1], free_raw_data=True)
    dva = lgb.Dataset(X[va_rows], y[va_rows], group=n[va_feed], categorical_feature=[nf - 1], reference=dtr)
    del X
    t0 = time.time()
    m = lgb.train(
        params,
        dtr,
        a.rounds,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)],
    )
    log('trained', m.best_iteration, 's', round(time.time() - t0), 'best', m.best_score)
    m.save_model(str(O / 'model.txt'))
    imp = m.feature_importance('gain')
    E = Path(a.x2e)
    res = {
        'best_iter': m.best_iteration,
        'best_score': {k: dict(v) for k, v in m.best_score.items()},
        'x2_gain_share': round(float(imp[204 : 204 + 54].sum() / imp.sum()), 4),
        's': round(time.time() - t0),
    }
    for name, split, x2p in (
        ('val_nat', 'val', E / 'nat/val_X2.npy'),
        ('val_th', 'val', E / 'th/val_X2.npy'),
        ('test', 'test', E / 'nat/test_X2.npy'),
    ):
        Z = load_split(a.vt, x2p, split)
        p = m.predict(Z, num_iteration=m.best_iteration, num_threads=a.threads)
        np.save(O / f'{name}.npy', p.astype(np.float32))
        log('pred', name, len(p))
    (O / 'lgb_x2train.json').write_text(json.dumps(res, indent=1))
    log('LGBX2TR_DONE', json.dumps(res))


if __name__ == '__main__':
    main()
