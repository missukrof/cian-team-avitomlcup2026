from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

NAMES = (
    [f'f{i}' for i in range(1, 6)]
    + [n for i in range(1, 6) for n in (f'f{i}_pf', f'f{i}_pc', f'f{i}_dm', f'f{i}_dcmax')]
    + ['share', 'logM', 'ncat_r', 'cf3_rank_r', 'cf3_top']
)


def feats_batch(f: np.ndarray, cat: np.ndarray, cv: np.ndarray) -> np.ndarray:
    x = f.astype(np.float64)
    V = cv[:, :, None] & cv[:, None, :]
    SC = V & (cat[:, :, None] == cat[:, None, :])
    n = np.maximum(cv.sum(1, keepdims=True), 1).astype(np.float64)
    mc = np.maximum(SC.sum(2), 1).astype(np.float64)
    cols = [x[..., k] for k in range(5)]
    with np.errstate(invalid='ignore', divide='ignore'):
        for k in range(5):
            v = x[..., k]
            lt = v[:, None, :] < v[:, :, None]
            eq = v[:, None, :] == v[:, :, None]
            r_f = (lt & V).sum(2) + ((eq & V).sum(2) + 1) / 2
            r_c = (lt & SC).sum(2) + ((eq & SC).sum(2) + 1) / 2
            mean = (v * cv).sum(1, keepdims=True) / n
            cmax = np.where(SC, v[:, None, :], -np.inf).max(2)
            cols += [(r_f - 0.5) / n, (r_c - 0.5) / mc, v - mean, v - cmax]
        w = cv / mc
        ncat = np.round(w.sum(1, keepdims=True))

        cm = np.where(SC, x[..., 2][:, None, :], 0.0).sum(2) / mc
        gt = ((cm[:, None, :] > cm[:, :, None]) * w[:, None, :]).sum(2)
        eqc = ((cm[:, None, :] == cm[:, :, None]) * w[:, None, :]).sum(2)
        cf3_rank = np.round((gt + (eqc + 1) / 2) * 2) / 2
        cols += [
            mc / n,
            np.broadcast_to(np.log(n) / np.log(300), mc.shape),
            np.broadcast_to(ncat / n, mc.shape),
            (cf3_rank - 1) / np.maximum(ncat, 1),
            (cf3_rank == 1).astype(np.float64),
        ]
    X = np.stack(cols, -1)
    X[~cv] = 0.0
    return X.astype(np.float16).astype(np.float32)


def build_feats(d: Path, log=print) -> np.ndarray:
    t0 = time.time()
    fe = np.load(d / 'feeds.npz')
    c = np.load(d / 'cand.npz')
    M = np.diff(fe['c_off'])
    fidx = np.repeat(np.arange(len(M)), M)

    df = pl.DataFrame(
        {
            'r': np.arange(len(fidx)),
            'g': fidx,
            'cat': c['cat'],
            **{f'f{i + 1}': c['f'][:, i].astype(np.float64) for i in range(5)},
        }
    )
    df = df.with_columns(M=pl.len().over('g'), mc=pl.len().over('g', 'cat'), ncat=pl.col('cat').n_unique().over('g'))
    ex = []
    for i in range(1, 6):
        f = f'f{i}'
        ex += [
            ((pl.col(f).rank('average').over('g') - 0.5) / pl.col('M')).alias(f'{f}_pf'),
            ((pl.col(f).rank('average').over('g', 'cat') - 0.5) / pl.col('mc')).alias(f'{f}_pc'),
            (pl.col(f) - pl.col(f).mean().over('g')).alias(f'{f}_dm'),
            (pl.col(f) - pl.col(f).max().over('g', 'cat')).alias(f'{f}_dcmax'),
        ]
    df = df.with_columns(ex)

    cat_f3 = df.group_by('g', 'cat').agg(cf3=pl.col('f3').mean())
    cat_f3 = cat_f3.with_columns(cf3_rank=pl.col('cf3').rank('average', descending=True).over('g'))
    df = df.join(cat_f3.select('g', 'cat', 'cf3_rank'), on=['g', 'cat'], how='left').sort('r')
    df = df.with_columns(
        share=pl.col('mc') / pl.col('M'),
        logM=(pl.col('M').log() / np.log(300)),
        ncat_r=pl.col('ncat') / pl.col('M'),
        cf3_rank_r=(pl.col('cf3_rank') - 1) / pl.col('ncat').clip(1, None),
        cf3_top=(pl.col('cf3_rank') == 1).cast(pl.Float32),
    )
    X = df.select(NAMES).to_numpy().astype(np.float16)
    np.save(d / 'xc.npy', X)
    (d / 'xc_names.txt').write_text('\n'.join(NAMES))
    log(f'{d.name}: candidate features {X.shape} ({time.time() - t0:.0f}s)')
    return X
