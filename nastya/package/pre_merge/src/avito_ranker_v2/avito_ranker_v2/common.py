from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

HOME = Path(os.environ.get('V2_HOME', Path(__file__).resolve().parents[1]))
DATA = Path(os.environ.get('V2_DATA', HOME.parent / 'files' / 'competition'))
STORE = Path(os.environ.get('V2_STORE', HOME / 'store'))
ART = Path(os.environ.get('V2_ART', HOME / 'artifacts'))
VAL_B_DAY = 20720


def art(name: str) -> Path:
    """path of an artifact (creates the artifacts folder)"""
    ART.mkdir(parents=True, exist_ok=True)
    return ART / name


def msk_day(ts: np.ndarray) -> np.ndarray:
    return (ts.astype(np.int64) + 3 * 3600) // 86400


def impression_files(split: str) -> list[str]:
    return sorted(glob.glob(str(DATA / split / 'impressions' / '*.parquet')))


def read_split(split: str, columns=None, files: slice | None = None) -> pl.DataFrame:
    paths = impression_files(split)
    if files is not None:
        paths = paths[files]
    return pl.concat([pl.read_parquet(p, columns=columns) for p in paths])


def emb_table(split: str) -> np.ndarray:
    meta = json.loads((DATA / split / 'item_embeddings' / 'data.meta').read_text())
    return np.memmap(
        DATA / split / 'item_embeddings' / 'data.memmap', dtype=meta['dtype'], mode='r', shape=tuple(meta['shape'])
    )


def ndcg_per_feed(
    feed_id: np.ndarray,
    score: np.ndarray,
    target: np.ndarray,
    seed: int = 0,
    pessimistic: bool = False,
    full_depth: bool = False,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tb = target.astype(np.float64) if pessimistic else rng.random(len(score))
    order = np.lexsort((tb, -score.astype(np.float64), feed_id))
    f, t = feed_id[order], target[order].astype(np.float64)
    starts = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    sizes = np.diff(np.r_[starts, len(f)])
    rank = np.arange(len(f)) - np.repeat(starts, sizes)
    dcg = np.add.reduceat(t / np.log2(rank + 2), starts)
    npos = np.add.reduceat(t, starts).astype(int)
    limit = max(1, int(npos.max())) if full_depth else 30
    disc = np.cumsum(1 / np.log2(np.arange(limit) + 2))
    idcg = np.where(npos > 0, disc[np.clip(npos, 1, limit) - 1], 1.0)
    return np.where(npos > 0, dcg / idcg, 1.0)


def feed_auc(feed_id: np.ndarray, score: np.ndarray, target: np.ndarray) -> float:
    """Mean within-feed AUC over feeds with both classes (ties = 0.5)."""
    df = pl.DataFrame({'f': feed_id, 's': score.astype(np.float64), 't': target.astype(np.int8)})
    df = df.with_columns(r=pl.col('s').rank('average').over('f'), n=pl.len().over('f'), p=pl.col('t').sum().over('f'))
    g = (
        df.filter(pl.col('t') == 1)
        .group_by('f')
        .agg(rs=pl.col('r').sum(), p=pl.col('p').first(), n=pl.col('n').first())
    )
    g = g.filter((pl.col('p') > 0) & (pl.col('p') < pl.col('n')))
    auc = (g['rs'] - g['p'] * (g['p'] + 1) / 2) / (g['p'] * (g['n'] - g['p']))
    return float(auc.mean())
