from __future__ import annotations

import numpy as np
import polars as pl

POSITION_FEATURES = ('pos', 'pos_rel')


def uses_positions(features: list[str]) -> list[str]:
    return [f for f in POSITION_FEATURES if f in features]


def fill_positions(frame: pl.DataFrame, features: list[str], value: float) -> pl.DataFrame:
    used = uses_positions(features)
    if not used:
        return frame
    if 'pos_rel' in used:
        rel = pl.lit(float(value), dtype=pl.Float32)
        pos = (rel * (pl.col('M') - 1)).round(0).cast(pl.Float32)
        cols = [rel.alias('pos_rel')] + ([pos.alias('pos')] if 'pos' in used else [])
    else:
        cols = [pl.lit(float(value), dtype=pl.Float32).alias('pos')]
    return frame.with_columns(cols)


def add_pos_rel(frame: pl.DataFrame) -> pl.DataFrame:
    """Train-side relative position from the real `pos` and the feed length."""
    return frame.with_columns(
        pl.col('pos').cast(pl.Float32),
        (pl.col('pos') / (pl.col('M') - 1).clip(1)).cast(pl.Float32).alias('pos_rel'),
    )


LEGACY_REL_FILLS = [0.0, 0.1, 0.25, 0.5, 0.75]
UNIFORM_REL_FILLS = [0.0, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0]


def fill_values(features: list[str], pos_fill_values: list, pos_rel_fill_values: list) -> list[float]:
    """The list of constants to marginalise over for this model (empty when it has no position features)."""
    used = uses_positions(features)
    if not used:
        return []
    return [float(v) for v in (pos_rel_fill_values if 'pos_rel' in used else pos_fill_values)]


def predict_marginal(predict_fn, frame: pl.DataFrame, features: list[str], fills: list[float]) -> np.ndarray:
    if not fills:
        return predict_fn(frame)
    return np.mean([predict_fn(fill_positions(frame, features, v)) for v in fills], axis=0)
