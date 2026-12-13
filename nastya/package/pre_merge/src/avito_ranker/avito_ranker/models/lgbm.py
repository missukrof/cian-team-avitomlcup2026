from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl


def group_sizes(frame: pl.DataFrame) -> np.ndarray:
    feed = frame["feed_id"].to_numpy()
    if np.any(feed[1:] < feed[:-1]):
        raise ValueError("frame must be sorted by feed_id for group construction")
    return np.diff(np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1, len(feed)])


def matrix(frame: pl.DataFrame, features: list[str]) -> np.ndarray:
    return frame.select(features).to_numpy().astype(np.float32)


@dataclass
class FitResult:
    booster: lgb.Booster
    best_iteration: int
    features: list[str]
    history: dict[str, list[float]]


def fit_ranker(
    train: pl.DataFrame,
    early_stop: pl.DataFrame | None,
    features: list[str],
    params: dict[str, Any],
    weight: np.ndarray | None = None,
    init_model: lgb.Booster | None = None,
    label_col: str = "target",
) -> FitResult:
    p = dict(params)
    num_rounds = int(p.pop("num_rounds", 1000))
    es_rounds = int(p.pop("early_stopping_rounds", 0))
    dtrain = lgb.Dataset(
        matrix(train, features), train[label_col].to_numpy(), group=group_sizes(train), weight=weight,
        feature_name=features, free_raw_data=True,
    )
    valid_sets: list = []
    callbacks: list = []
    record: dict = {}
    if early_stop is not None:
        dvalid = lgb.Dataset(
            matrix(early_stop, features), early_stop[label_col].to_numpy(), group=group_sizes(early_stop), reference=dtrain
        )
        valid_sets = [dvalid]
        callbacks.append(lgb.record_evaluation(record))
        if es_rounds:
            callbacks.append(lgb.early_stopping(es_rounds, verbose=False))
    booster = lgb.train(p, dtrain, num_rounds, valid_sets=valid_sets, callbacks=callbacks, init_model=init_model)
    best = booster.best_iteration or booster.current_iteration()
    history = {k: list(v.values())[0] for k, v in record.items()} if record else {}
    return FitResult(booster, int(best), list(features), history)


def predict(fit: FitResult, frame: pl.DataFrame, overrides: dict[str, float] | None = None) -> np.ndarray:
    """Score rows; `overrides` sets feature columns to constants at inference (e.g. pos=0)."""
    X = matrix(frame, fit.features)
    for name, value in (overrides or {}).items():
        X[:, fit.features.index(name)] = value
    return fit.booster.predict(X, num_iteration=fit.best_iteration)


def fit_regressor(train: pl.DataFrame, features: list[str], params: dict[str, Any], label: np.ndarray) -> FitResult:
    p = {**params, "objective": "regression", "metric": "l2"}
    p.pop("eval_at", None)
    p.pop("lambdarank_truncation_level", None)
    p.pop("early_stopping_rounds", None)
    num_rounds = int(p.pop("num_rounds", 500))
    dtrain = lgb.Dataset(matrix(train, features), label, feature_name=features, free_raw_data=True)
    booster = lgb.train(p, dtrain, num_rounds)
    return FitResult(booster, num_rounds, list(features), {})
