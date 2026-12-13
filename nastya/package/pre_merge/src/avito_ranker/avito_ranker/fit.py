from __future__ import annotations

import csv
import gc
import time
from pathlib import Path

from typing import Callable

import lightgbm as lgb
import numpy as np
import polars as pl

from .config import Config
from .data import feature_table, feature_table_exists
from .experiments import LOG_COLUMNS, split_val
from .features import feature_names
from .metrics import evaluate
from .positions import add_pos_rel, fill_positions, fill_values, predict_marginal

META_COLUMNS = ['feed_id', 'item_id', 'target']


def load_matrix(
    path: Path | list[Path], features: list[str], chunk_rows: int = 2_000_000
) -> tuple[np.ndarray, pl.DataFrame]:
    lf = pl.scan_parquet(path)
    n = lf.select(pl.len()).collect().item()
    X = np.empty((n, len(features)), np.float32)
    for off in range(0, n, chunk_rows):
        part = add_pos_rel(lf.slice(off, chunk_rows).collect())
        X[off : off + part.height] = part.select(features).to_numpy()
        del part
    meta = lf.select(META_COLUMNS).collect()
    return X, meta


class _Fitted:
    """What fit_big needs from a trained model, backend-agnostic."""

    def __init__(self, predict: Callable[[np.ndarray], np.ndarray], best: int, save: Callable[[Path], None]):
        self.predict, self.best, self.save = predict, best, save


class LightGBMBackend:
    ext = '.txt'

    def __init__(self, params: dict):
        self.params = dict(params)
        self.num_rounds = int(self.params.pop('num_rounds', 1000))
        self.es_rounds = int(self.params.pop('early_stopping_rounds', 0))

    def build(self, X, y, feed, Xes, yes, feed_es, features):
        self.dtrain = lgb.Dataset(X, y, group=_sizes(feed), feature_name=features, free_raw_data=True).construct()
        self.dvalid = lgb.Dataset(Xes, yes, group=_sizes(feed_es), reference=self.dtrain)

    def train(self, seed: int) -> _Fitted:
        callbacks = [lgb.early_stopping(self.es_rounds, verbose=False)] if self.es_rounds else []
        booster = lgb.train(
            {**self.params, 'seed': seed}, self.dtrain, self.num_rounds, valid_sets=[self.dvalid], callbacks=callbacks
        )
        best = booster.best_iteration or booster.current_iteration()
        return _Fitted(
            lambda X: booster.predict(X, num_iteration=best),
            int(best),
            lambda p: booster.save_model(str(p), num_iteration=best),
        )


class CatBoostBackend:
    ext = '.cbm'

    def __init__(self, params: dict):
        self.params = {'loss_function': 'YetiRank', 'eval_metric': 'NDCG:top=300', 'verbose': 0, **params}
        self.es_rounds = int(self.params.pop('early_stopping_rounds', 0))

    def build(self, X, y, feed, Xes, yes, feed_es, features):
        from catboost import Pool

        self.train_pool = Pool(X, y, group_id=feed, feature_names=list(features))
        self.valid_pool = Pool(Xes, yes, group_id=feed_es, feature_names=list(features))

    def train(self, seed: int) -> _Fitted:
        from catboost import CatBoostRanker

        model = CatBoostRanker(**self.params, random_seed=seed)
        model.fit(
            self.train_pool, eval_set=self.valid_pool, early_stopping_rounds=self.es_rounds or None, use_best_model=True
        )
        best = model.get_best_iteration()
        best = int(best) + 1 if best is not None else int(model.tree_count_)
        return _Fitted(model.predict, best, lambda p: model.save_model(str(p)))


BACKENDS = {'lightgbm': (LightGBMBackend, 'lgbm'), 'catboost': (CatBoostBackend, 'catboost')}


def _sizes(feed: np.ndarray) -> np.ndarray:
    if np.any(feed[1:] < feed[:-1]):
        raise ValueError('rows must be sorted by feed_id')
    return np.diff(np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1, len(feed)])


def _append_log(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open('a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def fit_big(
    cfg: Config, seeds: list[int], label: str = 'E2R_big', chunk_rows: int = 2_000_000, backend: str = 'lightgbm'
) -> list[dict]:
    art = cfg.paths.artifacts
    cls, section = BACKENDS[backend]
    params = getattr(cfg, section)
    if not params:
        raise ValueError(f'config has no `{section}:` section needed by backend {backend}')
    be = cls(params)
    (art / 'models').mkdir(exist_ok=True)
    (art / 'scores').mkdir(exist_ok=True)
    features = feature_names(cfg.features) + ['pos', 'pos_rel']
    fills = fill_values(features, cfg.pos_fill_values, cfg.pos_rel_fill_values)

    t = time.time()
    X, meta = load_matrix(feature_table(art, 'train'), features, chunk_rows)
    feed = meta['feed_id'].to_numpy()
    print(
        f'train matrix {X.shape[0]:,} x {X.shape[1]} ({X.nbytes / 2**30:.1f} GB), feeds {meta["feed_id"].n_unique():,}, '
        f'backend {backend}, {time.time() - t:.0f}s',
        flush=True,
    )
    val_a_ft, val_a_es, val_b = split_val(pl.read_parquet(feature_table(art, 'val')), cfg.validation)
    test = pl.read_parquet(feature_table(art, 'test')) if feature_table_exists(art, 'test') else None
    es = fill_positions(val_a_es, features, fills[0])

    be.build(
        X,
        meta['target'].to_numpy(),
        feed,
        es.select(features).to_numpy().astype(np.float32),
        es['target'].to_numpy(),
        es['feed_id'].to_numpy(),
        features,
    )
    del X
    gc.collect()

    rows, preds_b, preds_a = [], [], []
    for seed in seeds:
        t = time.time()
        fitted = be.train(seed)
        best = fitted.best
        predict = lambda f: fitted.predict(f.select(features).to_numpy().astype(np.float32))
        sb = predict_marginal(predict, val_b, features, fills)
        sa = predict_marginal(predict, val_a_ft, features, fills)
        preds_b.append(sb)
        preds_a.append(sa)
        variant = f's{seed}'
        fitted.save(art / 'models' / f'{label}_{variant}{be.ext}')
        for name, frame in (('val', pl.concat([val_a_ft, val_a_es, val_b])), ('test', test)):
            if frame is None:
                continue
            s = predict_marginal(predict, frame, features, fills)
            frame.select('feed_id', 'item_id').with_columns(pl.Series('score', s, dtype=pl.Float32)).write_parquet(
                art / 'scores' / f'{label}_{variant}_{name}.parquet'
            )
        rows.append(_report(art, label, variant, best, sa, sb, val_a_ft, val_b, meta, time.time() - t, backend))
        del fitted
        gc.collect()
    if len(seeds) > 1:
        rows.append(
            _report(
                art,
                label,
                'seed_avg',
                0,
                np.mean(preds_a, 0),
                np.mean(preds_b, 0),
                val_a_ft,
                val_b,
                meta,
                0.0,
                f'{backend}: mean score over seeds {seeds}',
            )
        )
    return rows


def _report(art, label, variant, best, sa, sb, val_a_ft, val_b, meta, seconds, notes) -> dict:
    mb, ma = evaluate(val_b, sb), evaluate(val_a_ft, sa)
    row = {
        'exp': label,
        'variant': variant,
        'train_rows': meta.height,
        'train_feeds': meta['feed_id'].n_unique(),
        'best_iter': int(best),
        'val_a_ft': round(ma['ndcg'], 5),
        'val_b': round(mb['ndcg'], 5),
        'val_b_se': round(mb['se'], 5),
        'seconds': round(seconds, 1),
        'notes': notes,
    }
    _append_log(art / 'experiments.csv', row)
    print(
        f'[{label}/{variant}] val-B {mb["ndcg"]:.5f} ± {mb["se"]:.4f}  val-A-ft {ma["ndcg"]:.5f}  iter {best}  {seconds:.0f}s',
        flush=True,
    )
    return row
