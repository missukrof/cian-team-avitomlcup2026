from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from .config import Config
from .data import feature_table, feature_table_exists

SPLITS = ('val', 'test')


@dataclass
class RescoreResult:
    label: str
    kind: str
    fills: list[float]
    val_a_ft: float | None
    val_b: float | None
    val_b_se: float | None
    files: dict[str, Path]
    seconds: float


def parse_fills(text: str | None) -> list[float] | None:
    if not text:
        return None
    fills = [float(v) for v in text.split(',') if v.strip()]
    if not fills:
        raise ValueError('empty --fills')
    return fills


def default_label(path: Path, fills: list[float]) -> str:
    return f'{path.stem}_r{len(fills)}'


def model_kind(path: Path) -> str:
    kinds = {'.txt': 'lightgbm', '.cbm': 'catboost', '.pt': 'nn'}
    if path.suffix not in kinds:
        raise ValueError(
            f'unknown model type {path.suffix!r}: expected .txt (LightGBM), .cbm (CatBoost) or .pt (nn-train)'
        )
    return kinds[path.suffix]


def _log(
    cfg: Config, label: str, kind: str, res: dict, n_fills: int, fills: list[float], source: Path, seconds: float
) -> None:
    from .fit import _append_log

    cfg.paths.artifacts.mkdir(parents=True, exist_ok=True)
    _append_log(
        cfg.paths.artifacts / 'experiments.csv',
        {
            'exp': label,
            'variant': 'rescore',
            'train_rows': '',
            'train_feeds': '',
            'best_iter': '',
            'val_a_ft': round(res['val_a_ft'], 5),
            'val_b': round(res['val_b'], 5),
            'val_b_se': round(res['val_b_se'], 5),
            'seconds': round(seconds, 1),
            'notes': f'{kind} {source.name}; {n_fills} fills {fills}',
        },
    )


def _gbdt_predictor(path: Path, kind: str):
    if kind == 'lightgbm':
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(path))
        return booster.feature_name(), booster.predict
    from catboost import CatBoostRanker

    model = CatBoostRanker()
    model.load_model(str(path))
    return list(model.feature_names_), model.predict


def rescore_gbdt(
    cfg: Config,
    path: Path,
    fills: list[float] | None,
    splits: tuple[str, ...],
    label: str | None = None,
    out_dir: Path | None = None,
) -> RescoreResult:
    from .experiments import split_val
    from .metrics import evaluate
    from .positions import fill_values, predict_marginal

    t = time.time()
    kind = model_kind(path)
    features, predict = _gbdt_predictor(path, kind)
    fills = fills if fills is not None else fill_values(features, cfg.pos_fill_values, cfg.pos_rel_fill_values)
    label = label or default_label(path, fills)
    art = cfg.paths.artifacts
    out_dir = out_dir or art / 'scores'
    out_dir.mkdir(parents=True, exist_ok=True)
    score = lambda f: predict(f.select(features).to_numpy().astype(np.float32))
    files, res = {}, {'val_a_ft': None, 'val_b': None, 'val_b_se': None}
    for split in splits:
        if not feature_table_exists(art, split):
            if split == 'test':
                continue
            raise FileNotFoundError(f'no features_{split} table in {art}')
        table = feature_table(art, split)
        frame = pl.read_parquet(table)
        missing = [c for c in features if c not in frame.columns and c not in ('pos', 'pos_rel')]
        if missing:
            raise ValueError(
                f'{table} lacks model features {missing[:5]}... (use the config the model was trained with)'
            )
        if split == 'val':
            ft, es, vb = split_val(frame, cfg.validation)
            frame = pl.concat([ft, es, vb])
        s = predict_marginal(score, frame, features, fills)
        if split == 'val':
            ma, mb = evaluate(ft, s[: ft.height]), evaluate(vb, s[ft.height + es.height :])
            res = {'val_a_ft': ma['ndcg'], 'val_b': mb['ndcg'], 'val_b_se': mb['se']}
        files[split] = out_dir / f'{label}_{split}.parquet'
        frame.select('feed_id', 'item_id').with_columns(pl.Series('score', s, dtype=pl.Float32)).write_parquet(
            files[split]
        )
    seconds = time.time() - t
    if res['val_b'] is not None:
        _log(cfg, label, kind, res, len(fills), fills, path, seconds)
    return RescoreResult(label, kind, fills, res['val_a_ft'], res['val_b'], res['val_b_se'], files, seconds)


def masked_columns_of(hp: dict, columns: list[str], mask_regex: str | None, checkpoint: Path) -> list[str]:
    if 'masked' in hp:
        if mask_regex:
            given = [c for c in columns if re.search(mask_regex, c)]
            if sorted(given) != sorted(hp['masked']):
                raise ValueError(f'--mask-features selects {given}, but the checkpoint was trained with {hp["masked"]}')
        return list(hp['masked'])
    masked = [c for c in columns if re.search(mask_regex, c)] if mask_regex else []
    if '_masked' in checkpoint.stem and not masked:
        raise ValueError(
            f'{checkpoint.name} was trained with masked features but the checkpoint does not record them: pass '
            f'the same --mask-features regex as in nn-train'
        )
    if masked and '_masked' not in checkpoint.stem:
        raise ValueError(f'--mask-features given, but {checkpoint.name} was not trained with a mask')
    return masked


def rescore_nn(
    cfg: Config,
    path: Path,
    fills: list[float] | None,
    splits: tuple[str, ...],
    label: str | None,
    nn_cfg: dict,
    mask_regex: str | None = None,
    hist_suffix: str | None = None,
    batch_feeds: int = 32,
    amp: bool = False,
    prefetch: int = 0,
    extra_tag: str | None = None,
) -> RescoreResult:
    from .experiments import split_val
    from .nn.feeds import FeedStore
    from .nn.histories import HistoryStore
    from .nn.pretrain import pick_device
    from .nn.ranker import FeedBatcher, load_ranker_checkpoint, ndcg_of, ranker_from_hparams, score_store, scores_frame

    t = time.time()
    out = nn_cfg['out_dir']
    hp, state = load_ranker_checkpoint(path)
    fills = fills if fills is not None else [float(v) for v in cfg.pos_rel_fill_values]
    label = label or default_label(path, fills)
    suffix = hp.get('hist_suffix', '') if hist_suffix is None else hist_suffix
    history = bool(hp.get('history', False))
    dev = pick_device(nn_cfg['device'])
    files, res = {}, {'val_a_ft': None, 'val_b': None, 'val_b_se': None}
    model = None
    for split in splits:
        feeds_path = out / f'feeds_{split}.npz'
        if not feeds_path.exists():
            if split == 'test':
                continue
            raise FileNotFoundError(feeds_path)
        from .nn.extra import attach_extra

        store = attach_extra(FeedStore.load(feeds_path), out, split, hp.get('extra', []), extra_tag)
        if store.columns != list(hp['columns']):
            raise ValueError(
                f"{feeds_path} columns differ from the checkpoint's: wrong config / nn out_dir for {path.name}"
            )
        hist = HistoryStore.load(out / f'hist_{split}{suffix}.npz') if history else None
        if model is None:
            masked = masked_columns_of(hp, store.columns, mask_regex, path)
            model = ranker_from_hparams(hp, state, hist.max_len if history else None).to(dev).eval()
        if hp.get('cv_bias'):
            from .nn.attn_bias import attach_cv_bias

            attach_cv_bias(store, out, split, suffix, hist.max_len)
        if hp.get('sid'):
            from .extras.semantic_id import attach_sid

            attach_sid(store, out, split)
        batcher = FeedBatcher(
            store, dev, hist, masked, release_host=True, cv_bias=bool(hp.get('cv_bias')), sid=bool(hp.get('sid'))
        )
        scores = score_store(model, batcher, None, fills, batch_feeds=batch_feeds, amp=amp, prefetch=prefetch)
        if split == 'val':
            per_feed = pl.DataFrame({'feed_id': store.feed_id, 'day': store.day})
            ft, _, vb = split_val(per_feed, cfg.validation)
            ia = np.flatnonzero(np.isin(store.feed_id, ft['feed_id'].to_numpy()))
            ib = np.flatnonzero(np.isin(store.feed_id, vb['feed_id'].to_numpy()))
            (a, _), (b, b_se) = ndcg_of(store, ia, scores), ndcg_of(store, ib, scores)
            res = {'val_a_ft': a, 'val_b': b, 'val_b_se': b_se}
        files[split] = out / f'{label}_{split}.parquet'
        scores_frame(store, scores).write_parquet(files[split])
        del batcher, store, hist
    seconds = time.time() - t
    if res['val_b'] is not None:
        _log(cfg, label, 'nn', res, len(fills), fills, path, seconds)
    return RescoreResult(label, 'nn', fills, res['val_a_ft'], res['val_b'], res['val_b_se'], files, seconds)
