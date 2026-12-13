"""Final submission from saved predictions: my part, f5 correction, anchors, networks and student pools.

Rows are those of test_v1_K. The order of operations follows the source builders (build5.py, build11.py,
agy/build_subs.py), so the scores are bit-identical to the submitted files; the steps are in docs/FINAL.md.
"""

import hashlib
import importlib.util
import json
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .layout import FinalLayout


logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[3]
WORLD_FEATS_SOURCE = REPO / 'vendor/source_snapshot/fresh/fresh_1113/src/f5corr.py'
SUPER_FEATS_SOURCE = REPO / 'vendor/source_snapshot/fresh12/agy/train_f5corr_super.py'
Z_EPS = 1e-12
MOSCOW_SHIFT = 10_800
SECONDS_PER_DAY = 86_400
SECONDS_PER_HOUR = 3600.0
PURE_FEATURES = 19
PREDICT_THREADS = 4
MD5_BLOCK = 1 << 24
REQUIRED_CONFIG_KEYS = ('name', 'heads', 'constants', 'reference')
INPUT_FILES = ('f5corr_model', 'anchor', 'future_anchor', 'sample_submission')
INPUT_FOLDERS = (
    'fresh_data',
    'f5corr_models',
    'pool_scores',
    'ranker_flat',
    'ranker_predictions',
    'cadg_predictions',
    'zero_predictions',
)
OVERRIDE_FILES = ('f2_eq46_test', 'f2_eq46_stack_test')
CLAMP_Z_EPS = 1e-6


def md5(path: Path) -> str:
    """md5 of a file, read in blocks."""
    digest = hashlib.md5()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(MD5_BLOCK), b''):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    """Final manifest; it must name the output, the heads, the constants and the reference numbers."""
    config = json.loads(path.read_text())
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise KeyError(f'{path} lacks {missing}')
    return config


def split_head(entry: str) -> tuple[str, str]:
    """'run:tag' -> (run, tag); the tag is 'best' when absent."""
    run, tag = [*entry.split(':'), 'best'][:2]
    return run, tag


class Feeds:
    """Contiguous feed blocks of the test rows (test_v1_K[:, 0])."""

    def __init__(self, feed_index: np.ndarray) -> None:
        self.starts = np.r_[0, np.flatnonzero(np.diff(feed_index)) + 1]
        self.sizes = np.diff(np.r_[self.starts, len(feed_index)])
        self.feed_of_row = np.repeat(np.arange(len(self.starts)), self.sizes)

    def z(self, values: np.ndarray) -> np.ndarray:
        """Per-feed (x - mean) / (population sd + 1e-12), as in build5.py."""
        values = np.asarray(values, dtype=np.float64)
        means = np.add.reduceat(values, self.starts) / self.sizes
        centered = values - means[self.feed_of_row]
        spread = np.sqrt(np.add.reduceat(centered * centered, self.starts) / self.sizes)
        return centered / (spread[self.feed_of_row] + Z_EPS)

    def z_clamped(self, values: np.ndarray, eps: float = CLAMP_Z_EPS) -> np.ndarray:
        """Per-feed (x - mean) / max(population sd, eps), as in c46a and WarmC_p9_v33."""
        values = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        means = np.add.reduceat(values, self.starts) / self.sizes
        centered = values - means[self.feed_of_row]
        spread = np.sqrt(np.add.reduceat(centered * centered, self.starts) / self.sizes)
        return centered / np.maximum(spread[self.feed_of_row], eps)

    def constant_feeds(self, values: np.ndarray) -> int:
        """Count multi-candidate feeds whose score min equals max."""
        arr = np.asarray(values, dtype=np.float32)
        return sum(
            1
            for start, size in zip(self.starts, self.sizes)
            if size > 1 and float(arr[start : start + size].max()) == float(arr[start : start + size].min())
        )

    def spread(self, values: np.ndarray) -> np.ndarray:
        """Population sd of the feed of every row: the weight of the networks in build11.py."""
        means = np.add.reduceat(values, self.starts) / self.sizes
        spread = np.sqrt(np.add.reduceat((values - means[self.feed_of_row]) ** 2, self.starts) / self.sizes)
        return spread[self.feed_of_row]


@dataclass(frozen=True)
class Rows:
    """Test rows in test_v1_K order: keys (feed index, item id), feed ids, feeds and the feeds with a known future."""

    keys: np.ndarray
    feed_ids: np.ndarray
    feeds: Feeds
    future: np.ndarray


def load_rows(data: Path) -> Rows:
    """test_v1_K rows, checked against the flat test rows."""
    keys = np.load(data / 'feat/test_v1_K.npy')
    if not (keys[:, 1] == np.load(data / 'test/c_item_id.npy')).all():
        raise ValueError('test_v1_K item ids differ from test/c_item_id.npy')
    return Rows(
        keys=keys,
        feed_ids=np.load(data / 'test/feed_id.npy')[keys[:, 0]].astype(np.int32),
        feeds=Feeds(keys[:, 0]),
        future=np.load(data / 'leak/test_hasf.npy')[keys[:, 0]],
    )


def align(rows: Rows, feed_ids: np.ndarray, item_ids: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Values given by (feed_id, item_id) pairs in test_v1_K order; every test row must be among the pairs."""
    import polars as pl  # noqa: PLC0415 - polars of layout.python_path, absent in the CPU checks

    keys = pl.DataFrame({'feed_id': rows.feed_ids, 'item_id': rows.keys[:, 1].astype(np.int32)}).with_row_index('row')
    table = pl.DataFrame({'feed_id': feed_ids.astype(np.int32), 'item_id': item_ids.astype(np.int32), 'value': values})
    joined = keys.join(table, on=['feed_id', 'item_id'], how='left', validate='1:1').sort('row')
    if joined['value'].null_count():
        raise ValueError('test rows are missing among the pairs')
    return joined['value'].to_numpy()


def parquet_z(path: Path, rows: Rows) -> np.ndarray:
    """Per-feed z of a parquet (feed_id, item_id, score): an anchor or a pool of students."""
    import polars as pl  # noqa: PLC0415

    table = pl.read_parquet(path, columns=['feed_id', 'item_id', 'score'])
    scores = align(rows, table['feed_id'].to_numpy(), table['item_id'].to_numpy(), table['score'].to_numpy())
    return rows.feeds.z(scores.astype(np.float64))


def ranker_pool_z(layout: FinalLayout, pool: dict[str, Any], rows: Rows) -> np.ndarray:
    """z of the sum of per-feed z of ranker students, whose predictions follow the rows of the ranker flat split."""
    import polars as pl  # noqa: PLC0415

    flat = layout.require('ranker_flat')
    feeds = pl.read_parquet(flat / 'feeds.parquet', columns=['fidx', 'feed_id']).sort('fidx')
    feed_ids = feeds['feed_id'].to_numpy()[np.load(flat / 'cand_fidx.npy')]
    item_ids = np.load(flat / 'cand_item_id.npy')
    index = align(rows, feed_ids, item_ids, np.arange(len(item_ids)))
    predictions = layout.require('ranker_predictions')
    members = (
        rows.feeds.z(np.load(predictions / f'nn_{member}_{pool["tag"]}_test.npy').astype(np.float64)[index])
        for member in pool['members']
    )
    return rows.feeds.z(sum(members, np.zeros(len(index))))


def head_score(path: Path, position_weight: float) -> np.ndarray:
    """Relevance head plus position_weight times the second head of a saved prediction."""
    prediction = np.load(path).astype(np.float64)
    return prediction[:, 0] + position_weight * prediction[:, 1]


def ensemble_z(feeds: Feeds, layout: FinalLayout, heads: list[str], position_weight: float) -> np.ndarray:
    """z(z(sum_r z(P_r[:, 0] + w * P_r[:, 1]))) over the heads of the list, repeated entries counted."""
    scores = (feeds.z(head_score(layout.head_file(*split_head(head)), position_weight)) for head in heads)
    return feeds.z(feeds.z(sum(scores, np.zeros(len(feeds.feed_of_row)))))


def my_part(
    layout: FinalLayout, config: dict[str, Any], feeds: Feeds, override: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steps 1-2: my part and the same with the future-feed override; the mask marks the overridden rows."""
    constants = config['constants']
    heads = config['heads']
    mine = ensemble_z(feeds, layout, heads, constants['position_weight'])
    logger.info('my part: %d entries, %d unique heads', len(heads), len(set(heads)))
    overridden = np.asarray(np.load(layout.fresh_data / 'leak/test_X.npy', mmap_mode='r')[:, 0] > 0)
    with_override = mine.copy()
    step = constants['override_step']
    if override == 'frozen':
        base = layout.require('override_base')
        old_mine = np.load(base / 'f2_eq46_stack_test.npy').astype(np.float64)
        old_scores = np.load(base / 'f2_eq46_test.npy').astype(np.float64)
        with_override[overridden] = old_scores[overridden] + step * (mine[overridden] - old_mine[overridden])
    elif override == 'zml':
        leak_z = np.load(layout.require('zml')).astype(np.float64)
        with_override[overridden] = leak_z[overridden] + step * mine[overridden]
    else:
        raise ValueError(override)
    logger.info('override %s: %d rows', override, int(overridden.sum()))
    return mine, with_override, overridden


def world_feats_function() -> Callable[..., np.ndarray]:
    """world_feats() taken verbatim from the frozen fresh_1113/src/f5corr.py, a script that cannot be imported."""
    import polars as pl  # noqa: PLC0415

    text = WORLD_FEATS_SOURCE.read_text()
    begin = text.index('def world_feats')
    namespace: dict[str, Any] = {'np': np, 'pl': pl}
    exec(text[begin : text.index('names=json.load', begin)], namespace)
    return namespace['world_feats']


def world_correction(layout: FinalLayout, rows: Rows, z_mine: np.ndarray) -> np.ndarray:
    """f5 correction of c_noG_u49 and c10: one model on world_feats(item, ts, f5), f5, f4, log M, z(st), hour."""
    import lightgbm as lgb  # noqa: PLC0415

    data = layout.fresh_data
    names = json.loads((data / 'feat/val_v1_names.json').read_text())
    matrix = np.load(data / 'feat/test_v1_X.npy', mmap_mode='r')
    timestamps = np.load(data / 'test/ts.npy')[rows.keys[:, 0]]
    feat_f5 = np.asarray(matrix[:, names.index('f5')])
    context = np.column_stack(
        [
            feat_f5,
            np.asarray(matrix[:, names.index('f4')]),
            np.log(np.asarray(matrix[:, names.index('M')])),
            z_mine,
            ((timestamps + MOSCOW_SHIFT) % SECONDS_PER_DAY) / SECONDS_PER_HOUR,
        ]
    ).astype(np.float32)
    world = world_feats_function()(rows.keys[:, 1], timestamps, feat_f5)
    booster = lgb.Booster(model_file=str(layout.require('f5corr_model')))
    return booster.predict(np.concatenate([world, context], 1))


def pure_correction(layout: FinalLayout, config: dict[str, Any], rows: Rows) -> np.ndarray:
    """f5 correction of c36: mean of the f5corr_pure models on build_super_feats[:, :19], f5, f4 and the hour."""
    import lightgbm as lgb  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location(SUPER_FEATS_SOURCE.stem, SUPER_FEATS_SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError(SUPER_FEATS_SOURCE)
    super_feats = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(super_feats)
    data = layout.fresh_data
    names = json.loads((data / 'feat/val_v1_names.json').read_text())
    matrix = np.load(data / 'feat/test_v1_X.npy', mmap_mode='r')
    timestamps = np.load(data / 'test/ts.npy').astype(np.int64)[rows.keys[:, 0]]
    feat_f5 = np.asarray(matrix[:, names.index('f5')], dtype=np.float32)
    feat_f4 = np.asarray(matrix[:, names.index('f4')], dtype=np.float32)
    dynamics = super_feats.build_super_feats(rows.keys[:, 1], timestamps, feat_f4, feat_f5, int(timestamps.max()))
    hour = ((timestamps + MOSCOW_SHIFT) % SECONDS_PER_DAY) / SECONDS_PER_HOUR
    features = np.column_stack([dynamics[:, :PURE_FEATURES], feat_f5, feat_f4, hour]).astype(np.float32)
    models = layout.require('f5corr_models')
    total = np.zeros(len(features))
    for model in config['f5corr_models']:
        total += lgb.Booster(model_file=str(models / model)).predict(features, num_threads=PREDICT_THREADS)
    return total / len(config['f5corr_models'])


def cadg_pool_z(layout: FinalLayout, pool: dict[str, Any], rows: Rows) -> np.ndarray:
    """z_clamped of weighted sum of per-feed z_clamped K=3 train-only rankers (c46a: tabr_k3 + cadg_k3)."""
    folder = layout.require('cadg_predictions')
    position_weight = float(pool.get('position_weight', 0.25))
    eps = float(pool.get('z_eps', CLAMP_Z_EPS))
    total = np.zeros(len(rows.keys), dtype=np.float64)
    weight_sum = 0.0
    for member in pool['members']:
        path = folder / member['file']
        if not path.is_file() and member.get('hub_file'):
            path = folder / member['hub_file']
        raw = head_score(path, position_weight)
        weight = float(member.get('weight', 1.0))
        total += weight * rows.feeds.z_clamped(raw, eps)
        weight_sum += weight
    return rows.feeds.z_clamped(total / max(weight_sum, Z_EPS), eps)


def zero_pool_z(layout: FinalLayout, spec: dict[str, Any], rows: Rows) -> np.ndarray:
    """z_clamped of mean of per-feed z_clamped predictions of the zero-distillation pool (WarmC_p9_v33)."""
    folder = layout.require('zero_predictions')
    eps = float(spec.get('z_eps', CLAMP_Z_EPS))
    filename = str(spec.get('file', 'test_ema_4d_fr.npy'))
    total = np.zeros(len(rows.keys), dtype=np.float64)
    for member in spec['members']:
        raw = np.load(folder / member / filename).astype(np.float64)
        if len(raw) != len(rows.keys):
            raise ValueError(f'{member}/{filename}: expected {len(rows.keys)} rows, got {len(raw)}')
        total += rows.feeds.z_clamped(raw, eps)
    return rows.feeds.z_clamped(total / len(spec['members']), eps)


def apply_top_layers(layout: FinalLayout, config: dict[str, Any], rows: Rows, scores: np.ndarray) -> np.ndarray:
    """Apply optional c46a additive K=3 pool and c51b convex blend, preserving future-feed scores."""
    cadg_pool = config.get('cadg_pool')
    if cadg_pool:
        ens_z = cadg_pool_z(layout, cadg_pool, rows)
        scores = np.where(rows.future, scores, scores + float(cadg_pool['weight']) * ens_z)
        logger.info('cadg_pool %s weight=%.4f', cadg_pool['name'], float(cadg_pool['weight']))
    convex = config.get('convex_blend')
    if convex:
        base = scores.astype(np.float32).astype(np.float64) if convex.get('round_base_float32') else scores
        eps = float(convex.get('z_eps', CLAMP_Z_EPS))
        alpha = float(convex['alpha'])
        pool_z = zero_pool_z(layout, convex, rows)
        blended = (1.0 - alpha) * rows.feeds.z_clamped(base, eps) + alpha * pool_z
        scores = np.where(rows.future, base, blended) if convex.get('preserve_future', True) else blended
        logger.info(
            'convex_blend %s alpha=%.4f members=%d preserve_future=%s',
            convex['name'],
            alpha,
            len(convex['members']),
            bool(convex.get('preserve_future', True)),
        )
    return scores


def blend(
    layout: FinalLayout, config: dict[str, Any], rows: Rows, z_mine: np.ndarray, correction: np.ndarray
) -> np.ndarray:
    """Steps 4-7: anchor mix, networks, student pools, optional c46a K=3 pool and c51b convex blend.

    Feeds with a known future keep 0.3 z(A) + 0.7 z(st) across c_noG_u49, c10, c36, c46a and c51b_fut116.
    """
    constants = config['constants']
    feeds = rows.feeds
    anchor = parquet_z(layout.require('anchor'), rows)
    future_anchor = parquet_z(layout.future_anchor, rows) if layout.future_anchor else anchor
    mine_weight = constants['wmix'] / (1 - constants['wmix'])
    scores = np.where(
        rows.future,
        constants['hasf_anchor'] * feeds.z(future_anchor) + constants['hasf_mine'] * z_mine,
        anchor + mine_weight * (z_mine + constants['lam'] * correction),
    )
    spread = feeds.spread(anchor + z_mine)
    for network in config.get('networks', []):
        heads = (ensemble_z(feeds, layout, [head], constants['position_weight']) for head in network['heads'])
        network_z = sum(heads, np.zeros(len(scores)))
        scores = np.where(rows.future, scores, scores + network['beta'] * spread * network_z)
    pools = config.get('pools', [])
    if pools:
        pooled = feeds.z(scores)
        for pool in pools:
            if 'scores' in pool:
                pool_z = parquet_z(layout.require('pool_scores') / pool['scores'], rows)
            else:
                pool_z = ranker_pool_z(layout, pool, rows)
            pooled = pooled + pool['weight'] * pool_z
        scores = np.where(rows.future, scores, pooled)
    logger.info('networks %s, pools %s', config.get('networks', []), [(pool['name'], pool['weight']) for pool in pools])
    return apply_top_layers(layout, config, rows, scores)


def write_submission(layout: FinalLayout, rows: Rows, scores: np.ndarray, target: Path) -> np.ndarray:
    """Rows in the order of sample_submission: feed_id int32, item_id int32, score float32, zstd."""
    import polars as pl  # noqa: PLC0415

    sample = pl.read_parquet(layout.sample_submission)
    submission = pl.DataFrame(
        {'feed_id': rows.feed_ids, 'item_id': rows.keys[:, 1].astype(np.int32), 'score': scores.astype(np.float32)}
    )
    ordered = sample.select(['feed_id', 'item_id']).join(submission, on=['feed_id', 'item_id'], how='left')
    if len(ordered) != len(sample) or ordered['score'].null_count():
        raise ValueError('submission does not cover sample_submission')
    target.parent.mkdir(parents=True, exist_ok=True)
    ordered.write_parquet(target, compression='zstd')
    return ordered['score'].to_numpy()


def build(layout: FinalLayout, config: dict[str, Any], out: Path, override: str = 'frozen') -> dict[str, Any]:
    """Write <out>/<name>.parquet, the scores and my part as npy next to it; returns the report."""
    import lightgbm as lgb  # noqa: PLC0415
    import polars as pl  # noqa: PLC0415

    started = time.time()
    rows = load_rows(layout.fresh_data)
    mine, with_override, overridden = my_part(layout, config, rows.feeds, override)
    z_mine = rows.feeds.z(with_override)
    if config.get('f5corr_models'):
        correction = pure_correction(layout, config, rows)
    else:
        correction = world_correction(layout, rows, z_mine)
    scores = blend(layout, config, rows, z_mine, correction)
    if not np.isfinite(scores).all():
        raise ValueError('non-finite scores')
    constant_feeds = rows.feeds.constant_feeds(scores)
    if config.get('convex_blend') and constant_feeds > 0:
        raise ValueError(f'submission has {constant_feeds} constant feeds (future-feed rule missing)')
    target = out / f'{config["name"]}.parquet'
    written = write_submission(layout, rows, scores, target)
    np.save(out / f'{config["name"]}_test.npy', scores.astype(np.float32))
    np.save(out / f'{config["name"]}_mypart_test.npy', mine.astype(np.float32))
    return {
        'name': config['name'],
        'override': override,
        'rows': len(written),
        'override_rows': int(overridden.sum()),
        'hasf_rows': int(rows.future.sum()),
        'constant_feeds': constant_feeds,
        'submission': str(target),
        'submission_md5': md5(target),
        'scores_md5': hashlib.md5(written.tobytes()).hexdigest(),
        'seconds': round(time.time() - started, 1),
        'python': sys.version.split()[0],
        'polars': pl.__version__,
        'lightgbm': lgb.__version__,
    }


def check_inputs(layout: FinalLayout, config: dict[str, Any]) -> dict[str, str]:
    """Inputs whose md5 differs from inputs_md5 of the manifest, with the md5 found."""
    expected = config.get('inputs_md5', {})
    files = {
        entry: (layout.head_file(*split_head(entry)), digest) for entry, digest in expected.get('heads', {}).items()
    }
    for key in INPUT_FILES:
        if expected.get(key) and getattr(layout, key):
            files[key] = (getattr(layout, key), expected[key])
    for key in OVERRIDE_FILES:
        if expected.get(key) and layout.override_base:
            files[key] = (layout.override_base / f'{key}.npy', expected[key])
    for key in INPUT_FOLDERS:
        for name, digest in expected.get(key, {}).items():
            files[f'{key}/{name}'] = (layout.require(key) / name, digest)
    found = {name: md5(path) for name, (path, _) in files.items()}
    return {name: digest for name, digest in found.items() if digest != files[name][1]}


def compare(report: dict[str, Any], config: dict[str, Any], reference_parquet: Path | None = None) -> dict[str, Any]:
    """Exact or tolerance-bounded score equality with a reference file and md5 against the manifest."""
    import polars as pl  # noqa: PLC0415

    reference = config['reference']
    max_abs_tol = float(reference.get('max_abs_tol', 0.0))
    result: dict[str, Any] = {key: report[key] == reference[key] for key in ('rows', 'scores_md5', 'submission_md5')}
    if reference_parquet:
        built = pl.read_parquet(report['submission'])
        submitted = pl.read_parquet(reference_parquet)
        result['reference_keys'] = built.select(['feed_id', 'item_id']).equals(submitted.select(['feed_id', 'item_id']))
        difference = built['score'].to_numpy().astype(np.float64) - submitted['score'].to_numpy().astype(np.float64)
        max_abs = float(np.abs(difference).max())
        result['reference_max_abs_diff'] = max_abs
        result['reference_within_tol'] = max_abs <= max_abs_tol
    return result
