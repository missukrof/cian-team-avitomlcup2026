from __future__ import annotations

from dataclasses import dataclass
import os
import shutil
import time
from multiprocessing import get_context, shared_memory
from pathlib import Path

import numpy as np
import polars as pl

from .config import FeatureConfig
from .data import CANDIDATE_LIST_COLUMNS, PARTS_SUFFIX, load_embeddings, msk_day, read_feeds

BASE_FEATURES = ['f1', 'f2', 'f3', 'f4', 'f5', 'category_id']
EMBEDDING_FEATURES = ['cos_ui', 'dot_ui', 'item_norm', 'emb_missing', 'cos_feed_centroid']
FEED_FEATURES = ['M', 'feed_cat_share', 'feed_cat_cnt']
HISTORY_FEATURES = [
    'hist_len',
    'hist_cat_cnt',
    'hist_cat_frac',
    'hist_cat_w',
    'hist_cat_w_last5',
    'hist_cat_last1',
    'emb_hist_max',
    'emb_hist_mean',
    'emb_hist_top3',
    'emb_hist_centroid_w',
    'emb_hist_last5',
    'emb_hist_last1',
    'emb_hist_max_w',
]


EVENT_TYPE_FEATURES = [
    'emb_hist_et1_max',
    'emb_hist_et1_max_w',
    'emb_hist_et1_last5',
    'emb_hist_et1_top3',
    'hist_cat_et1_w',
    'hist_cat_et1_last5',
    'emb_hist_et234_max_w',
    'hist_cat_et234_w',
    'hist_et1_cnt',
]

SESSION_FEATURES = [
    'sess0_len',
    'sess_cnt',
    'emb_sess0_max',
    'emb_sess0_mean',
    'cat_recency',
    'cat_longest_run',
    'sim_recency',
]

NORM_KEYS = ['cos_ui', 'dot_ui', 'f1', 'f3', 'emb_hist_max', 'emb_hist_max_w', 'emb_hist_last5', 'emb_hist_et1_max_w']
GAP_KEYS = ['emb_hist_max_w', 'cos_ui', 'emb_hist_et1_max_w']


def norm_feature_names() -> list[str]:
    return [f'{k}_pct' for k in NORM_KEYS] + [f'{k}_z' for k in NORM_KEYS] + [f'{k}_gap' for k in GAP_KEYS]


def feature_names(cfg: FeatureConfig) -> list[str]:
    version, with_nn = (cfg.version[:-1], True) if cfg.version.endswith('n') else (cfg.version, False)
    names = (
        BASE_FEATURES
        + EMBEDDING_FEATURES
        + FEED_FEATURES
        + HISTORY_FEATURES
        + [f'hist_cat_et{t}' for t in range(cfg.n_event_types)]
    )
    if version in ('v1', 'v1s'):
        names = names + EVENT_TYPE_FEATURES + SESSION_FEATURES + norm_feature_names()
    if version == 'v1s':
        from .stats import STAT_FEATURES

        names = names + STAT_FEATURES
    if version not in ('v0', 'v1', 'v1s'):
        raise ValueError(f'unknown feature version {cfg.version!r}')
    if with_nn:
        from .nn.encode import NN_FEATURES

        names = names + NN_FEATURES
    return names


KEY_COLUMNS = ['feed_id', 'item_id', 'user_id', 'timestamp', 'day', 'item_id__embedding_idx']


@dataclass
class FeedArrays:
    """Numpy views of one feed's lists."""

    items: np.ndarray
    category: np.ndarray
    emb_idx: np.ndarray
    user: np.ndarray
    hist_items: np.ndarray
    hist_category: np.ndarray
    hist_event_type: np.ndarray
    hist_emb_idx: np.ndarray
    floats: dict[str, np.ndarray] | None = None


def _l2norm_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.linalg.norm(x, axis=1)
    return x / np.maximum(n, 1e-6)[:, None], n


def compute_feed_features(fa: FeedArrays, emb: np.ndarray, cfg: FeatureConfig) -> dict[str, np.ndarray]:
    """All non-base features for one feed as float32 arrays of length M."""
    M = len(fa.items)
    out: dict[str, np.ndarray] = {}
    missing = fa.emb_idx < 0
    V = emb[np.maximum(fa.emb_idx, 0)].astype(np.float32)
    V[missing] = 0
    Vn, nV = _l2norm_rows(V)
    u = fa.user.astype(np.float32)
    nu = max(float(np.linalg.norm(u)), 1e-6)
    out['M'] = np.full(M, M, np.float32)
    out['emb_missing'] = missing.astype(np.float32)
    out['item_norm'] = nV.astype(np.float32)
    out['dot_ui'] = (V @ u).astype(np.float32)
    out['cos_ui'] = ((Vn @ u) / nu).astype(np.float32)
    c = Vn.mean(0)
    out['cos_feed_centroid'] = (Vn @ c / max(float(np.linalg.norm(c)), 1e-6)).astype(np.float32)
    _, inv, cnt = np.unique(fa.category, return_inverse=True, return_counts=True)
    out['feed_cat_cnt'] = cnt[inv].astype(np.float32)
    out['feed_cat_share'] = (cnt[inv] / M).astype(np.float32)

    H = len(fa.hist_items)
    out['hist_len'] = np.full(M, H, np.float32)
    zero = lambda: np.zeros(M, np.float32)
    for name in HISTORY_FEATURES[1:]:
        out[name] = zero()
    for t in range(cfg.n_event_types):
        out[f'hist_cat_et{t}'] = zero()
    v1 = cfg.version in ('v1', 'v1s')
    if v1:
        for name in EVENT_TYPE_FEATURES + SESSION_FEATURES:
            out[name] = zero()
    if H == 0:
        if v1:
            _within_feed_normalisation(out, fa)
        return out

    w = np.exp(-np.arange(H, dtype=np.float32) / cfg.half_life)
    et = fa.hist_event_type.astype(np.int16)
    et = np.where((et < 0) | (et >= cfg.n_event_types), 0, et)
    cm = fa.category[:, None] == fa.hist_category[None, :]
    cm_sum = cm.sum(1)
    out['hist_cat_cnt'] = cm_sum.astype(np.float32)
    out['hist_cat_frac'] = (cm_sum / H).astype(np.float32)
    out['hist_cat_w'] = (cm @ w).astype(np.float32)
    out['hist_cat_w_last5'] = cm[:, :5].sum(1).astype(np.float32)
    out['hist_cat_last1'] = cm[:, 0].astype(np.float32)
    for t in np.unique(et):
        out[f'hist_cat_et{int(t)}'] = cm[:, et == t].sum(1).astype(np.float32)

    hmiss = fa.hist_emb_idx < 0
    Hv = emb[np.maximum(fa.hist_emb_idx, 0)].astype(np.float32)
    Hv[hmiss] = 0
    Hn, _ = _l2norm_rows(Hv)
    S = Vn @ Hn.T
    out['emb_hist_max'] = S.max(1)
    out['emb_hist_mean'] = S.mean(1)
    k = min(3, H)
    out['emb_hist_top3'] = np.sort(S, axis=1)[:, -k:].mean(1)
    cw = (Hn * w[:, None]).sum(0)
    out['emb_hist_centroid_w'] = (Vn @ cw / max(float(np.linalg.norm(cw)), 1e-6)).astype(np.float32)
    out['emb_hist_last5'] = S[:, :5].mean(1)
    out['emb_hist_last1'] = S[:, 0]
    out['emb_hist_max_w'] = (S * w[None, :]).max(1)
    if v1:
        _event_type_features(out, S, cm, w, et)
        _session_features(out, fa, S, H)
        _within_feed_normalisation(out, fa)
    return out


def _event_type_features(out: dict, S: np.ndarray, cm: np.ndarray, w: np.ndarray, et: np.ndarray) -> None:
    """Similarity / category agreement restricted to target-like events (type 1) and to types 2-4."""
    m1 = et == 1
    out['hist_et1_cnt'][:] = float(m1.sum())
    if m1.any():
        S1, c1, w1 = S[:, m1], cm[:, m1], w[m1]
        out['emb_hist_et1_max'] = S1.max(1)
        out['emb_hist_et1_max_w'] = (S1 * w1[None, :]).max(1)
        out['emb_hist_et1_last5'] = S1[:, :5].mean(1)
        k = min(3, S1.shape[1])
        out['emb_hist_et1_top3'] = np.sort(S1, axis=1)[:, -k:].mean(1)
        out['hist_cat_et1_w'] = (c1 @ w1).astype(np.float32)
        out['hist_cat_et1_last5'] = c1[:, :5].sum(1).astype(np.float32)
    m234 = (et >= 2) & (et <= 4)
    if m234.any():
        out['emb_hist_et234_max_w'] = (S[:, m234] * w[m234][None, :]).max(1)
        out['hist_cat_et234_w'] = (cm[:, m234] @ w[m234]).astype(np.float32)


def _session_features(out: dict, fa: FeedArrays, S: np.ndarray, H: int) -> None:
    hc = fa.hist_category
    change = np.flatnonzero(hc[1:] != hc[:-1]) + 1
    sess0_len = int(change[0]) if len(change) else H
    out['sess0_len'][:] = sess0_len
    out['sess_cnt'][:] = len(change) + 1
    out['emb_sess0_max'] = S[:, :sess0_len].max(1)
    out['emb_sess0_mean'] = S[:, :sess0_len].mean(1)

    starts = np.r_[0, change]
    ends = np.r_[change, H]
    run_cat, run_len = hc[starts], ends - starts
    longest: dict[int, int] = {}
    for c, n in zip(run_cat.tolist(), run_len.tolist()):
        if n > longest.get(c, 0):
            longest[c] = n
    out['cat_longest_run'] = np.array([longest.get(int(c), 0) for c in fa.category], np.float32)

    cm = fa.category[:, None] == hc[None, :]
    first = np.where(cm.any(1), cm.argmax(1), H)
    out['cat_recency'] = np.log1p(first).astype(np.float32)
    out['sim_recency'] = np.log1p(S.argmax(1)).astype(np.float32)


def _within_feed_normalisation(out: dict, fa: FeedArrays) -> None:
    M = len(fa.items)
    base = {'f1': fa_f(fa, 'f1'), 'f3': fa_f(fa, 'f3')}
    for k in NORM_KEYS:
        x = base[k] if k in base else out[k]
        x = np.nan_to_num(x.astype(np.float64))
        out[f'{k}_pct'] = (_average_rank(x) / max(M - 1, 1)).astype(np.float32)
        sd = x.std()
        out[f'{k}_z'] = ((x - x.mean()) / sd if sd > 1e-9 else np.zeros(M)).astype(np.float32)
        if k in GAP_KEYS:
            out[f'{k}_gap'] = (x.max() - x).astype(np.float32)


def _average_rank(x: np.ndarray, rtol: float = 1e-6) -> np.ndarray:
    n = len(x)
    if n == 0:
        return np.zeros(0)
    order = np.argsort(x, kind='stable')
    xs = x[order]
    tol = rtol * max(1.0, float(np.abs(xs).max()))
    new_group = np.r_[True, np.diff(xs) > tol]
    first = np.flatnonzero(new_group)
    cnt = np.diff(np.r_[first, n])
    rank = np.empty(n)
    rank[order] = (first + (cnt - 1) / 2.0)[np.cumsum(new_group) - 1]
    return rank


def fa_f(fa: FeedArrays, name: str) -> np.ndarray:
    """Base float feature of the feed (f1..f5) carried on FeedArrays for v1 normalisation."""
    value = getattr(fa, 'floats', None)
    if value is None or name not in value:
        raise KeyError(f'{name} is required for v1 normalisation but not attached to the feed')
    return np.asarray(value[name], np.float32)


def _feed_arrays(row: dict) -> FeedArrays:
    return FeedArrays(
        items=np.asarray(row['item_id'], np.int64),
        category=np.asarray(row['category_id'], np.int16),
        emb_idx=np.asarray(row['item_id__embedding_idx'], np.int64),
        user=np.asarray(row['user_embedding'], np.float32),
        hist_items=np.asarray(row['history__item_id'], np.int64),
        hist_category=np.asarray(row['history__category_id'], np.int16),
        hist_event_type=np.asarray(row['history__event_type'], np.int16),
        hist_emb_idx=np.asarray(row['history__item_id__embedding_idx'], np.int64),
        floats={k: np.asarray(row[k], np.float32) for k in ('f1', 'f2', 'f3', 'f4', 'f5')},
    )


def _negative_mask(target: np.ndarray, feed_id: int, max_negatives: int | None, seed: int) -> np.ndarray:
    """Keep all positives and at most max_negatives negatives; deterministic per feed."""
    if max_negatives is None:
        return np.ones(len(target), bool)
    neg = np.flatnonzero(target == 0)
    if len(neg) <= max_negatives:
        return np.ones(len(target), bool)
    rng = np.random.default_rng(seed * 1_000_003 + int(feed_id))
    keep = np.zeros(len(target), bool)
    keep[target == 1] = True
    keep[rng.choice(neg, size=max_negatives, replace=False)] = True
    return keep


def build_file(
    file: Path,
    emb: np.ndarray,
    cfg: FeatureConfig,
    max_negatives: int | None = None,
    seed: int = 0,
    remap: np.ndarray | None = None,
) -> pl.DataFrame:
    feeds = read_feeds([file])
    has_target = 'target' in feeds.columns
    has_pos = 'pos' in feeds.columns
    list_cols = CANDIDATE_LIST_COLUMNS + (['target'] if has_target else []) + (['pos'] if has_pos else [])
    blocks: list[dict[str, np.ndarray]] = []
    for row in feeds.iter_rows(named=True):
        fa = _feed_arrays(row)
        if remap is not None:
            fa.emb_idx = _translate(fa.emb_idx, remap)
            fa.hist_emb_idx = _translate(fa.hist_emb_idx, remap)
        feats = compute_feed_features(fa, emb, cfg)
        M = len(fa.items)
        block = {
            'feed_id': np.full(M, row['feed_id'], np.int32),
            'user_id': np.full(M, row['user_id'], np.int32),
            'timestamp': np.full(M, row['timestamp'], np.int32),
            **{c: np.asarray(row[c]) for c in list_cols},
            **feats,
        }
        if has_target and max_negatives is not None:
            keep = _negative_mask(block['target'], row['feed_id'], max_negatives, seed)
            block = {k: v[keep] for k, v in block.items()}
        blocks.append(block)
    cols = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    frame = pl.DataFrame({k: pl.Series(k, v) for k, v in cols.items()})
    return frame.with_columns(msk_day(pl.col('timestamp')).cast(pl.Int32).alias('day'))


def _translate(idx: np.ndarray, uniq: np.ndarray) -> np.ndarray:
    """Raw embedding row index -> position in the gathered sub-table; -1 stays -1."""
    pos = np.searchsorted(uniq, np.maximum(idx, 0))
    return np.where(idx < 0, -1, pos)


def needed_rows(files: list[Path]) -> np.ndarray:
    """Sorted unique embedding row indices referenced by candidates and histories of the given files."""
    frame = read_feeds(files, columns=['item_id__embedding_idx', 'history__item_id__embedding_idx'])
    idx = pl.concat([frame['item_id__embedding_idx'].explode(), frame['history__item_id__embedding_idx'].explode()])
    uniq = idx.drop_nulls().unique().sort().to_numpy().astype(np.int64)
    return uniq[uniq >= 0]


def gather_rows(table: np.ndarray, uniq: np.ndarray, chunk_rows: int = 2_000_000) -> np.ndarray:
    out = np.empty((len(uniq), table.shape[1]), dtype=table.dtype)
    bounds = np.searchsorted(uniq, np.arange(0, table.shape[0] + chunk_rows, chunk_rows))
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        if b > a:
            start = i * chunk_rows
            chunk = np.asarray(table[start : start + chunk_rows])
            out[a:b] = chunk[uniq[a:b] - start]
    return out


_WORKER: dict = {}


def _share(arr: np.ndarray) -> tuple[shared_memory.SharedMemory, tuple, str]:
    shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
    np.ndarray(arr.shape, arr.dtype, buffer=shm.buf)[:] = arr
    return shm, arr.shape, arr.dtype.str


def _attach(name: str, shape: tuple, dtype: str) -> np.ndarray:
    shm = shared_memory.SharedMemory(name=name)
    _WORKER.setdefault('handles', []).append(shm)
    return np.ndarray(shape, np.dtype(dtype), buffer=shm.buf)


def _init_worker(emb_spec, remap_spec, cfg: FeatureConfig, max_negatives, seed):
    _WORKER['emb'] = _attach(*emb_spec)
    _WORKER['remap'] = _attach(*remap_spec) if remap_spec else None
    _WORKER['cfg'], _WORKER['max_negatives'], _WORKER['seed'] = cfg, max_negatives, seed


def _work(file: Path) -> pl.DataFrame:
    return build_file(file, _WORKER['emb'], _WORKER['cfg'], _WORKER['max_negatives'], _WORKER['seed'], _WORKER['remap'])


def _run_files(files, emb, remap, cfg, max_negatives, seed, workers) -> list[pl.DataFrame]:
    if workers <= 1:
        return [build_file(f, emb, cfg, max_negatives, seed, remap) for f in files]
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = '1'
    shm_e, shape_e, dt_e = _share(emb)
    remap_spec = None
    shm_r = None
    if remap is not None:
        shm_r, shape_r, dt_r = _share(remap)
        remap_spec = (shm_r.name, shape_r, dt_r)
    try:
        with get_context('spawn').Pool(
            workers,
            initializer=_init_worker,
            initargs=((shm_e.name, shape_e, dt_e), remap_spec, cfg, max_negatives, seed),
        ) as pool:
            return pool.map(_work, files, chunksize=1)
    finally:
        shm_e.close()
        shm_e.unlink()
        if shm_r is not None:
            shm_r.close()
            shm_r.unlink()


def build_split(
    split_dir: Path,
    files: list[Path],
    cfg: FeatureConfig,
    max_negatives: int | None = None,
    seed: int = 0,
    workers: int = 1,
    batch_files: int = 8,
    in_memory_rows: int = 6_000_000,
) -> pl.DataFrame:
    table = load_embeddings(split_dir, in_memory=False)
    frames: list[pl.DataFrame] = []
    if table.shape[0] <= in_memory_rows:
        frames = _run_files(files, np.asarray(table), None, cfg, max_negatives, seed, workers)
    else:
        for i in range(0, len(files), batch_files):
            batch = files[i : i + batch_files]
            t0 = time.time()
            uniq = needed_rows(batch)
            sub = gather_rows(table, uniq)
            t1 = time.time()
            frames += _run_files(batch, sub, uniq, cfg, max_negatives, seed, workers)
            print(
                f'batch {i // batch_files + 1}/{-(-len(files) // batch_files)}: {len(uniq):,} rows gathered in '
                f'{t1 - t0:.0f}s, features in {time.time() - t1:.0f}s',
                flush=True,
            )
            del sub, uniq
    frame = pl.concat(frames, how='vertical').sort('feed_id')
    _check_columns(frame.columns, cfg)
    return frame


def _check_columns(columns: list[str], cfg: FeatureConfig) -> None:
    built = cfg.version.rstrip('n')
    built = 'v1' if built == 'v1s' else built
    expected = set(KEY_COLUMNS) | set(
        feature_names(FeatureConfig(version=built, half_life=cfg.half_life, n_event_types=cfg.n_event_types))
    )
    missing = expected - set(columns)
    if missing:
        raise RuntimeError(f'feature table is missing columns: {sorted(missing)}')


def merge_sorted_batches(
    staged: list[Path], out_dir: Path, total: int, rows_per_part: int = 4_000_000, row_group_size: int = 262_144
) -> int:
    n_parts = max(1, -(-total // rows_per_part))
    sample = (
        pl.scan_parquet(staged)
        .select('feed_id')
        .gather_every(max(1, total // 1_000_000))
        .collect()['feed_id']
        .to_numpy()
    )
    cuts = (
        np.unique(np.quantile(sample, np.linspace(0, 1, n_parts + 1)[1:-1]).astype(np.int64))
        if n_parts > 1
        else np.array([], np.int64)
    )
    bounds = [None, *cuts.tolist(), None]
    out_dir.mkdir(parents=True, exist_ok=True)
    written, k = 0, 0
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        pred = pl.lit(True)
        if lo is not None:
            pred = pred & (pl.col('feed_id') >= lo)
        if hi is not None:
            pred = pred & (pl.col('feed_id') < hi)
        part = pl.scan_parquet(staged).filter(pred).collect().sort('feed_id', maintain_order=True)
        if part.height == 0:
            continue
        part.write_parquet(out_dir / f'part-{k:05d}.parquet', compression='zstd', row_group_size=row_group_size)
        written += part.height
        k += 1
        del part
    if written != total:
        raise RuntimeError(f'external sort lost rows: {written:,} written of {total:,}')
    return k


def range_cuts(feed_ids: np.ndarray, expected_rows: int, rows_per_part: int) -> np.ndarray:
    n_parts = max(1, -(-int(expected_rows) // rows_per_part))
    if n_parts == 1 or len(feed_ids) == 0:
        return np.array([], np.int64)
    return np.unique(np.quantile(feed_ids, np.linspace(0, 1, n_parts + 1)[1:-1]).astype(np.int64))


def stage_by_range(
    frame: pl.DataFrame, cuts: np.ndarray, staging: Path, batch_no: int, row_group_size: int = 262_144
) -> None:
    fid = frame['feed_id'].to_numpy()
    bounds = np.r_[0, np.searchsorted(fid, cuts, side='left'), len(fid)]
    for r in range(len(bounds) - 1):
        lo, hi = int(bounds[r]), int(bounds[r + 1])
        if hi > lo:
            d = staging / f'range-{r:05d}'
            d.mkdir(exist_ok=True)
            frame.slice(lo, hi - lo).write_parquet(
                d / f'batch-{batch_no:05d}.parquet', compression='zstd', row_group_size=row_group_size
            )


def merge_staged_ranges(staging: Path, out_dir: Path, n_ranges: int, total: int, row_group_size: int = 262_144) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    written, k = 0, 0
    for r in range(n_ranges):
        d = staging / f'range-{r:05d}'
        files = sorted(d.glob('batch-*.parquet')) if d.is_dir() else []
        if files:
            part = pl.scan_parquet(files).collect().sort('feed_id', maintain_order=True)
            part.write_parquet(out_dir / f'part-{k:05d}.parquet', compression='zstd', row_group_size=row_group_size)
            written += part.height
            k += 1
            del part
        shutil.rmtree(d, ignore_errors=True)
    if written != total:
        raise RuntimeError(f'external sort lost rows: {written:,} written of {total:,}')
    return k


def build_split_stream(
    split_dir: Path,
    files: list[Path],
    cfg: FeatureConfig,
    out_dir: Path,
    max_negatives: int | None = None,
    seed: int = 0,
    workers: int = 1,
    batch_files: int = 8,
    rows_per_part: int = 4_000_000,
    row_group_size: int = 262_144,
) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    if not out_dir.name.endswith(PARTS_SUFFIX):
        raise ValueError(f'out_dir must end with {PARTS_SUFFIX}')
    staging, tmp = out_dir.with_name(out_dir.name + '.staging'), out_dir.with_name(out_dir.name + '.tmp')
    for d in (staging, tmp):
        shutil.rmtree(d, ignore_errors=True)
    staging.mkdir(parents=True)
    table = load_embeddings(split_dir, in_memory=False)
    columns, total, cuts = None, 0, np.array([], np.int64)
    n_batches = -(-len(files) // batch_files)
    for i in range(0, len(files), batch_files):
        batch = files[i : i + batch_files]
        t = time.time()
        uniq = needed_rows(batch)
        sub = gather_rows(table, uniq)
        t1 = time.time()
        frame = pl.concat(_run_files(batch, sub, uniq, cfg, max_negatives, seed, workers), how='vertical').sort(
            'feed_id', maintain_order=True
        )
        if columns is None:
            _check_columns(frame.columns, cfg)
            columns = frame.columns
            cuts = range_cuts(frame['feed_id'].to_numpy(), frame.height * n_batches, rows_per_part)
        elif frame.columns != columns:
            raise RuntimeError('batches produced different column sets')
        stage_by_range(frame, cuts, staging, i // batch_files, row_group_size)
        total += frame.height
        print(
            f'batch {i // batch_files + 1}/{n_batches}: {len(uniq):,} rows gathered in {t1 - t:.0f}s, {frame.height:,} feature rows '
            f'in {time.time() - t1:.0f}s',
            flush=True,
        )
        del sub, uniq, frame
    k = merge_staged_ranges(staging, tmp, len(cuts) + 1, total, row_group_size)
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp.rename(out_dir)
    shutil.rmtree(staging, ignore_errors=True)
    info = {'rows': int(total), 'parts': k, 'columns': len(columns), 'seconds': round(time.time() - t0)}
    print(f'external sort: {total:,} rows -> {k} parts in {out_dir} ({info["seconds"]}s)', flush=True)
    return info
