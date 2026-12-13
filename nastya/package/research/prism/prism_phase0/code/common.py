from __future__ import annotations

import glob
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

STORE_ROOT = Path(os.environ.get('AVITO_STORE_ROOT', 'runs/avito_v5/store'))
DATA_ROOT = Path(os.environ.get('AVITO_DATA_ROOT', 'runs/avito_v5/data'))
RCLONE_CONF = Path(os.environ.get('AVITO_RCLONE_CONF', 'runs/avito_v5/rclone.conf'))
GDRIVE_BASE = os.environ.get('PRISM_GDRIVE_BASE', 'gdrive:avito_s10_v2/prism_phase0')
OUT_ROOT = Path(os.environ.get('PRISM_OUT_ROOT', 'runs/prism_phase0/out'))


def log(msg: str) -> None:
    ts = time.strftime('%H:%M:%S')
    print(f'[{ts}] {msg}', flush=True)


def list_train_shards() -> List[Path]:
    shards = sorted(
        (Path(p) for p in glob.glob(str(STORE_ROOT / 'train_*'))),
        key=lambda p: int(p.name.split('_')[1]),
    )
    if not shards:
        raise FileNotFoundError(f'No train_* shards under {STORE_ROOT}')
    return shards


def open_embeddings(split: str) -> np.memmap:
    """Open int8 (N, 128) embedding memmap for 'train', 'val', or 'test'."""
    emb_dir = DATA_ROOT / split / 'item_embeddings'
    meta = json.loads((emb_dir / 'data.meta').read_text())
    shape = tuple(meta['shape'])
    dtype = np.dtype(meta['dtype'])
    return np.memmap(emb_dir / 'data.memmap', mode='r', dtype=dtype, shape=shape)


def load_split_store(split_dir: Path, load_hist: bool = True, load_hitem: bool = False) -> Dict[str, np.ndarray]:
    """Load cand.npz, feeds.npz, optionally hist.npz and hitem.npy from a store directory."""
    d: Dict[str, np.ndarray] = {}
    with np.load(split_dir / 'cand.npz') as c:
        for k in c.files:
            d[f'c_{k}'] = c[k]
    with np.load(split_dir / 'feeds.npz') as f:
        for k in f.files:
            d[f'f_{k}'] = f[k]
    if load_hist:
        with np.load(split_dir / 'hist.npz') as h:
            for k in h.files:
                d[f'h_{k}'] = h[k]
    if load_hitem and (split_dir / 'hitem.npy').exists():
        d['h_item'] = np.load(split_dir / 'hitem.npy', mmap_mode='r')
    dom_p = split_dir / 'dom_e11.npy'
    if dom_p.exists():
        d['f_dom'] = np.load(dom_p)
    return d


def fetch_unit_emb(emb_mm: np.memmap, eidx: np.ndarray, chunk: int = 200_000) -> Tuple[np.ndarray, np.ndarray]:
    """Fetch float32 unit-normalized embeddings for given eidx array (-1 -> zero vector, valid=False)."""
    n = len(eidx)
    out = np.zeros((n, 128), dtype=np.float32)
    valid = eidx >= 0
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        v = valid[s:e]
        if not v.any():
            continue
        idx = eidx[s:e][v]
        raw = np.asarray(emb_mm[idx], dtype=np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        good = norms[:, 0] > 1e-6
        raw_norm = np.zeros_like(raw)
        raw_norm[good] = raw[good] / norms[good]

        sub_out = np.zeros((e - s, 128), dtype=np.float32)
        sub_out[v] = raw_norm
        out[s:e] = sub_out
        if not good.all():
            v_pos = np.nonzero(v)[0]
            valid[s + v_pos[~good]] = False
    return out, valid


def exact_feed_ndcg(scores: np.ndarray, tgt: np.ndarray, c_off: np.ndarray) -> Tuple[float, int]:
    """Exact full-feed binary-gain NDCG with pessimistic tie-breaking (positives sorted last within ties)."""
    n_feeds = len(c_off) - 1
    max_m = int(np.max(np.diff(c_off)))
    disc = 1.0 / np.log2(np.arange(2, max_m + 2, dtype=np.float64))
    idcg_table = np.concatenate([[0.0], np.cumsum(disc)])
    total = 0.0
    n_scored = 0
    for f in range(n_feeds):
        a, b = int(c_off[f]), int(c_off[f + 1])
        y = tgt[a:b]
        k = int((y > 0).sum())
        if k == 0:
            continue
        s = scores[a:b]

        order = np.lexsort((y > 0, -s))
        y_ord = y[order] > 0
        dcg = float(disc[: len(y_ord)][y_ord].sum())
        total += dcg / float(idcg_table[k])
        n_scored += 1
    return total / max(n_scored, 1), n_scored


def fast_rank_auc_1d(y_bool: np.ndarray, s: np.ndarray) -> float:
    """Fast exact Mann-Whitney AUC (ties = 0.5) for a single group."""
    n1 = int(y_bool.sum())
    n0 = len(y_bool) - n1
    if n1 == 0 or n0 == 0:
        return np.nan

    order = np.argsort(s, kind='mergesort')
    s_sorted = s[order]
    n = len(s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    return float((ranks[y_bool].sum() - n1 * (n1 + 1) * 0.5) / (n1 * n0))


def within_feed_auc(
    scores: np.ndarray, tgt: np.ndarray, c_off: np.ndarray, mask: Optional[np.ndarray] = None
) -> Tuple[float, int]:
    n_feeds = len(c_off) - 1
    vals = []
    for f in range(n_feeds):
        a, b = int(c_off[f]), int(c_off[f + 1])
        y = tgt[a:b] > 0
        s = scores[a:b]
        if mask is not None:
            m = mask[a:b]
            if not m.any():
                continue
            y = y[m]
            s = s[m]
        if y.any() and (~y).any():
            vals.append(fast_rank_auc_1d(y, s))
    return (float(np.mean(vals)) if vals else float('nan')), len(vals)


def within_feed_cat_auc(
    scores: np.ndarray,
    tgt: np.ndarray,
    cat: np.ndarray,
    c_off: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[float, int]:
    """Mean AUC strictly within (feed, category) groups that have >=1 positive and >=1 negative."""
    n_feeds = len(c_off) - 1
    vals = []
    for f in range(n_feeds):
        a, b = int(c_off[f]), int(c_off[f + 1])
        y = tgt[a:b] > 0
        if not y.any():
            continue
        c = cat[a:b]
        s = scores[a:b]
        if mask is not None:
            m = mask[a:b]
            if not m.any():
                continue
            y, c, s = y[m], c[m], s[m]
            if not y.any():
                continue
        pos_cats = np.unique(c[y])
        for cc in pos_cats:
            g = c == cc
            yg = y[g]
            if yg.any() and (~yg).any():
                vals.append(fast_rank_auc_1d(yg, s[g]))
    return (float(np.mean(vals)) if vals else float('nan')), len(vals)


def build_cold_mask(
    val_items: np.ndarray, train_shards: List[Path], cache_path: Optional[Path] = None
) -> Dict[str, np.ndarray]:
    """Determine which val item_ids were NEVER seen in train candidates and/or train histories."""
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path) as z:
            return {k: z[k] for k in z.files}
    val_u = np.unique(val_items[val_items > 0])
    seen_cand = np.zeros(len(val_u), dtype=bool)
    seen_hist = np.zeros(len(val_u), dtype=bool)
    for sh in train_shards:
        with np.load(sh / 'cand.npz') as c:
            ci = c['item']
        idx = np.searchsorted(val_u, ci)
        ok = idx < len(val_u)
        ok[ok] &= val_u[idx[ok]] == ci[ok]
        seen_cand[idx[ok]] = True
        hi = np.load(sh / 'hitem.npy', mmap_mode='r')
        for s in range(0, len(hi), 4_000_000):
            chunk = np.asarray(hi[s : s + 4_000_000])
            idx = np.searchsorted(val_u, chunk)
            ok = idx < len(val_u)
            ok[ok] &= val_u[idx[ok]] == chunk[ok]
            seen_hist[idx[ok]] = True

    pos = np.searchsorted(val_u, np.maximum(val_items, 0))
    valid_id = (val_items > 0) & (pos < len(val_u))
    valid_id[valid_id] &= val_u[pos[valid_id]] == val_items[valid_id]
    in_tr_cand = np.zeros(len(val_items), dtype=bool)
    in_tr_hist = np.zeros(len(val_items), dtype=bool)
    in_tr_cand[valid_id] = seen_cand[pos[valid_id]]
    in_tr_hist[valid_id] = seen_hist[pos[valid_id]]
    out = {
        'in_train_cand': in_tr_cand,
        'in_train_hist': in_tr_hist,
        'cold_strict': ~(in_tr_cand | in_tr_hist),
        'cold_cand': ~in_tr_cand,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **out)
    return out


def upload_to_gdrive(local_dir: Path, remote_subdir: str) -> None:
    if not RCLONE_CONF.exists():
        log(f'[WARN] rclone.conf not found at {RCLONE_CONF}, skipping upload')
        return
    dest = f'{GDRIVE_BASE}/{remote_subdir}'
    cmd = [
        'rclone',
        '--config',
        str(RCLONE_CONF),
        'copy',
        str(local_dir),
        dest,
        '--transfers',
        '4',
        '--checkers',
        '4',
        '--stats-one-line',
        '-v',
    ]
    log(f'Uploading {local_dir} -> {dest}')
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        log(f'[ERROR] rclone copy failed (rc={res.returncode}): {res.stderr[-1000:]}')
        raise RuntimeError(f'rclone upload failed for {dest}')
    log(f'Uploaded OK -> {dest}')
