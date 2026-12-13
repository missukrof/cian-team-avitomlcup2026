from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

DEFAULTS = {'levels': 4, 'k': 256, 'min_count': 3, 'sample': 2_000_000, 'iters': 25, 'seed': 0}
SPRING_LEVELS, SPRING_K = 4, 1024
SPLITS = ('train', 'val', 'test')
CHUNK = 262_144


def unit_rows(table: np.ndarray) -> torch.Tensor:
    """int8 / float [n, d] -> unit-normalised float32 tensor (zero rows stay zero)."""
    x = torch.from_numpy(np.ascontiguousarray(table)).float()
    return x / x.norm(dim=1, keepdim=True).clamp(min=1e-9)


def assign(x: torch.Tensor, centroids: torch.Tensor, chunk: int = CHUNK) -> torch.Tensor:
    """[n] int64 nearest centroid of every row (squared euclidean; chunked matmul - the [n, k] distance matrix is never whole)."""
    c2 = (centroids * centroids).sum(1)
    out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    for a in range(0, x.shape[0], chunk):
        xb = x[a : a + chunk]
        d = c2[None, :] - 2.0 * (xb @ centroids.T)
        out[a : a + chunk] = d.argmin(1)
    return out


def kmeans(x: torch.Tensor, k: int, iters: int, gen: torch.Generator) -> torch.Tensor:
    """Lloyd's k-means on x [n, d] from k distinct random rows (the given generator); an empty cluster is re-seeded with the row
    farthest from its centroid. Returns centroids [k, d]."""
    n = x.shape[0]
    if n < k:
        raise ValueError(f'k-means needs at least k = {k} rows, got {n}')
    c = x[torch.randperm(n, generator=gen)[:k]].clone()
    for _ in range(iters):
        a = assign(x, c)
        counts = torch.bincount(a, minlength=k)
        sums = torch.zeros_like(c).index_add_(0, a, x)
        new = sums / counts.clamp(min=1).unsqueeze(1).to(x.dtype)
        empty = torch.nonzero(counts == 0).flatten()
        if len(empty):
            far = ((x - c[a]) ** 2).sum(1).topk(len(empty)).indices
            new[empty] = x[far]
        c = new
    return c


def fit_codebooks(x: torch.Tensor, levels: int, k: int, iters: int, seed: int) -> tuple[torch.Tensor, list[float]]:
    """Residual k-means: centroids [L, k, d] and the mean residual energy after each level (||r||^2 / ||x||^2 of the sample)."""
    if levels < 1 or k < 2 or k > 65536:
        raise ValueError(
            f'need 1 <= levels and 2 <= k <= 65536 (uint8 codes up to 256, uint16 above), got levels {levels}, k {k}'
        )
    gen = torch.Generator().manual_seed(seed)
    r = x.clone()
    books, energy = [], []
    base = float((x * x).sum(1).mean().clamp(min=1e-12))
    for _ in range(levels):
        c = kmeans(r, k, iters, gen)
        a = assign(r, c)
        r = r - c[a]
        books.append(c)
        energy.append(float((r * r).sum(1).mean()) / base)
    return torch.stack(books), energy


def code_dtype(k: int) -> np.dtype:
    """uint8 holds codes 0..255; the spring codebooks (k = 1024) need uint16."""
    if k <= 256:
        return np.dtype(np.uint8)
    if k <= 65536:
        return np.dtype(np.uint16)
    raise ValueError(f'k = {k} does not fit in uint16')


def encode(x: torch.Tensor, books: torch.Tensor, chunk: int = CHUNK) -> np.ndarray:
    """codes [n, L] of x [n, d] with the residual codebooks `books` [L, k, d] (chunked: the residuals of a chunk only)."""
    n, L, k = x.shape[0], books.shape[0], int(books.shape[1])
    out = np.empty((n, L), code_dtype(k))
    for a in range(0, n, chunk):
        r = x[a : a + chunk].clone()
        for l in range(L):
            idx = assign(r, books[l])
            out[a : a + chunk, l] = idx.cpu().numpy()
            r -= books[l][idx]
    return out


def code_usage(codes: np.ndarray, k: int) -> list[float]:
    """Per level: the share of the k codes in use."""
    return [float(len(np.unique(codes[:, l])) / k) for l in range(codes.shape[1])]


def item_vocab(item_id: np.ndarray, min_count: int) -> np.ndarray:
    """Sorted int64 ids seen on >= min_count rows (index 1..V in file order)."""
    ids, counts = np.unique(item_id.astype(np.int64), return_counts=True)
    return ids[counts >= min_count]


def item_index(item_id: np.ndarray, vocab: np.ndarray) -> np.ndarray:
    """[N] int32: 1-based index of each row's item in `vocab`, 0 where absent (cold / unknown)."""
    ids = item_id.astype(np.int64)
    if len(vocab) == 0:
        return np.zeros(len(ids), np.int32)
    pos = np.minimum(np.searchsorted(vocab, ids), len(vocab) - 1)
    return np.where(vocab[pos] == ids, pos + 1, 0).astype(np.int32)


def codebooks_path(out: Path) -> Path:
    return Path(out) / 'sid_codebooks.npz'


def sid_path(out: Path, split: str) -> Path:
    return Path(out) / f'sid_{split}.npz'


def _store_parts(out: Path, split: str) -> dict:
    with np.load(Path(out) / f'feeds_{split}.npz') as z:
        return {k: z[k] for k in ('feed_id', 'offsets', 'item_id', 'item_tok', 'emb')}


def build_store_sid(
    out: Path,
    splits: tuple[str, ...] = SPLITS,
    levels: int = DEFAULTS['levels'],
    k: int = DEFAULTS['k'],
    min_count: int = DEFAULTS['min_count'],
    sample: int = DEFAULTS['sample'],
    iters: int = DEFAULTS['iters'],
    seed: int = DEFAULTS['seed'],
    device: str = 'cpu',
    log=print,
) -> dict:
    """Fit the codebooks and the item vocabulary on feeds_train.npz, encode every split's embedding table and item rows ->
    sid_codebooks.npz, sid_{split}.npz, sid.json. `device`: torch device of the k-means matmuls (cpu; cuda when there)."""
    from ..nn.distill import store_fingerprint
    from ..nn.storage import save_npz_atomic

    out = Path(out)
    if 'train' not in splits:
        raise ValueError('the train split is required (it fits the codebooks and the vocabulary)')
    if min_count < 1:
        raise ValueError(f'min_count must be >= 1, got {min_count}')
    t0 = time.time()
    dev = torch.device(device)
    tr = _store_parts(out, 'train')
    x = unit_rows(tr['emb'])
    n = x.shape[0]
    gen = torch.Generator().manual_seed(seed)
    pick = torch.randperm(n, generator=gen)[: min(sample, n)]
    books, energy = fit_codebooks(x[pick].to(dev), levels, k, iters, seed)
    log(
        f'   sid: codebooks {levels} x {k} fitted on {len(pick):,} of {n:,} train vectors, residual energy by level '
        f'{[round(e, 4) for e in energy]} ({time.time() - t0:.0f}s)'
    )
    vocab = item_vocab(tr['item_id'], min_count)
    save_npz_atomic(
        codebooks_path(out),
        {
            'centroids': books.cpu().numpy().astype(np.float32),
            'levels': np.int64(levels),
            'k': np.int64(k),
            'seed': np.int64(seed),
            'sample': np.int64(len(pick)),
            'iters': np.int64(iters),
            'energy': np.array(energy, np.float32),
            'vocab': vocab.astype(np.int64),
            'min_count': np.int64(min_count),
        },
    )
    info = {
        'levels': levels,
        'k': k,
        'min_count': min_count,
        'vocab': int(len(vocab)),
        'sample': int(len(pick)),
        'iters': iters,
        'seed': seed,
        'residual_energy': [round(e, 5) for e in energy],
        'splits': {},
    }
    for split in splits:
        parts = tr if split == 'train' else _store_parts(out, split)
        xs = x if split == 'train' else unit_rows(parts['emb'])
        codes = encode(xs.to(dev), books.to(dev))
        items = item_index(parts['item_id'], vocab)
        fp = store_fingerprint(
            parts['feed_id'].astype(np.int64), parts['offsets'].astype(np.int64), parts['item_id'].astype(np.int64)
        )
        save_npz_atomic(
            sid_path(out, split),
            {
                'codes': codes,
                'items': items,
                'fingerprint': np.array(fp),
                'levels': np.int64(levels),
                'k': np.int64(k),
                'vocab': np.int64(len(vocab)),
                'min_count': np.int64(min_count),
            },
        )
        tok = parts['item_tok'].astype(np.int64)
        tuples = len(np.unique(codes[tok[tok >= 0]], axis=0)) if (tok >= 0).any() else 0
        info['splits'][split] = {
            'table_rows': int(codes.shape[0]),
            'store_rows': int(len(items)),
            'code_usage': code_usage(codes, k),
            'distinct_tuples_of_rows': int(tuples),
            'rows_with_item_index': float((items > 0).mean()),
            'rows_without_embedding': float((tok < 0).mean()),
        }
        log(
            f'   sid {split}: {codes.shape[0]:,} table rows, {len(items):,} store rows, warm (in vocabulary) {(items > 0).mean():.1%}, '
            f'distinct code tuples {tuples:,} ({time.time() - t0:.0f}s)'
        )
        del parts, xs, codes, items
    info['seconds'] = round(time.time() - t0)
    (out / 'sid.json').write_text(json.dumps(info, indent=1))
    return info


@dataclass
class SidCodes:
    codes: np.ndarray
    items: np.ndarray
    levels: int
    k: int
    vocab: int


def attach_sid(store, out: Path, split: str):
    """Attach sid_{split}.npz to the FeedStore `store` as store.sid (in place; returns the store). Checked against the store's
    fingerprint, its embedding table size and its row count. Attach BEFORE a batcher releases the store's table."""
    from ..nn.distill import store_fingerprint

    p = sid_path(out, split)
    if not p.exists():
        raise FileNotFoundError(f'{p} not found: build it with sid-build')
    with np.load(p) as z:
        if str(z['fingerprint']) != store_fingerprint(store.feed_id, store.offsets, store.item_id):
            raise ValueError(
                f'{p.name} was built on another feeds_{split}.npz (feeds / rows / candidates differ): rebuild it with sid-build'
            )
        codes, items = z['codes'], z['items']
        levels, k, vocab = int(z['levels']), int(z['k']), int(z['vocab'])
    if store.emb is None:
        raise ValueError(
            "attach_sid: the store's embedding table was released; attach the codes before building a batcher"
        )
    if codes.shape != (store.emb.shape[0], levels):
        raise ValueError(
            f'{p.name}: codes of shape {codes.shape} for an embedding table of {store.emb.shape[0]} rows and {levels} levels'
        )
    if items.shape != (len(store.target),):
        raise ValueError(f'{p.name}: {items.shape} item indices for a store of {len(store.target)} rows')
    store.sid = SidCodes(codes, items, levels, k, vocab)
    return store


__all__ = [
    'CHUNK',
    'DEFAULTS',
    'SPLITS',
    'SPRING_K',
    'SPRING_LEVELS',
    'SidCodes',
    'assign',
    'attach_sid',
    'build_store_sid',
    'code_dtype',
    'code_usage',
    'codebooks_path',
    'encode',
    'fit_codebooks',
    'item_index',
    'item_vocab',
    'kmeans',
    'sid_path',
    'unit_rows',
]
