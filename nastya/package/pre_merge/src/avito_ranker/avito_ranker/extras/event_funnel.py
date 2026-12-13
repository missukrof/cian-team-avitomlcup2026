from __future__ import annotations

import numpy as np
import polars as pl

from .item_traces import _pseudo_user

NT = 11
CAP = 16
COLUMNS = ['fd_deep', 'fd_shal', 'fd_gap', 'fd_has', 'fd_cat', 'fd_catn']


def latest_per_person(feeds: pl.DataFrame) -> pl.DataFrame:
    p = _pseudo_user(pl.col('user_id'), pl.col('feed_id'))
    return feeds.with_columns(p.alias('_p')).sort('timestamp').group_by('_p').agg(pl.all().last()).drop('_p')


def pair_counts(feeds: pl.DataFrame) -> np.ndarray:
    f = latest_per_person(feeds).select(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('history__item_id').alias('item_id'),
        pl.col('history__event_type').alias('et'),
    )
    h = (
        f.with_columns(pl.int_ranges(0, pl.col('item_id').list.len()).alias('pos'))
        .explode(['item_id', 'et', 'pos'])
        .drop_nulls('item_id')
        .filter(pl.col('item_id') > 0)
        .with_columns(pl.col('pos').rank('ordinal').over(['feed_id', 'item_id']).alias('r'))
        .filter(pl.col('r') <= CAP)
        .select('feed_id', 'item_id', 'pos', pl.col('et').cast(pl.Int64))
    )
    multi = h.group_by('feed_id', 'item_id').len().filter(pl.col('len') >= 2).select('feed_id', 'item_id')
    h = h.join(multi, on=['feed_id', 'item_id'])
    p = (
        h.join(h, on=['feed_id', 'item_id'], suffix='_n')
        .filter((pl.col('pos') > pl.col('pos_n')) & (pl.col('et') != pl.col('et_n')))
        .group_by('et', 'et_n')
        .len()
    )
    c = np.zeros((NT, NT), np.int64)
    for a, b, n in p.iter_rows():
        if 0 <= a < NT and 0 <= b < NT:
            c[a, b] += n
    return c


def depth(c: np.ndarray) -> np.ndarray:
    """depth[t] = sum_a C[a, t] / (sum_a C[a, t] + sum_b C[t, b]); NaN for a type without pairs."""
    newer, older = c.sum(0).astype(np.float64), c.sum(1).astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        return newer / (newer + older)


def features(feeds: pl.DataFrame, table: np.ndarray, deep: set[int]) -> pl.DataFrame:
    """COLUMNS per candidate row (feed order, then list order)."""
    tab = table
    out_f, out_i, cols = [], [], {c: [] for c in COLUMNS}
    it = feeds.select(
        pl.col('feed_id').cast(pl.Int64),
        'item_id',
        'category_id',
        'item_id__embedding_idx',
        'history__item_id',
        'history__category_id',
        'history__event_type',
        'history__item_id__embedding_idx',
    ).iter_rows()
    for fid, items, cats, emb, h_items, h_cats, h_et, h_emb in it:
        m = len(items)
        items, cats, emb = np.asarray(items, np.int64), np.asarray(cats, np.int64), np.asarray(emb, np.int64)
        h_items, h_cats, h_et, h_emb = (
            np.asarray(h_items, np.int64),
            np.asarray(h_cats, np.int64),
            np.asarray(h_et, np.int64),
            np.asarray(h_emb, np.int64),
        )
        res = {c: np.zeros(m) for c in COLUMNS}
        ok = h_items > 0
        if ok.any():
            hi, hc, he, hb = h_items[ok], h_cats[ok], h_et[ok], h_emb[ok]
            ui, first = np.unique(hi, return_index=True)
            isdeep = np.zeros(len(ui), bool)
            pos = np.searchsorted(ui, hi)
            np.logical_or.at(isdeep, pos, np.isin(he, list(deep)))
            ucat, uemb = hc[first], hb[first]
            share_all = isdeep.mean()
            res['fd_has'][:] = float(isdeep.any())
            for j in range(m):
                incat = ucat == cats[j]
                if incat.any():
                    res['fd_cat'][j] = isdeep[incat].mean() - share_all
                    res['fd_catn'][j] = np.log1p(isdeep[incat].sum())
            ce = emb >= 0
            he_ok = uemb >= 0
            if ce.any() and he_ok.any():
                a = tab[emb[ce]].astype(np.float32)
                a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
                b = tab[uemb[he_ok]].astype(np.float32)
                b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
                s = a @ b.T
                dk = isdeep[he_ok]
                md = s[:, dk].max(1) if dk.any() else np.zeros(len(a))
                ms = s[:, ~dk].max(1) if (~dk).any() else np.zeros(len(a))
                res['fd_deep'][ce] = md
                res['fd_shal'][ce] = ms
                res['fd_gap'][ce] = (md - ms) if (dk.any() and (~dk).any()) else 0.0
        out_f.append(np.full(m, fid, np.int64))
        out_i.append(items)
        for c in COLUMNS:
            cols[c].append(res[c])
    return pl.DataFrame(
        {
            'feed_id': np.concatenate(out_f),
            'item_id': np.concatenate(out_i),
            **{c: np.concatenate(cols[c]) for c in COLUMNS},
        }
    )
