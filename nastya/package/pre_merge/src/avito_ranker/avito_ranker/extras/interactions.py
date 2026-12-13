from __future__ import annotations

import os
import time
import warnings
from multiprocessing import get_context, shared_memory
from pathlib import Path

import numpy as np
import polars as pl

from ..data import load_embeddings, read_feeds
from ..features import _negative_mask, _translate, gather_rows, needed_rows

HL = 32.0
NCAT = 64
COLUMNS = [
    'xa_sim_max',
    'xa_sim_top3',
    'xa_sim_last',
    'xa_sim_et1_max',
    'xa_cent_cos',
    'xa_cent_et1_cos',
    'xa_same_minus_other',
    'xc_att_t0p05',
    'xc_att_t0p1',
    'xc_lse_t0p05',
    'xc_cnt_0p9',
    'xc_cnt_0p96',
    'xc_att_w_t0p1',
    'xc_att_et1_t0p1',
    'xc_sim_top10',
    'xc_sim_std',
    'xe_src1_max_w',
    'xe_src2_max_w',
    'xh_lift',
    'xh_mix20',
    'xb_cos_ui_cpct',
    'xb_emb_hist_max_w_cpct',
    'xb_xa_sim_max_cgap',
    'xf_rel_knn10',
    'xl_sim_max_20',
    'xl_sim_max_64',
    'xl_cat_f3_gap',
    'xl_cat_last_et1_recency',
]
RAW = [
    'feed_id',
    'timestamp',
    'category_id',
    'f3',
    'item_id',
    'item_id__embedding_idx',
    'user_embedding',
    'history__category_id',
    'history__event_type',
    'history__event_source',
    'history__item_id__embedding_idx',
]


def fit_transitions(files: list[Path], alpha: float = 10.0) -> dict[str, np.ndarray]:
    cnt = np.zeros((NCAT, NCAT))
    freq = np.zeros(NCAT)
    for f in files:
        for h in read_feeds([f], ['history__category_id'])['history__category_id'].to_list():
            if not h:
                continue
            a = np.array([x if x is not None and 0 <= x < NCAT - 1 else NCAT - 1 for x in h], np.int64)
            np.add.at(freq, a, 1)
            if len(a) > 1:
                np.add.at(cnt, (a[1:], a[:-1]), 1)
    prior = freq / max(freq.sum(), 1)
    return {'trans': (cnt + alpha * prior[None, :]) / (cnt.sum(1, keepdims=True) + alpha), 'prior': prior}


def _mmax(S, mask):
    m = np.where(mask, S, -np.inf).max(1) if S.shape[1] else np.full(len(S), -np.inf)
    return np.where(np.isfinite(m), m, np.nan)


def _mmean(S, mask):
    c = mask.sum(1)
    return np.where(c > 0, (S * mask).sum(1) / np.maximum(c, 1), np.nan)


def _topk(S, mask, k):
    if S.shape[1] == 0:
        return np.full(len(S), np.nan)
    Z = np.where(mask, S, -np.inf)
    kk = min(k, Z.shape[1])
    part = -np.partition(-Z, kk - 1, axis=1)[:, :kk]
    fin = np.isfinite(part)
    c = fin.sum(1)
    return np.where(c > 0, np.where(fin, part, 0).sum(1) / np.maximum(c, 1), np.nan)


def _pool(S, mask, tau, extra=0.0):
    Z = np.where(mask, S / tau + extra, -np.inf)
    mz = Z.max(1, keepdims=True)
    mz = np.where(np.isfinite(mz), mz, 0)
    e = np.exp(Z - mz)
    se = e.sum(1)
    return np.where(mask.any(1), (e * np.where(mask, S, 0)).sum(1) / np.maximum(se, 1e-12), np.nan), mz[:, 0], se


def _group_pct_gap(g, x, ng):
    v = np.isfinite(x)
    n = len(x)
    xf = np.where(v, x, -np.inf)
    o = np.lexsort((xf, g))
    gs, xs = g[o], xf[o]
    newg = np.r_[True, gs[1:] != gs[:-1]]
    gstart = np.maximum.accumulate(np.where(newg, np.arange(n), 0))
    pos = (np.arange(n) - gstart + 1).astype(np.float64)
    rid = np.cumsum(newg | np.r_[True, xs[1:] != xs[:-1]]) - 1
    r = np.empty(n)
    r[o] = (np.bincount(rid, pos) / np.bincount(rid))[rid]
    ninv = np.bincount(g, ~v, ng)
    nval = np.bincount(g, v, ng)
    pct = np.where(v, (r - ninv[g] - 1) / np.maximum(nval[g] - 1, 1), np.nan)
    gmax = np.full(ng, -np.inf)
    np.maximum.at(gmax, g[v], x[v])
    return pct, np.where(v, gmax[g] - x, np.nan)


def compute(
    row: dict, emb: np.ndarray, emb_idx: np.ndarray, hist_emb_idx: np.ndarray, aux: dict
) -> dict[str, np.ndarray]:
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        out = _compute(row, emb, emb_idx, hist_emb_idx, aux)
    M = len(emb_idx)
    return {k: np.broadcast_to(np.asarray(out[k], np.float32), (M,)).copy() for k in COLUMNS}


def _compute(row, emb, emb_idx, hist_emb_idx, aux):
    cat = np.asarray(row['category_id'], np.int64)
    cat = np.where((cat < 0) | (cat >= NCAT - 1), NCAT - 1, cat)
    M = len(cat)
    out = {k: np.full(M, np.nan) for k in COLUMNS}
    cmiss = emb_idx < 0
    V = emb[np.maximum(emb_idx, 0)].astype(np.float32)
    V[cmiss] = 0
    Vn = V / np.maximum(np.linalg.norm(V, axis=1), 1e-6)[:, None]
    u = np.asarray(row['user_embedding'], np.float32)
    nu = max(float(np.linalg.norm(u)), 1e-6)
    cos_ui = np.where(cmiss, np.nan, Vn @ u / nu)
    uc, g = np.unique(cat, return_inverse=True)
    ng = len(uc)
    f3 = np.asarray(row['f3'], np.float64)
    cf3 = np.bincount(g, f3) / np.bincount(g)
    out['xl_cat_f3_gap'] = (cf3.max() - cf3)[g]
    hc = np.array(
        [x if x is not None and 0 <= x < NCAT - 1 else NCAT - 1 for x in (row['history__category_id'] or [])], np.int64
    )
    et = np.array([x if x is not None else 0 for x in (row['history__event_type'] or [])], np.int64)
    src = np.array([x if x is not None else -1 for x in (row['history__event_source'] or [])], np.int64)
    H = len(hc)
    C = Vn @ Vn.T
    vp = ~cmiss[:, None] & ~cmiss[None, :]
    np.fill_diagonal(vp, False)
    if H:
        hv = hist_emb_idx >= 0
        Hh = emb[np.maximum(hist_emb_idx, 0)].astype(np.float32)
        Hh[~hv] = 0
        Hn = Hh / np.maximum(np.linalg.norm(Hh, axis=1), 1e-6)[:, None]
        S = Vn @ Hn.T
        w = np.exp(-np.arange(H, dtype=np.float32) / HL)
    else:
        hv = np.zeros(0, bool)
        S = np.zeros((M, 0), np.float32)
        w = np.zeros(0, np.float32)
        Hn = np.zeros((0, V.shape[1]), np.float32)
    ok = hv[None, :] & ~cmiss[:, None]
    cm = cat[:, None] == hc[None, :]
    is1 = et == 1
    ehmw = _mmax(S * w[None, :], ok)
    if H:
        same = ok & cm
        out['xa_sim_max'] = _mmax(S, same)
        out['xa_sim_top3'] = _topk(S, same, 3)
        first = np.where(same.any(1), same.argmax(1), -1)
        out['xa_sim_last'] = np.where(first >= 0, S[np.arange(M), np.maximum(first, 0)], np.nan)
        out['xa_sim_et1_max'] = _mmax(S, same & is1[None, :])
        out['xa_same_minus_other'] = out['xa_sim_max'] - np.nan_to_num(_mmax(S, ok & ~cm), nan=0.0)
        for key, msk in (('xa_cent_cos', hv), ('xa_cent_et1_cos', hv & is1)):
            res = np.full(M, np.nan)
            for c in uc:
                ev = msk & (hc == c)
                if ev.any():
                    cc = (Hn[ev] * w[ev][:, None]).sum(0)
                    cc /= max(float(np.linalg.norm(cc)), 1e-6)
                    rows = (cat == c) & ~cmiss
                    res[rows] = Vn[rows] @ cc
            out[key] = res
        nvh = ok.sum(1)
        for t, key in ((0.05, 'xc_att_t0p05'), (0.1, 'xc_att_t0p1')):
            out[key], mz, se = _pool(S, ok, t)
            if t == 0.05:
                out['xc_lse_t0p05'] = np.where(
                    ok.any(1), t * (mz + np.log(np.maximum(se, 1e-30))) - t * np.log(np.maximum(nvh, 1)), np.nan
                )
        out['xc_cnt_0p9'] = ((S >= 0.90) & ok).sum(1)
        out['xc_cnt_0p96'] = ((S >= 0.96) & ok).sum(1)
        out['xc_att_w_t0p1'] = _pool(S, ok, 0.1, np.log(np.maximum(w, 1e-12))[None, :])[0]
        out['xc_att_et1_t0p1'] = _pool(S, ok & is1[None, :], 0.1)[0]
        mu = _mmean(S, ok)
        out['xc_sim_std'] = np.sqrt(np.maximum(_mmean(S * S, ok) - mu**2, 0))
        out['xc_sim_top10'] = _topk(S, ok, 10)
        for s in (1, 2):
            out[f'xe_src{s}_max_w'] = _mmax(S * w[None, :], ok & (src == s)[None, :])
        T, prior = aux['trans'], aux['prior']
        k = min(20, H)
        ww = w[:k] / w[:k].sum()
        mix = (ww[:, None] * T[hc[:k]]).sum(0)
        out['xh_mix20'] = mix[cat]
        out['xh_lift'] = mix[cat] / np.maximum(prior[cat], 1e-9)
        for kk in (20, 64):
            out[f'xl_sim_max_{kk}'] = _mmax(S[:, :kk], ok[:, :kk])
        c1 = cm & is1[None, :]
        out['xl_cat_last_et1_recency'] = np.where(c1.any(1), np.log1p(c1.argmax(1)), np.nan)
    else:
        out['xc_cnt_0p9'] = np.zeros(M)
        out['xc_cnt_0p96'] = np.zeros(M)
    if M > 1:
        kk = min(10, M - 1)
        Zc = np.where(vp, C, -np.inf)
        idx = np.argpartition(-Zc, kk - 1, axis=1)[:, :kk]
        nb = np.take_along_axis(Zc, idx, 1)
        nbv = np.where(np.isfinite(nb), ehmw[idx], np.nan)
        out['xf_rel_knn10'] = ehmw - np.nanmean(nbv, axis=1)
    out['xb_cos_ui_cpct'] = _group_pct_gap(g, cos_ui, ng)[0]
    out['xb_emb_hist_max_w_cpct'] = _group_pct_gap(g, ehmw, ng)[0]
    out['xb_xa_sim_max_cgap'] = _group_pct_gap(g, np.asarray(out['xa_sim_max'], np.float64), ng)[1]
    return out


def build_file(
    file: Path, emb: np.ndarray, remap: np.ndarray | None, aux: dict, max_negatives: int | None, seed: int
) -> pl.DataFrame:
    feeds = read_feeds([file], RAW + (['target'] if max_negatives is not None else []))
    blocks = []
    for row in feeds.iter_rows(named=True):
        ei = np.asarray(row['item_id__embedding_idx'], np.int64)
        hi = np.asarray(row['history__item_id__embedding_idx'] or [], np.int64)
        if remap is not None:
            ei, hi = _translate(ei, remap), _translate(hi, remap)
        feats = compute(row, emb, ei, hi, aux)
        block = {
            'feed_id': np.full(len(ei), row['feed_id'], np.int64),
            'item_id': np.asarray(row['item_id'], np.int64),
            **feats,
        }
        if max_negatives is not None:
            keep = _negative_mask(np.asarray(row['target']), row['feed_id'], max_negatives, seed)
            block = {k: v[keep] for k, v in block.items()}
        blocks.append(block)
    return pl.DataFrame({k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}).sort('feed_id', 'item_id')


_W: dict = {}


def _init(spec, rspec, aux, max_negatives, seed):
    handles = [shared_memory.SharedMemory(name=spec[0])]
    _W['emb'] = np.ndarray(spec[1], np.dtype(spec[2]), buffer=handles[0].buf)
    _W['remap'] = None
    if rspec:
        handles.append(shared_memory.SharedMemory(name=rspec[0]))
        _W['remap'] = np.ndarray(rspec[1], np.dtype(rspec[2]), buffer=handles[1].buf)
    _W.update(handles=handles, aux=aux, max_negatives=max_negatives, seed=seed)


def _work(job):
    file, out = job
    build_file(file, _W['emb'], _W['remap'], _W['aux'], _W['max_negatives'], _W['seed']).write_parquet(out)
    return out


def _share(a):
    s = shared_memory.SharedMemory(create=True, size=max(a.nbytes, 1))
    np.ndarray(a.shape, a.dtype, buffer=s.buf)[:] = a
    return s, (s.name, a.shape, a.dtype.str)


def build_split(
    split_dir: Path,
    files: list[Path],
    out_dir: Path,
    aux: dict,
    max_negatives: int | None,
    seed: int,
    workers: int,
    batch_files: int = 16,
    in_memory_rows: int = 6_000_000,
    log=print,
) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = '1'
    table = load_embeddings(split_dir, in_memory=False)
    todo = [(f, out_dir / f'{f.stem}.parquet') for f in files]
    todo = [(f, o) for f, o in todo if not o.exists()]
    t0 = time.time()
    batches = (
        [todo]
        if table.shape[0] <= in_memory_rows
        else [todo[i : i + batch_files] for i in range(0, len(todo), batch_files)]
    )
    for k, batch in enumerate(batches):
        if not batch:
            continue
        if table.shape[0] <= in_memory_rows:
            emb, remap = np.asarray(table), None
        else:
            remap = needed_rows([f for f, _ in batch])
            emb = gather_rows(table, remap)
        se, spec = _share(emb)
        sr, rspec = _share(remap) if remap is not None else (None, None)
        try:
            with get_context('spawn').Pool(
                workers, initializer=_init, initargs=(spec, rspec, aux, max_negatives, seed)
            ) as pool:
                pool.map(_work, batch, chunksize=1)
        finally:
            se.close()
            se.unlink()
            if sr is not None:
                sr.close()
                sr.unlink()
        log(f'interactions: batch {k + 1}/{len(batches)} ({len(batch)} files) | {time.time() - t0:.0f}s')
    return [o for _, o in [(f, out_dir / f'{f.stem}.parquet') for f in files]]
