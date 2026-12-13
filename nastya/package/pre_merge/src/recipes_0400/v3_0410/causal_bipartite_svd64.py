from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

from ln import data as LN_D
from recipes_0400.common.constants import CUT_DAYS, TRAIN_LAST_DAY, moscow_day

N_SVD64_FEATURES = 16


def _group_z(code: np.ndarray, x: np.ndarray, nf: int) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    cnt = np.bincount(code, minlength=nf).astype(np.float64)
    mean = np.bincount(code, weights=x, minlength=nf) / np.maximum(cnt, 1.0)
    diff = x - mean[code]
    std = np.sqrt(np.maximum(np.bincount(code, weights=diff * diff, minlength=nf) / np.maximum(cnt, 1.0), 1e-12))
    return np.clip(diff / std[code], -6.0, 6.0).astype(np.float32)


def fit_bipartite_item_svd(
    u_ids: np.ndarray,
    i_ids: np.ndarray,
    weights: np.ndarray,
    n_components: int = 64,
    seed: int = 82,
) -> tuple[dict[int, int], np.ndarray, np.ndarray]:
    """Fit IDF-normalized randomized truncated SVD on sparse user-item matrix -> item embeddings [N_items, D]."""
    uniq_u, u_idx = np.unique(u_ids, return_inverse=True)
    uniq_i, i_idx = np.unique(i_ids, return_inverse=True)
    n_u, n_i = len(uniq_u), len(uniq_i)
    k = min(n_components, max(1, min(n_u, n_i) - 1))

    mat = sparse.csr_matrix((weights.astype(np.float32), (u_idx, i_idx)), shape=(n_u, n_i), dtype=np.float32)

    u_deg = np.asarray(mat.sum(axis=1)).ravel()
    i_deg = np.asarray(mat.sum(axis=0)).ravel()
    d_u_inv = 1.0 / np.sqrt(np.maximum(u_deg, 1.0))
    d_i_inv = 1.0 / np.sqrt(np.maximum(i_deg, 1.0))
    mat_norm = sparse.diags(d_u_inv) @ mat @ sparse.diags(d_i_inv)

    _, S, Vt = randomized_svd(mat_norm, n_components=k, n_iter=5, random_state=seed)

    V = (Vt.T * np.sqrt(np.maximum(S, 1e-8))[None, :]).astype(np.float32)
    if k < n_components:
        V = np.pad(V, ((0, 0), (0, n_components - k)), mode='constant')
    item_to_row = {int(it): idx for idx, it in enumerate(uniq_i.tolist())}
    return item_to_row, V, i_deg.astype(np.float32)


def extract_svd64_features_for_arrays(
    c_off: np.ndarray,
    h_off: np.ndarray,
    c_item: np.ndarray,
    c_cat: np.ndarray,
    h_item: np.ndarray,
    h_et: np.ndarray,
    item_to_row: dict[int, int],
    V: np.ndarray,
    i_deg: np.ndarray,
    warm_train_cand_set: set[int],
) -> np.ndarray:
    """Compute 16D strictly causal collaborative SVD64 features for one split."""
    nf = len(c_off) - 1
    n_cand = len(c_item)
    D = V.shape[1]
    out = np.zeros((n_cand, N_SVD64_FEATURES), dtype=np.float32)
    if n_cand == 0 or len(V) == 0:
        return out

    V_norm = np.linalg.norm(V, axis=1, keepdims=True)
    V_unit = V / np.maximum(V_norm, 1e-8)
    V16_unit = V[:, :16] / np.maximum(np.linalg.norm(V[:, :16], axis=1, keepdims=True), 1e-8)
    V48_unit = V[:, 16:] / np.maximum(np.linalg.norm(V[:, 16:], axis=1, keepdims=True), 1e-8)

    c_idx = np.fromiter((item_to_row.get(int(it), -1) for it in c_item), dtype=np.int32, count=n_cand)
    h_idx = np.fromiter((item_to_row.get(int(it), -1) for it in h_item), dtype=np.int32, count=len(h_item))

    valid_c = c_idx >= 0
    cat_centroids: dict[int, np.ndarray] = {}
    if valid_c.any():
        ucats = np.unique(c_cat[valid_c])
        for cat_id in ucats.tolist():
            m = valid_c & (c_cat == cat_id)
            cen = V_unit[c_idx[m]].mean(axis=0)
            cn = float(np.linalg.norm(cen))
            cat_centroids[cat_id] = (cen / max(cn, 1e-8)).astype(np.float32)

    et_w_lut = np.array([1.0, 1.0, 3.0, 7.0, 7.0, 7.0, 7.0, 7.0], dtype=np.float32)
    M = np.diff(c_off).astype(np.int64)
    code = np.repeat(np.arange(nf, dtype=np.int64), M)

    for fi in range(nf):
        ca, cb = int(c_off[fi]), int(c_off[fi + 1])
        ha, hb = int(h_off[fi]), int(h_off[fi + 1])
        ci = c_idx[ca:cb]
        cm = ci >= 0
        if not cm.any():
            continue
        vc = V[ci[cm]]
        vcu = V_unit[ci[cm]]
        v16 = V16_unit[ci[cm]]
        v48 = V48_unit[ci[cm]]
        c_locs = np.flatnonzero(cm) + ca

        out[c_locs, 8] = np.log1p(V_norm[ci[cm], 0])
        out[c_locs, 14] = np.log1p(i_deg[ci[cm]])

        for loc_i, it_val in zip(c_locs, c_item[c_locs]):
            if int(it_val) not in warm_train_cand_set:
                out[loc_i, 15] = 1.0

        for loc_i, r_idx, cat_id in zip(c_locs, ci[cm], c_cat[c_locs]):
            cen = cat_centroids.get(int(cat_id))
            if cen is not None:
                out[loc_i, 13] = float(np.dot(V_unit[r_idx], cen))

        if hb <= ha:
            continue
        hi = h_idx[ha:hb]
        hm = hi >= 0
        if not hm.any():
            continue
        hi_v = hi[hm]
        het_v = np.clip(h_et[ha:hb][hm], 0, 7)

        pos_w = np.exp(np.linspace(0.0, -1.5, len(hi_v), dtype=np.float32))
        w = et_w_lut[het_v] * pos_w
        vh = V[hi_v]
        u_vec = (w[:, None] * vh).sum(axis=0) / max(float(w.sum()), 1e-6)
        u_n = float(np.linalg.norm(u_vec))
        u_unit = u_vec / max(u_n, 1e-8)
        u16_unit = u_vec[:16] / max(float(np.linalg.norm(u_vec[:16])), 1e-8)
        u48_unit = u_vec[16:] / max(float(np.linalg.norm(u_vec[16:])), 1e-8)

        out[c_locs, 0] = vc @ u_vec
        out[c_locs, 1] = vcu @ u_unit
        out[c_locs, 2] = v16 @ u16_unit
        out[c_locs, 3] = v48 @ u48_unit
        out[c_locs, 9] = np.log1p(u_n)

        last5 = V_unit[hi_v[:5]]
        sim5 = vcu @ last5.T
        out[c_locs, 4] = sim5.max(axis=1)
        out[c_locs, 5] = sim5.mean(axis=1)

        hi_mask = het_v >= 2
        if hi_mask.any():
            vh_hi = V_unit[hi_v[hi_mask][:16]]
            sim_hi = vcu @ vh_hi.T
            out[c_locs, 6] = sim_hi.max(axis=1)
            out[c_locs, 7] = sim_hi.mean(axis=1)

    out[:, 10] = _group_z(code, out[:, 1], nf)
    out[:, 11] = _group_z(code, out[:, 0], nf)
    out[:, 12] = _group_z(code, out[:, 4], nf)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def build_causal_svd64_for_store(
    store: Path, train_tags: list[str] | None = None, n_components: int = 64, seed: int = 82
) -> None:
    meta_p = store / 'svd64_v3_meta.json'
    version = 'past_snapshot_v2'
    if meta_p.exists():
        old = json.loads(meta_p.read_text())
        if old.get('version') != version:
            raise ValueError('Legacy SVD features found. Build in a fresh store to preserve old checkpoints.')
        return
    t0 = time.time()
    train_tags = list(train_tags or LN_D.train_tags())
    cuts = [20704, CUT_DAYS['k7'], CUT_DAYS['k4'], TRAIN_LAST_DAY + 1]

    parts, warm = [], []
    for tag in train_tags:
        st = store / tag
        with np.load(st / 'feeds.npz') as f:
            day = moscow_day(f['ts'])
            uid = np.repeat(f['user_id'], np.diff(f['h_off']))
            hday = np.repeat(day, np.diff(f['h_off']))
            cday = np.repeat(day, np.diff(f['c_off']))
        with np.load(st / 'hist.npz') as h:
            typ = h['typ']
        with np.load(st / 'cand.npz') as c:
            warm.append(pl.DataFrame({'item': c['item'], 'day': cday}).group_by('item').agg(pl.col('day').min()))
        events = pl.DataFrame(
            {
                'uid': uid,
                'item_id': np.load(st / 'hitem.npy'),
                'day': hday,
                'window': np.searchsorted(cuts, hday, side='right'),
                'w': np.where(typ >= 3, 7.0, np.where(typ == 2, 3.0, 1.0)).astype(np.float32),
            }
        ).filter(pl.col('uid') != 0)
        parts.append(events.group_by(['uid', 'item_id', 'window']).agg(pl.col('day').min(), pl.col('w').max()))
    hist_df = pl.concat(parts)
    warm_df = pl.concat(warm).group_by('item').agg(pl.col('day').min())
    del parts, warm, events

    def _fit_cutoff(day):
        sub = (
            hist_df.filter(pl.col('day') < day).group_by(['uid', 'item_id']).agg(pl.col('day').min(), pl.col('w').max())
        )
        ic = sub.group_by('item_id').len().filter(pl.col('len') >= 2).select('item_id')
        sub = sub.join(ic, on='item_id', how='inner')
        if sub.is_empty():
            return {}, np.empty((0, n_components), np.float32), np.empty(0, np.float32)
        w = sub['w'].to_numpy() * np.exp(-(day - 1 - sub['day'].to_numpy()) / 12.0)
        return fit_bipartite_item_svd(
            sub['uid'].to_numpy(), sub['item_id'].to_numpy(), w, n_components=n_components, seed=seed
        )

    def _export_split(tg, svd_pack, out_name, window=None):
        st = store / tg
        with np.load(st / 'feeds.npz') as f:
            coff, hoff = f['c_off'].astype(np.int64), f['h_off'].astype(np.int64)
            feed_days = moscow_day(f['ts'])
        with np.load(st / 'cand.npz') as c:
            c_item, c_cat = c['item'].astype(np.int64), c['cat'].astype(np.int32)
        with np.load(st / 'hist.npz') as h:
            h_et = h['typ'].astype(np.int8)
        h_item = np.asarray(np.load(st / 'hitem.npy'), dtype=np.int64)
        if window is None:
            feats = extract_svd64_features_for_arrays(
                coff, hoff, c_item, c_cat, h_item, h_et, *svd_pack, warm_train_cands
            )
            np.save(st / out_name, feats.astype(np.float16))
            return
        lo, hi = window
        keep = (feed_days >= lo) & (feed_days < hi)
        n, h = np.diff(coff), np.diff(hoff)
        ci, hist = np.repeat(keep, n), np.repeat(keep, h)
        path = st / (out_name + '.part')
        if lo == cuts[0]:
            dst = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=(len(c_item), N_SVD64_FEATURES))
            dst[:] = 0
        else:
            dst = np.load(path, mmap_mode='r+')
        dst[ci] = extract_svd64_features_for_arrays(
            np.r_[0, n[keep].cumsum()],
            np.r_[0, h[keep].cumsum()],
            c_item[ci],
            c_cat[ci],
            h_item[hist],
            h_et[hist],
            *svd_pack,
            warm_train_cands,
        )
        dst.flush()
        del dst
        if hi == cuts[-1]:
            path.replace(st / out_name)

    for i, cut in enumerate(cuts):
        graph = _fit_cutoff(cut)
        warm_train_cands = set(warm_df.filter(pl.col('day') < cut)['item'].to_list())
        if i < len(cuts) - 1:
            for tag in train_tags:
                _export_split(tag, graph, 'svd64_16d.npy', (cut, cuts[i + 1]))
        if cut in (CUT_DAYS['k4'], CUT_DAYS['k7']):
            suffix = 'k4' if cut == CUT_DAYS['k4'] else 'k7'
            _export_split('val', graph, f'svd64_16d_{suffix}.npy')
        if cut == cuts[-1]:
            for tag in ('val', 'test'):
                _export_split(tag, graph, 'svd64_16d.npy')
        del graph, warm_train_cands

    meta_p.write_text(
        json.dumps(
            {
                'version': version,
                'cuts': cuts,
                'n_features': N_SVD64_FEATURES,
                'n_components': n_components,
                'elapsed_sec': round(time.time() - t0, 1),
            },
            indent=2,
        )
    )
    print(f'[svd64] Exported causal 16D SVD64 features across all splits in {time.time() - t0:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--dim', type=int, default=64)
    ap.add_argument('--seed', type=int, default=82)
    args = ap.parse_args()
    build_causal_svd64_for_store(Path(args.store), n_components=args.dim, seed=args.seed)


if __name__ == '__main__':
    main()
