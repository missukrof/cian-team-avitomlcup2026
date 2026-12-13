from __future__ import annotations

import gc
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recipes_0400.common.constants import EMB_DIM, N_CATS, N_SRC, N_TYP, user_group_key

TEMPORAL_CUTS = (20704, 20708, 20711, 20715)


def orthogonal_procrustes(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Find exact orthogonal matrix Q (Q^T Q = I) minimizing ||src @ Q - dst||_F."""
    m = src.astype(np.float64).T @ dst.astype(np.float64)
    u, _, vt = np.linalg.svd(m, full_matrices=False)
    return (u @ vt).astype(np.float32)


def user_loo_fold(user_id: np.ndarray, feed_id: np.ndarray, n_folds: int = 4) -> np.ndarray:
    """Deterministic K-fold assignment grouped by user_group_key (bug B4 safe)."""
    gk = user_group_key(user_id, feed_id).astype(np.uint64)
    h = gk + np.uint64(0x9E3779B97F4A7C15)
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    h = h ^ (h >> np.uint64(31))
    return (h % np.uint64(n_folds)).astype(np.int32)


class CompactItemContentIndex:
    """Memory-safe sorted array lookup item_id -> (eidx into Tables.E, cat_id). Uses ~0.3 GB on full Avito."""

    def __init__(self, uniq_items: np.ndarray, eidx: np.ndarray, cat: np.ndarray, E_table: torch.Tensor):
        self.items = uniq_items.astype(np.int64)
        self.eidx = eidx.astype(np.int32)
        self.cat = cat.astype(np.uint8)
        self.E_table = E_table

    @classmethod
    def from_split(cls, sp, tables) -> 'CompactItemContentIndex':
        c_eidx = sp.c_eidx.cpu().numpy()
        c_cat = sp.c_cat.cpu().numpy()
        ok = c_eidx >= 0
        if not ok.any():
            return cls(np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.uint8), tables.E)
        items = sp.item[ok]
        order = np.argsort(items, kind='mergesort')
        s_it = items[order]
        first = np.r_[True, s_it[1:] != s_it[:-1]]
        idx_first = order[first]
        return cls(items[idx_first], c_eidx[ok][idx_first], c_cat[ok][idx_first], tables.E)

    def gather(self, query_items: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (unit float32 [N, 128], cat int64 [N]) for query_items; zeros where absent."""
        n = len(query_items)
        embs = np.zeros((n, EMB_DIM), dtype=np.float32)
        cats = np.zeros(n, dtype=np.int64)
        if n == 0 or len(self.items) == 0:
            return embs, cats
        j = np.searchsorted(self.items, query_items)
        hit = (j < len(self.items)) & (self.items[np.minimum(j, len(self.items) - 1)] == query_items)
        if hit.any():
            jj = j[hit]
            e_rows = self.eidx[jj]

            hit_pos = np.flatnonzero(hit)
            for a in range(0, len(hit_pos), 100_000):
                b = min(a + 100_000, len(hit_pos))
                er = torch.from_numpy(e_rows[a:b].astype(np.int64)).to(self.E_table.device)
                v = self.E_table[er].cpu().numpy().astype(np.float32)
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
                embs[hit_pos[a:b]] = v
            cats[hit] = self.cat[jj].astype(np.int64)
        return embs, cats


class PriorResidualBehavioralModel(nn.Module):
    def __init__(self, n_warm: int, dim: int = 32, mode: str = 'dir'):
        super().__init__()
        assert mode in ('dir', 'sym')
        self.n_warm = n_warm
        self.dim = dim
        self.mode = mode

        self.prior_v = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, dim))
        self.cat_emb = nn.Embedding(N_CATS, 16)
        self.delta_v = nn.Embedding(max(n_warm, 1), dim)
        nn.init.zeros_(self.delta_v.weight)

        if mode == 'dir':
            self.prior_u = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, dim))
            self.delta_u = nn.Embedding(max(n_warm, 1), dim)
            nn.init.zeros_(self.delta_u.weight)
            self.rel_typ = nn.Embedding(N_TYP, dim)
            self.rel_src = nn.Embedding(N_SRC, dim)
            nn.init.zeros_(self.rel_typ.weight)
            nn.init.zeros_(self.rel_src.weight)
        else:
            self.prior_u = self.prior_v
            self.delta_u = self.delta_v
            self.rel_typ = None
            self.rel_src = None

    def encode_v(self, content: torch.Tensor, cat: torch.Tensor, warm_idx: torch.Tensor) -> torch.Tensor:
        p = self.prior_v(torch.cat([content, self.cat_emb(cat.clamp(0, N_CATS - 1))], dim=-1))
        has_w = warm_idx >= 0
        dv = self.delta_v(warm_idx.clamp_min(0)) * has_w.unsqueeze(-1).float()
        return F.normalize(p + dv, dim=-1)

    def encode_u(
        self,
        content: torch.Tensor,
        cat: torch.Tensor,
        warm_idx: torch.Tensor,
        typ: torch.Tensor | None = None,
        src: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = self.prior_u(torch.cat([content, self.cat_emb(cat.clamp(0, N_CATS - 1))], dim=-1))
        has_w = warm_idx >= 0
        du = self.delta_u(warm_idx.clamp_min(0)) * has_w.unsqueeze(-1).float()
        out = p + du
        if self.rel_typ is not None and typ is not None and src is not None:
            out = out + self.rel_typ(typ.clamp(0, N_TYP - 1)) + self.rel_src(src.clamp(0, N_SRC - 1))
        return F.normalize(out, dim=-1)


class BehavioralTable:
    """In-memory lookup of learned behavioral vectors (U, V) + PriorNet fallback + MAP counts."""

    def __init__(
        self,
        name: str,
        dim: int,
        warm_items: np.ndarray,
        V_warm: np.ndarray,
        U_warm: np.ndarray,
        counts: np.ndarray,
        model: PriorResidualBehavioralModel,
        Q_align: np.ndarray | None = None,
    ):
        self.name = name
        self.dim = dim
        self.warm_items = np.asarray(warm_items, dtype=np.int64)
        self.V_warm = V_warm.astype(np.float32) if Q_align is None else (V_warm @ Q_align).astype(np.float32)
        self.U_warm = U_warm.astype(np.float32) if Q_align is None else (U_warm @ Q_align).astype(np.float32)
        self.counts = np.asarray(counts, dtype=np.float32)
        self.model = model.eval()
        self.Q_align = None if Q_align is None else torch.from_numpy(Q_align.astype(np.float32))

    @torch.no_grad()
    def lookup_vectors(
        self,
        item_ids: torch.Tensor,
        content: torch.Tensor,
        has_content: torch.Tensor,
        cat: torch.Tensor,
        side: str = 'V',
        *,
        typ: torch.Tensor | None = None,
        src: torch.Tensor | None = None,
        drop_warm: torch.Tensor | None = None,
        twin_map: 'SimHashColdTwins | None' = None,
    ) -> dict:
        dev = item_ids.device
        shape = item_ids.shape
        flat_ids = item_ids.reshape(-1).cpu().numpy()
        n = len(flat_ids)

        if len(self.warm_items):
            j = np.searchsorted(self.warm_items, flat_ids)
            hit = (j < len(self.warm_items)) & (self.warm_items[np.minimum(j, len(self.warm_items) - 1)] == flat_ids)
        else:
            j = np.zeros(n, dtype=np.int64)
            hit = np.zeros(n, dtype=np.bool_)

        if drop_warm is not None:
            hit = hit & (~drop_warm.reshape(-1).cpu().numpy())

        warm_idx = np.where(hit, j, -1)
        is_twin = np.zeros(n, dtype=np.bool_)

        if twin_map is not None and (~hit).any():
            cold_pos = np.flatnonzero(~hit & has_content.reshape(-1).cpu().numpy())
            if len(cold_pos):
                c_emb = content.reshape(-1, EMB_DIM)[cold_pos].cpu().numpy()
                c_cat = cat.reshape(-1)[cold_pos].cpu().numpy()
                borrowed = twin_map.query(c_emb, c_cat)
                got = borrowed >= 0
                if got.any():
                    if getattr(twin_map, 'warm_ids', None) is not None and len(self.warm_items) > 0:
                        b_ids = twin_map.warm_ids[borrowed[got]]
                        bj = np.searchsorted(self.warm_items, b_ids)
                        bok = (bj < len(self.warm_items)) & (
                            self.warm_items[np.minimum(bj, len(self.warm_items) - 1)] == b_ids
                        )
                        if bok.any():
                            pos_ok = cold_pos[got][bok]
                            warm_idx[pos_ok] = bj[bok]
                            is_twin[pos_ok] = True
                    else:
                        bok = borrowed[got] < len(self.warm_items)
                        if bok.any():
                            pos_ok = cold_pos[got][bok]
                            warm_idx[pos_ok] = borrowed[got][bok]
                            is_twin[pos_ok] = True

        m_dev = next(self.model.parameters()).device
        if m_dev != dev and dev.type == 'cuda':
            self.model.to(dev)
            m_dev = dev
        c_flat = content.reshape(-1, EMB_DIM).to(m_dev)
        cat_flat = cat.reshape(-1).to(m_dev)
        w_t = torch.full((n,), -1, dtype=torch.long, device=m_dev)
        if side == 'V':
            vec = self.model.encode_v(c_flat, cat_flat, w_t)
        else:
            tp_f = None if typ is None else typ.reshape(-1).to(m_dev)
            sr_f = None if src is None else src.reshape(-1).to(m_dev)
            vec = self.model.encode_u(c_flat, cat_flat, w_t, typ=tp_f, src=sr_f)
        if self.Q_align is not None:
            vec = vec @ self.Q_align.to(m_dev)
        vec = vec.to(dev)

        use_tab = warm_idx >= 0
        if use_tab.any():
            src_mat = self.V_warm if side == 'V' else self.U_warm
            tab_v = torch.from_numpy(src_mat[warm_idx[use_tab]]).to(dev)
            if side == 'U' and self.model.rel_typ is not None and typ is not None and src is not None:
                rel = self.model.rel_typ(typ.reshape(-1)[use_tab].clamp(0, N_TYP - 1).to(m_dev)) + self.model.rel_src(
                    src.reshape(-1)[use_tab].clamp(0, N_SRC - 1).to(m_dev)
                )
                if self.Q_align is not None:
                    rel = rel @ self.Q_align.to(m_dev)
                tab_v = tab_v + rel.to(dev)
            vec[torch.from_numpy(use_tab).to(dev)] = F.normalize(tab_v, dim=-1)

        ok = has_content.reshape(-1) | torch.from_numpy(use_tab).to(dev)
        vec = F.normalize(vec, dim=-1) * ok.unsqueeze(-1).float()
        cnt = np.where(use_tab, self.counts[np.maximum(warm_idx, 0)], 0.0).astype(np.float32)

        return {
            'v': vec.view(*shape, self.dim),
            'ok': ok.view(*shape),
            'warm': torch.from_numpy(hit).to(dev).view(*shape),
            'twin': torch.from_numpy(is_twin).to(dev).view(*shape),
            'logc': torch.from_numpy(np.log1p(cnt) / 6.0).to(dev).view(*shape),
        }


class SimHashColdTwins:
    """Per-category SimHash LSH index finding warm behavioral twins (cos >= 0.97) for cold items."""

    def __init__(
        self,
        warm_emb: np.ndarray,
        warm_cat: np.ndarray,
        *,
        warm_ids: np.ndarray | None = None,
        n_bits: int = 12,
        n_tables: int = 4,
        cos_thr: float = 0.97,
        seed: int = 42,
    ):
        self.cos_thr = float(cos_thr)
        self.n_tables = int(n_tables)
        self.n_bits = int(n_bits)
        self.warm_emb = warm_emb.astype(np.float32)
        self.warm_cat = warm_cat.astype(np.int32)
        self.warm_ids = None if warm_ids is None else np.asarray(warm_ids, dtype=np.int64)
        rng = np.random.default_rng(seed)
        self.planes = rng.normal(0, 1.0, size=(n_tables, EMB_DIM, n_bits)).astype(np.float32)
        self.buckets: list[dict[tuple[int, int], np.ndarray]] = [{} for _ in range(n_tables)]

        if len(warm_emb) == 0:
            return
        pow2 = 1 << np.arange(n_bits, dtype=np.int64)
        for t in range(n_tables):
            codes = ((self.warm_emb @ self.planes[t]) >= 0).astype(np.int64) @ pow2

            gkey = self.warm_cat.astype(np.int64) * (1 << n_bits) + codes
            order = np.argsort(gkey, kind='mergesort')
            sg = gkey[order]
            uniq_g, starts, counts = np.unique(sg, return_index=True, return_counts=True)
            mask_bit = (1 << n_bits) - 1
            bkt = {}
            for g, st, cnt in zip(uniq_g, starts, counts):
                bkt[(int(g >> n_bits), int(g & mask_bit))] = order[st : st + min(int(cnt), 64)]
            self.buckets[t] = bkt

    def query(self, emb: np.ndarray, cat: np.ndarray) -> np.ndarray:
        n = len(emb)
        out = np.full(n, -1, dtype=np.int64)
        if len(self.warm_emb) == 0 or n == 0:
            return out
        pow2 = 1 << np.arange(self.n_bits, dtype=np.int64)
        all_codes = [((emb @ self.planes[t]) >= 0).astype(np.int64) @ pow2 for t in range(self.n_tables)]

        for i in range(n):
            c = int(cat[i])
            cands = []
            for t in range(self.n_tables):
                arr = self.buckets[t].get((c, int(all_codes[t][i])))
                if arr is not None:
                    cands.append(arr)
            if not cands:
                continue
            cand_idx = np.unique(np.concatenate(cands))
            dots = self.warm_emb[cand_idx] @ emb[i]
            best_k = int(np.argmax(dots))
            if float(dots[best_k]) >= self.cos_thr:
                out[i] = int(cand_idx[best_k])
        return out


class ExactCoVisTable:
    def __init__(self, uniq_items: np.ndarray, pair_keys: np.ndarray, pair_vals: np.ndarray):
        self.uniq_items = uniq_items.astype(np.int64)
        self.ni = len(self.uniq_items)
        self.pair_keys = pair_keys.astype(np.uint64)
        self.pair_vals = pair_vals.astype(np.float32)

    @classmethod
    def build_from_histories(
        cls,
        h_items: np.ndarray,
        h_off: np.ndarray,
        feed_mask: np.ndarray,
        *,
        window: int = 4,
        max_feeds: int = 200_000,
        max_vocab: int = 250_000,
        max_pairs: int = 2_000_000,
        min_deg: int = 2,
        seed: int = 42,
    ) -> 'ExactCoVisTable':
        feeds = np.flatnonzero(feed_mask)
        if len(feeds) == 0:
            return cls(np.zeros(0, np.int64), np.zeros(0, np.uint64), np.zeros(0, np.float32))
        if len(feeds) > max_feeds:
            feeds = np.sort(np.random.default_rng(seed).choice(feeds, size=max_feeds, replace=False))

        lens = (h_off[feeds + 1] - h_off[feeds]).astype(np.int64)
        tot = int(lens.sum())
        if tot == 0:
            return cls(np.zeros(0, np.int64), np.zeros(0, np.uint64), np.zeros(0, np.float32))
        ev_pos = np.repeat(h_off[feeds], lens) + (
            np.arange(tot, dtype=np.int64) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
        )
        seq_all = h_items[ev_pos]
        feed_of = np.repeat(np.arange(len(feeds), dtype=np.int64), lens)
        ok = seq_all > 0
        seq_all, feed_of = seq_all[ok], feed_of[ok]
        if len(seq_all) < 2:
            return cls(np.zeros(0, np.int64), np.zeros(0, np.uint64), np.zeros(0, np.float32))

        u_it, u_cnt = np.unique(seq_all, return_counts=True)
        keep_v = u_cnt >= min_deg
        u_it, u_cnt = u_it[keep_v], u_cnt[keep_v]
        if len(u_it) > max_vocab:
            top_i = np.argpartition(-u_cnt, max_vocab)[:max_vocab]
            ord_t = np.argsort(u_it[top_i])
            u_it, u_cnt = u_it[top_i][ord_t], u_cnt[top_i][ord_t]
        ni = len(u_it)
        if ni < 2:
            return cls(np.zeros(0, np.int64), np.zeros(0, np.uint64), np.zeros(0, np.float32))

        idx = np.searchsorted(u_it, seq_all)
        in_v = (idx < ni) & (u_it[np.minimum(idx, ni - 1)] == seq_all)
        cid = idx[in_v].astype(np.uint64)
        fid = feed_of[in_v]

        keys_list, w_list = [], []
        ni_u = np.uint64(ni)
        for d in range(1, window + 1):
            if len(cid) <= d:
                break
            same_f = (fid[:-d] == fid[d:]) & (cid[:-d] != cid[d:])
            if not same_f.any():
                continue
            a = cid[:-d][same_f]
            b = cid[d:][same_f]
            lo_p = np.minimum(a, b)
            hi_p = np.maximum(a, b)
            keys_list.append(lo_p * ni_u + hi_p)
            w_list.append(np.full(len(lo_p), 1.0 / d, dtype=np.float32))

        if not keys_list:
            return cls(u_it, np.zeros(0, np.uint64), np.zeros(0, np.float32))

        all_k = np.concatenate(keys_list)
        all_w = np.concatenate(w_list)
        del keys_list, w_list
        order = np.argsort(all_k, kind='mergesort')
        sk = all_k[order]
        sw = all_w[order]
        del all_k, all_w, order

        change = np.r_[True, sk[1:] != sk[:-1]]
        starts = np.flatnonzero(change)
        uniq_k = sk[starts]
        sum_w = np.add.reduceat(sw, starts)
        del sk, sw, change, starts

        a_idx = (uniq_k // ni_u).astype(np.int64)
        b_idx = (uniq_k % ni_u).astype(np.int64)
        deg = u_cnt.astype(np.float64)
        norm_w = sum_w / np.sqrt(np.maximum(deg[a_idx] * deg[b_idx], 1.0))
        val = np.log1p(10.0 * norm_w).astype(np.float32)

        if len(uniq_k) > max_pairs:
            top_p = np.argpartition(-val, max_pairs)[:max_pairs]
            ord_p = np.argsort(uniq_k[top_p])
            uniq_k = uniq_k[top_p][ord_p]
            val = val[top_p][ord_p]

        return cls(u_it, uniq_k, val)

    def _lookup_pairs_vec(self, a_ids: np.ndarray, b_ids: np.ndarray) -> np.ndarray:
        """Vectorized lookup for flat equal-length arrays a_ids, b_ids -> float32 weights."""
        n = len(a_ids)
        out = np.zeros(n, dtype=np.float32)
        if n == 0 or self.ni == 0 or len(self.pair_keys) == 0:
            return out
        ja = np.searchsorted(self.uniq_items, a_ids)
        jb = np.searchsorted(self.uniq_items, b_ids)
        ok = (
            (a_ids > 0)
            & (b_ids > 0)
            & (a_ids != b_ids)
            & (ja < self.ni)
            & (jb < self.ni)
            & (self.uniq_items[np.minimum(ja, self.ni - 1)] == a_ids)
            & (self.uniq_items[np.minimum(jb, self.ni - 1)] == b_ids)
        )
        if not ok.any():
            return out
        ia = ja[ok].astype(np.uint64)
        ib = jb[ok].astype(np.uint64)
        pk = np.minimum(ia, ib) * np.uint64(self.ni) + np.maximum(ia, ib)
        pos = np.searchsorted(self.pair_keys, pk)
        hit = (pos < len(self.pair_keys)) & (self.pair_keys[np.minimum(pos, len(self.pair_keys) - 1)] == pk)
        if hit.any():
            ok_idx = np.flatnonzero(ok)[hit]
            out[ok_idx] = self.pair_vals[pos[hit]]
        return out

    def _map_ids(self, ids: np.ndarray) -> np.ndarray:
        """Map item_id array -> vocab index in [0, ni-1], or -1 if absent (runs once on B*M instead of B*M*L!)."""
        if self.ni == 0 or ids.size == 0:
            return np.full(ids.shape, -1, dtype=np.int32)
        flat = ids.reshape(-1)
        j = np.searchsorted(self.uniq_items, flat)
        ok = (flat > 0) & (j < self.ni) & (self.uniq_items[np.minimum(j, self.ni - 1)] == flat)
        return np.where(ok, j, -1).astype(np.int32).reshape(ids.shape)

    def _lookup_mapped_pairs(self, ia_grid: np.ndarray, ib_grid: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Fast pair lookup on already-mapped vocab indices (only queries valid warm-warm pairs!)."""
        out = np.zeros(ia_grid.shape, dtype=np.float32)
        if self.ni == 0 or len(self.pair_keys) == 0:
            return out
        ok = mask & (ia_grid >= 0) & (ib_grid >= 0) & (ia_grid != ib_grid)
        if not ok.any():
            return out
        ia = ia_grid[ok].astype(np.uint64)
        ib = ib_grid[ok].astype(np.uint64)
        pk = np.minimum(ia, ib) * np.uint64(self.ni) + np.maximum(ia, ib)
        pos = np.searchsorted(self.pair_keys, pk)
        hit = (pos < len(self.pair_keys)) & (self.pair_keys[np.minimum(pos, len(self.pair_keys) - 1)] == pk)
        if hit.any():
            vals = np.zeros(len(pk), dtype=np.float32)
            vals[hit] = self.pair_vals[pos[hit]]
            out[ok] = vals
        return out

    def batch_matrices(self, citem: torch.Tensor, hitem: torch.Tensor, cm: torch.Tensor, hm: torch.Tensor) -> dict:
        dev = cm.device
        B, M = cm.shape
        L = hm.shape[1]
        ci_idx = self._map_ids(citem.cpu().numpy())
        hi_idx = self._map_ids(hitem.cpu().numpy())
        cm_np = cm.cpu().numpy()
        hm_np = hm.cpu().numpy()

        ch = self._lookup_mapped_pairs(
            np.broadcast_to(ci_idx[:, :, None], (B, M, L)),
            np.broadcast_to(hi_idx[:, None, :], (B, M, L)),
            cm_np[:, :, None] & hm_np[:, None, :],
        )
        S = self._lookup_mapped_pairs(
            np.broadcast_to(ci_idx[:, :, None], (B, M, M)),
            np.broadcast_to(ci_idx[:, None, :], (B, M, M)),
            cm_np[:, :, None] & cm_np[:, None, :],
        )

        ch_t = torch.from_numpy(ch).to(dev)
        S_t = torch.from_numpy(S).to(dev)

        ar = torch.arange(L, device=dev)[None]
        rec_w = (0.9 ** ar.float()) * hm.float()
        cv_sum = ch_t.sum(-1)
        cv_max = ch_t.max(-1).values
        cv_cnt = (ch_t > 0).float().sum(-1)
        cv_rec = (ch_t * rec_w[:, None, :]).sum(-1)
        cv_max8 = (ch_t * (ar < 8)[:, None, :].float()).max(-1).values
        cv_max32 = (ch_t * (ar < 32)[:, None, :].float()).max(-1).values
        cv_candidate_max = S_t.max(-1).values
        cv_candidate_mean = S_t.sum(-1) / cm.float().sum(1, keepdim=True).clamp_min(1.0)
        cv_has = (cv_cnt > 0).float()

        mf = cm.float()
        n_m = mf.sum(1, keepdim=True).clamp_min(1.0)
        mu_s = (cv_sum * mf).sum(1, keepdim=True) / n_m
        sd_s = (((cv_sum - mu_s) ** 2 * mf).sum(1, keepdim=True) / n_m).sqrt().clamp_min(1e-2)
        z_sum = ((cv_sum - mu_s) / sd_s).clamp(-6.0, 6.0)
        mu_m = (cv_max * mf).sum(1, keepdim=True) / n_m
        sd_m = (((cv_max - mu_m) ** 2 * mf).sum(1, keepdim=True) / n_m).sqrt().clamp_min(1e-2)
        z_max = ((cv_max - mu_m) / sd_m).clamp(-6.0, 6.0)

        X = (
            torch.stack(
                [
                    cv_sum,
                    cv_max,
                    torch.log1p(cv_cnt) / 3.0,
                    cv_rec,
                    cv_max8,
                    cv_max32,
                    cv_candidate_max,
                    cv_candidate_mean,
                    cv_has,
                    z_sum,
                    z_max,
                ],
                dim=-1,
            )
            * cm.unsqueeze(-1).float()
        )
        return {'ch': ch_t, 'S': S_t, 'X': X}


class AudienceProfileTable:
    """Compact int8-quantized user-embedding centroids per item (~64 MB RAM for 500k items!)."""

    def __init__(self, uniq_items: np.ndarray, cent_int8: np.ndarray, counts: np.ndarray):
        self.items = uniq_items.astype(np.int64)
        self.cent = cent_int8.astype(np.int8)
        self.cnt = counts.astype(np.int32)

    @classmethod
    def build(
        cls,
        h_items: np.ndarray,
        h_off: np.ndarray,
        u_emb: np.ndarray,
        user_id: np.ndarray,
        feed_id: np.ndarray,
        feed_mask: np.ndarray,
        *,
        max_feeds: int = 250_000,
        max_items: int = 350_000,
        min_users: int = 2,
        seed: int = 43,
    ) -> 'AudienceProfileTable':
        feeds = np.flatnonzero(feed_mask)
        if len(feeds) == 0:
            return cls(np.zeros(0, np.int64), np.zeros((0, EMB_DIM), np.int8), np.zeros(0, np.int32))
        if len(feeds) > max_feeds:
            feeds = np.sort(np.random.default_rng(seed).choice(feeds, size=max_feeds, replace=False))

        lens = (h_off[feeds + 1] - h_off[feeds]).astype(np.int64)
        tot = int(lens.sum())
        if tot == 0:
            return cls(np.zeros(0, np.int64), np.zeros((0, EMB_DIM), np.int8), np.zeros(0, np.int32))
        ev_pos = np.repeat(h_off[feeds], lens) + (
            np.arange(tot, dtype=np.int64) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
        )
        seq = h_items[ev_pos]
        f_idx = np.repeat(feeds, lens)
        ok = seq > 0
        seq, f_idx = seq[ok], f_idx[ok]
        if len(seq) == 0:
            return cls(np.zeros(0, np.int64), np.zeros((0, EMB_DIM), np.int8), np.zeros(0, np.int32))

        u_it, u_cnt = np.unique(seq, return_counts=True)
        keep = u_cnt >= min_users
        u_it, u_cnt = u_it[keep], u_cnt[keep]
        if len(u_it) > max_items:
            top = np.argpartition(-u_cnt, max_items)[:max_items]
            ord_t = np.argsort(u_it[top])
            u_it, u_cnt = u_it[top][ord_t], u_cnt[top][ord_t]
        ni = len(u_it)
        if ni == 0:
            return cls(np.zeros(0, np.int64), np.zeros((0, EMB_DIM), np.int8), np.zeros(0, np.int32))

        idx = np.searchsorted(u_it, seq)
        in_v = (idx < ni) & (u_it[np.minimum(idx, ni - 1)] == seq)
        ii = idx[in_v]
        fi = f_idx[in_v]

        sums = np.zeros((ni, EMB_DIM), dtype=np.float32)
        cnts = np.zeros(ni, dtype=np.int32)
        u_f = u_emb.astype(np.float32)
        u_f /= np.maximum(np.linalg.norm(u_f, axis=1, keepdims=True), 1e-6)
        for a in range(0, len(ii), 200_000):
            b = min(a + 200_000, len(ii))
            np.add.at(sums, ii[a:b], u_f[fi[a:b]])
            np.add.at(cnts, ii[a:b], 1)

        norms = np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-6)
        cent_i8 = np.clip(np.round((sums / norms) * 127.0), -127, 127).astype(np.int8)
        return cls(u_it, cent_i8, cnts)

    def batch_features(self, citem: torch.Tensor, u_emb: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
        """Vectorized 4 audience features [cos_aud, log1p(cnt)/6, has_aud, cos_aud_z]."""
        dev = cm.device
        B, M = cm.shape
        out = np.zeros((B, M, 4), dtype=np.float32)
        if len(self.items) == 0:
            return torch.from_numpy(out).to(dev)

        ci_np = citem.cpu().numpy()
        cm_np = cm.cpu().numpy()
        u_np = F.normalize(u_emb.float(), dim=-1).cpu().numpy()

        flat_c = ci_np.reshape(-1)
        j = np.searchsorted(self.items, flat_c)
        hit = cm_np.reshape(-1) & (j < len(self.items)) & (self.items[np.minimum(j, len(self.items) - 1)] == flat_c)
        if hit.any():
            hp = np.flatnonzero(hit)
            jj = j[hp]
            b_idx = hp // M
            m_idx = hp % M
            c_vec = self.cent[jj].astype(np.float32) / 127.0
            dots = np.einsum('ij,ij->i', u_np[b_idx], c_vec)
            out[b_idx, m_idx, 0] = dots
            out[b_idx, m_idx, 1] = np.log1p(self.cnt[jj].astype(np.float32)) / 6.0
            out[b_idx, m_idx, 2] = 1.0
        for b in range(B):
            m_i = np.flatnonzero(cm_np[b])
            if len(m_i) > 1:
                v = out[b, m_i, 0]
                sd = float(v.std())
                if sd > 1e-2:
                    out[b, m_i, 3] = np.clip((v - float(v.mean())) / sd, -6.0, 6.0)
        return torch.from_numpy(out).to(dev)


def train_behavioral_table(
    *,
    name: str,
    mode: str,
    h_items: np.ndarray,
    h_off: np.ndarray,
    h_cat: np.ndarray,
    h_typ: np.ndarray,
    h_src: np.ndarray,
    content_index: CompactItemContentIndex,
    feed_mask: np.ndarray,
    dim: int = 32,
    min_count: int = 5,
    max_warm: int = 250_000,
    max_feeds: int = 250_000,
    steps: int = 120,
    batch_pairs: int = 1024,
    lr: float = 3e-3,
    map_lambda: float = 0.05,
    device: str = 'cpu',
    seed: int = 42,
    Q_align_ref: BehavioralTable | None = None,
) -> BehavioralTable:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = torch.device(device)

    sel_feeds = np.flatnonzero(feed_mask)
    if len(sel_feeds) > max_feeds:
        sel_feeds = np.sort(rng.choice(sel_feeds, size=max_feeds, replace=False))

    lens = (h_off[sel_feeds + 1] - h_off[sel_feeds]).astype(np.int64)
    tot = int(lens.sum())
    if tot < 4:
        model = PriorResidualBehavioralModel(n_warm=1, dim=dim, mode=mode)
        return BehavioralTable(
            name,
            dim,
            np.zeros(0, np.int64),
            np.zeros((0, dim), np.float32),
            np.zeros((0, dim), np.float32),
            np.zeros(0, np.float32),
            model,
        )

    ev_pos = np.repeat(h_off[sel_feeds], lens) + (
        np.arange(tot, dtype=np.int64) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
    )
    seq = h_items[ev_pos]
    tps = h_typ[ev_pos]
    srs = h_src[ev_pos]
    f_of = np.repeat(np.arange(len(sel_feeds), dtype=np.int64), lens)
    ok = seq > 0
    seq, tps, srs, f_of = seq[ok], tps[ok], srs[ok], f_of[ok]

    u_it, u_cnt = np.unique(seq, return_counts=True)
    keep_w = u_cnt >= min_count
    warm_items, warm_cnt = u_it[keep_w], u_cnt[keep_w].astype(np.float32)
    if len(warm_items) > max_warm:
        top = np.argpartition(-warm_cnt, max_warm)[:max_warm]
        ord_t = np.argsort(warm_items[top])
        warm_items, warm_cnt = warm_items[top][ord_t], warm_cnt[top][ord_t]
    n_warm = len(warm_items)

    warm_emb, warm_cat = content_index.gather(warm_items)
    model = PriorResidualBehavioralModel(n_warm=max(n_warm, 1), dim=dim, mode=mode).to(dev)

    if n_warm >= 4:
        j = np.searchsorted(warm_items, seq)
        w_idx = np.where((j < n_warm) & (warm_items[np.minimum(j, n_warm - 1)] == seq), j, -1)

        ws_l, wd_l, rt_l, rs_l = [], [], [], []
        win = 6 if mode == 'dir' else 4
        for d in range(1, win + 1):
            if len(w_idx) <= d:
                break

            same_f = (f_of[:-d] == f_of[d:]) & (w_idx[:-d] >= 0) & (w_idx[d:] >= 0) & (w_idx[:-d] != w_idx[d:])
            if mode == 'dir':
                same_f &= tps[:-d] == 1
            if not same_f.any():
                continue
            ws_l.append(w_idx[d:][same_f])
            wd_l.append(w_idx[:-d][same_f])
            rt_l.append(tps[d:][same_f].astype(np.int64))
            rs_l.append(srs[d:][same_f].astype(np.int64))
            if mode == 'sym':
                ws_l.append(w_idx[:-d][same_f])
                wd_l.append(w_idx[d:][same_f])
                rt_l.append(tps[:-d][same_f].astype(np.int64))
                rs_l.append(srs[:-d][same_f].astype(np.int64))

        if ws_l:
            ws = np.concatenate(ws_l)
            wd = np.concatenate(wd_l)
            rt_arr = np.concatenate(rt_l)
            rs_arr = np.concatenate(rs_l)
            del ws_l, wd_l, rt_l, rs_l

            if len(ws) > 3_000_000:
                sub = rng.choice(len(ws), size=3_000_000, replace=False)
                ws, wd, rt_arr, rs_arr = ws[sub], wd[sub], rt_arr[sub], rs_arr[sub]

            if len(ws) >= 8:
                freq = np.maximum(warm_cnt, 1.0)
                p_neg = freq**0.75
                p_neg /= p_neg.sum()
                log_q = torch.from_numpy(np.log(np.maximum(p_neg, 1e-12)).astype(np.float32)).to(dev)
                inv_cnt = torch.from_numpy((map_lambda / np.maximum(warm_cnt, 1.0)).astype(np.float32)).to(dev)
                w_emb_t = torch.from_numpy(warm_emb).to(dev)
                w_cat_t = torch.from_numpy(warm_cat).to(dev)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                n_pairs = len(ws)
                n_neg = min(64, max(4, n_warm - 1))

                model.train()
                for _ in range(steps):
                    bi = rng.integers(0, n_pairs, size=min(batch_pairs, n_pairs))
                    s_i = torch.from_numpy(ws[bi]).to(dev)
                    d_i = torch.from_numpy(wd[bi]).to(dev)
                    rt_i = torch.from_numpy(rt_arr[bi]).to(dev)
                    rs_i = torch.from_numpy(rs_arr[bi]).to(dev)
                    neg_i = torch.from_numpy(rng.choice(n_warm, size=n_neg, p=p_neg)).to(dev)

                    u_vec = model.encode_u(w_emb_t[s_i], w_cat_t[s_i], s_i, typ=rt_i, src=rs_i)
                    v_pos = model.encode_v(w_emb_t[d_i], w_cat_t[d_i], d_i)
                    v_neg = model.encode_v(w_emb_t[neg_i], w_cat_t[neg_i], neg_i)

                    pos_logit = (u_vec * v_pos).sum(-1) * 8.0
                    neg_logit = (u_vec @ v_neg.T) * 8.0
                    if mode == 'dir':
                        logits = torch.cat(
                            [(pos_logit - log_q[d_i]).unsqueeze(1), neg_logit - log_q[neg_i].unsqueeze(0)], dim=1
                        )
                        loss = F.cross_entropy(logits, torch.zeros(len(bi), dtype=torch.long, device=dev))
                    else:
                        loss = F.softplus(-pos_logit).mean() + F.softplus(neg_logit).mean()

                    reg = (inv_cnt[d_i] * (model.delta_v(d_i) ** 2).sum(-1)).mean()
                    if mode == 'dir':
                        reg = reg + (inv_cnt[s_i] * (model.delta_u(s_i) ** 2).sum(-1)).mean()
                    opt.zero_grad(set_to_none=True)
                    (loss + reg).backward()
                    opt.step()
            del ws, wd, rt_arr, rs_arr

    model.eval()
    with torch.no_grad():
        if n_warm > 0:
            V_chunks, U_chunks = [], []
            for a in range(0, n_warm, 50_000):
                b = min(a + 50_000, n_warm)
                we = torch.from_numpy(warm_emb[a:b]).to(dev)
                wc = torch.from_numpy(warm_cat[a:b]).to(dev)
                wi = torch.arange(a, b, device=dev)
                V_chunks.append(model.encode_v(we, wc, wi).cpu().numpy())
                U_chunks.append(model.encode_u(we, wc, wi).cpu().numpy())
            V_np = np.concatenate(V_chunks, axis=0)
            U_np = np.concatenate(U_chunks, axis=0)
        else:
            V_np = np.zeros((0, dim), dtype=np.float32)
            U_np = np.zeros((0, dim), dtype=np.float32)

    Q = None
    if Q_align_ref is not None and n_warm > 0 and len(Q_align_ref.warm_items) > 0:
        common, ia, ib = np.intersect1d(warm_items, Q_align_ref.warm_items, return_indices=True)
        if len(common) >= dim:
            Q = orthogonal_procrustes(V_np[ia], Q_align_ref.V_warm[ib])

    del seq, tps, srs, f_of, warm_emb, warm_cat
    gc.collect()
    print(f'[cf_table] {name} ({mode}) warm={n_warm} in {time.time() - t0:.1f}s', flush=True)
    return BehavioralTable(
        name=name,
        dim=dim,
        warm_items=warm_items,
        V_warm=V_np,
        U_warm=U_np,
        counts=warm_cnt,
        model=model.cpu(),
        Q_align=Q,
    )
