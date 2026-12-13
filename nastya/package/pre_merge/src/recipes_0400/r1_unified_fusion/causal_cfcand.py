from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from recipes_0400.common.constants import moscow_day, user_group_key

CF_COLUMNS = [
    's_50',
    'c_50',
    's_10',
    'c_10',
    's_200',
    'c_200',
    's_max',
    's_rel',
    'df_before',
    'lbase',
    's_50_z',
    's_50_r',
    's_10_z',
    's_10_r',
    's_200_z',
    's_200_r',
    'df_z',
    'df_r',
]
N_CF_FEATURES = len(CF_COLUMNS)


def _ranges_np(starts: np.ndarray, lens: np.ndarray) -> np.ndarray:
    lens = np.asarray(lens, dtype=np.int64)
    tot = int(lens.sum())
    if tot == 0:
        return np.zeros(0, dtype=np.int64)
    off = np.repeat(np.asarray(starts, dtype=np.int64) - np.r_[0, np.cumsum(lens)[:-1]], lens)
    return off + np.arange(tot, dtype=np.int64)


def _ranges_t(starts: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    lens = lens.long()
    tot = int(lens.sum())
    if tot == 0:
        return torch.zeros(0, dtype=torch.long, device=starts.device)
    csum = torch.cumsum(lens, 0) - lens
    return torch.repeat_interleave(starts.long() - csum, lens) + torch.arange(tot, device=starts.device)


def _within_feed_z_rank(c_off: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Fully vectorized within-feed z-score and centered percentile rank for columns of vals [rows, C]."""
    import polars as pl

    n_rows, n_cols = vals.shape
    if n_rows == 0:
        return np.zeros((0, 2 * n_cols), dtype=np.float32)
    M = np.diff(c_off).astype(np.int64)
    nf = len(M)
    code = np.repeat(np.arange(nf, dtype=np.int64), M)
    cnt = np.maximum(M, 1).astype(np.float64)
    denom_r = np.maximum(M - 1, 1).astype(np.float64)[code]

    out = np.zeros((n_rows, 2 * n_cols), dtype=np.float32)
    for j in range(n_cols):
        v = vals[:, j].astype(np.float64)
        mu = np.bincount(code, weights=v, minlength=nf) / cnt
        var = np.bincount(code, weights=(v - mu[code]) ** 2, minlength=nf) / cnt
        sd = np.maximum(np.sqrt(np.maximum(var, 0.0)), 1e-2)
        out[:, 2 * j] = np.clip((v - mu[code]) / sd[code], -6.0, 6.0).astype(np.float32)
        rk = pl.DataFrame({'c': code, 'v': v}).select(pl.col('v').rank('average').over('c') - 1.0)['v'].to_numpy()
        out[:, 2 * j + 1] = np.where(M[code] > 1, rk / denom_r - 0.5, 0.0).astype(np.float32)
    return out


def load_store_feeds(store: Path, tags: list[str]) -> dict:
    """Load candidate & history items and metadata from s10/v2 numpy stores."""
    fid, uid, day, M, H, item, hitem, tag_of, tgt = [], [], [], [], [], [], [], [], []
    for ti, t in enumerate(tags):
        p = store / t
        with np.load(p / 'feeds.npz') as f:
            fid.append(f['feed_id'].astype(np.int64))
            uid.append(f['user_id'].astype(np.int64))
            day.append(moscow_day(f['ts']))
            M.append(np.diff(f['c_off']).astype(np.int64))
            H.append(np.diff(f['h_off']).astype(np.int64))
            tag_of.append(np.full(len(f['feed_id']), ti, dtype=np.int32))
        with np.load(p / 'cand.npz') as c:
            item.append(c['item'].astype(np.int64))
            tgt.append(c['tgt'].astype(np.int8))
        h = np.load(p / 'hitem.npy').astype(np.int64)
        assert len(h) == int(H[-1].sum()), f'{t}: hitem.npy length mismatch'
        hitem.append(h)
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.int64)
    out = {
        'feed_id': cat(fid),
        'user_id': cat(uid),
        'day': cat(day),
        'M': cat(M),
        'H': cat(H),
        'item': cat(item),
        'tgt': np.concatenate(tgt) if tgt else np.zeros(0, np.int8),
        'h_item': cat(hitem),
        'tag_of': np.concatenate(tag_of) if tag_of else np.zeros(0, np.int32),
        'tags': list(tags),
    }
    out['c_off'] = np.r_[0, np.cumsum(out['M'])]
    out['h_off'] = np.r_[0, np.cumsum(out['H'])]
    return out


class CausalUserCF:
    def __init__(self, F: dict, *, df_cap: int = 5000, k_max: int = 200, device: str = 'cpu'):
        self.F = F
        self.df_cap = int(df_cap)
        self.k_max = int(k_max)
        self.dev = torch.device(device)

        nf = len(F['feed_id'])
        pkey = user_group_key(F['user_id'], F['feed_id'])
        _, self.person = np.unique(pkey, return_inverse=True)
        self.P = int(self.person.max()) + 1 if nf else 0

        ok = F['h_item'] > 0
        self.items = np.unique(F['h_item'][ok])
        self.NI = len(self.items)
        self.d0 = int(F['day'].min()) if nf else 0

        feed_of_ev = np.repeat(np.arange(nf, dtype=np.int64), F['H'])
        it_all = np.searchsorted(self.items, F['h_item'])

        fk = np.unique(feed_of_ev[ok] * max(self.NI, 1) + it_all[ok])
        self.q_feed = fk // max(self.NI, 1)
        self.q_item = fk % max(self.NI, 1)
        self.q_off = np.searchsorted(self.q_feed, np.arange(nf + 1))

        rel_day = (F['day'][feed_of_ev[ok]] - self.d0).astype(np.int64)
        assert int(rel_day.max(initial=0)) < 64, 'Day span exceeds 64'
        pk = (self.person[feed_of_ev[ok]] * max(self.NI, 1) + it_all[ok]) * 64 + rel_day
        pk = np.unique(pk)
        pp_it = pk // 64
        first = np.r_[True, pp_it[1:] != pp_it[:-1]]
        pp_it = pp_it[first]
        self.pp = pp_it // max(self.NI, 1)
        self.pi = pp_it % max(self.NI, 1)
        self.pd = (pk[first] % 64).astype(np.int16)

    def _build_snapshot(self, max_day_exclusive: int) -> dict | None:
        """Build idf, person norms, and CSR XT strictly using pairs with first_day < max_day_exclusive."""
        rel_cut = int(max_day_exclusive) - self.d0
        keep = self.pd < rel_cut
        if not keep.any() or self.NI == 0:
            return None
        pp = self.pp[keep]
        pi = self.pi[keep]
        n_persons = int(len(np.unique(pp)))
        df = np.bincount(pi, minlength=self.NI).astype(np.int64)
        idf = np.log(max(n_persons, 2) / np.maximum(df, 1)).astype(np.float32)
        simok = (df >= 2) & (df <= self.df_cap)
        w = np.where(simok[pi], idf[pi], 0.0)
        norm = np.sqrt(np.bincount(pp, weights=w * w, minlength=self.P)).astype(np.float32)

        m = simok[pi] & (norm[pp] > 0)
        if not m.any():
            return None
        o = np.argsort(pi[m], kind='stable')
        xt_person = pp[m][o]
        xt_val = (idf[pi[m]] / norm[pp[m]])[o].astype(np.float32)
        xt_off = np.searchsorted(pi[m][o], np.arange(self.NI + 1))

        p_off = np.searchsorted(pp, np.arange(self.P + 1))

        pair_key = pp * self.NI + pi

        t = lambda x, dt: torch.from_numpy(np.ascontiguousarray(x)).to(self.dev, dt)
        return {
            'n_persons': n_persons,
            'df': df,
            'idf_np': idf,
            'simok_np': simok,
            'pair_key': pair_key,
            'xt_off': t(xt_off, torch.int64),
            'xt_person': t(xt_person, torch.int64),
            'xt_val': t(xt_val, torch.float32),
            'p_off': t(p_off, torch.int64),
            'pi': t(pi, torch.int64),
            'idf': t(idf, torch.float32),
            'simok': t(simok, torch.bool),
        }

    def compute_for_feeds(
        self,
        feeds: np.ndarray,
        max_day_exclusive: int,
        chunk_feeds: int = 128,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute 18 causal User-CF features for `feeds` using ONLY pairs with first_day < max_day_exclusive."""
        feeds = np.asarray(feeds, dtype=np.int64)
        M = self.F['M'][feeds]
        rows = _ranges_np(self.F['c_off'][feeds], M)
        n_rows = len(rows)
        if n_rows == 0:
            return np.zeros((0, N_CF_FEATURES), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)

        snap = self._build_snapshot(max_day_exclusive)
        if snap is None:
            return (
                np.zeros((n_rows, N_CF_FEATURES), np.float32),
                np.zeros(n_rows, np.float32),
                np.zeros(n_rows, np.float32),
            )

        dev = self.dev
        q_off_t = torch.from_numpy(self.q_off).to(dev, torch.int64)
        q_item_t = torch.from_numpy(self.q_item).to(dev, torch.int64)
        person_t = torch.from_numpy(self.person).to(dev, torch.int64)

        nf = len(feeds)
        k_use = min(self.k_max, self.P)
        nb_i = torch.full((nf, self.k_max), -1, dtype=torch.int64, device=dev)
        nb_s = torch.zeros((nf, self.k_max), dtype=torch.float32, device=dev)

        fe_t = torch.from_numpy(feeds).to(dev, torch.int64)
        for a in range(0, nf, chunk_feeds):
            b = min(a + chunk_feeds, nf)
            fe = fe_t[a:b]
            nb = b - a
            qlo, qhi = q_off_t[fe], q_off_t[fe + 1]
            r = torch.repeat_interleave(torch.arange(nb, device=dev), qhi - qlo)
            qi = q_item_t[_ranges_t(qlo, qhi - qlo)]
            keep = snap['simok'][qi]
            r, qi = r[keep], qi[keep]
            if len(qi) == 0:
                continue
            qw = snap['idf'][qi]
            qn = torch.zeros(nb, device=dev).index_add_(0, r, qw * qw).sqrt().clamp_min(1e-12)
            U, inv = torch.unique(qi, return_inverse=True)
            A = torch.zeros((len(U), nb), dtype=torch.float32, device=dev)
            A[inv, r] = qw / qn[r]
            L = snap['xt_off'][U + 1] - snap['xt_off'][U]
            pos = _ranges_t(snap['xt_off'][U], L)
            if len(pos) == 0:
                continue
            cols = torch.repeat_interleave(torch.arange(len(U), device=dev), L)
            S_mat = torch.sparse_coo_tensor(
                torch.stack([snap['xt_person'][pos], cols]),
                snap['xt_val'][pos],
                (self.P, len(U)),
            )
            sim = torch.sparse.mm(S_mat, A)
            sim[person_t[fe], torch.arange(nb, device=dev)] = 0.0
            v, idx = torch.topk(sim, k_use, dim=0)
            v, idx = v.T, idx.T
            nb_i[a:b, :k_use] = torch.where(v > 0, idx, torch.full_like(idx, -1))
            nb_s[a:b, :k_use] = torch.where(v > 0, v, torch.zeros_like(v))

        row_feed = np.repeat(np.arange(nf, dtype=np.int64), M)
        cand_items = self.F['item'][rows]
        ci = np.searchsorted(self.items, cand_items)
        ci = np.where((ci < self.NI) & (self.items[np.minimum(ci, self.NI - 1)] == cand_items), ci, -1)

        ckey = torch.from_numpy(np.where(ci >= 0, row_feed * self.NI + ci, -1)).to(dev)
        ck_sorted, order = torch.sort(ckey)

        acc = {
            k: torch.zeros(n_rows, dtype=torch.float32, device=dev)
            for k in ('S50', 'C50', 'S10', 'C10', 'S200', 'C200', 'Smax')
        }
        v_all = nb_i.clamp(min=0)
        lens_nb = torch.where(nb_i >= 0, snap['p_off'][v_all + 1] - snap['p_off'][v_all], torch.zeros_like(nb_i))

        for a in range(0, nf, chunk_feeds):
            b = min(a + chunk_feeds, nf)
            L = lens_nb[a:b].reshape(-1)
            if int(L.sum()) == 0:
                continue
            fl = torch.arange(a, b, device=dev).repeat_interleave(self.k_max)
            kr = torch.arange(self.k_max, device=dev).repeat(b - a)
            pos = _ranges_t(snap['p_off'][v_all[a:b].reshape(-1)], L)
            rf = fl.repeat_interleave(L)
            rk = kr.repeat_interleave(L)
            rs = nb_s[a:b].reshape(-1).repeat_interleave(L)
            it = snap['pi'][pos]
            rkey = rf * self.NI + it
            j = torch.searchsorted(ck_sorted, rkey).clamp(max=max(n_rows - 1, 0))
            hit = ck_sorted[j] == rkey
            if not hit.any():
                continue
            tgt = order[j[hit]]
            rs_h, rk_h = rs[hit], rk[hit]
            acc['S200'].index_add_(0, tgt, rs_h)
            acc['C200'].index_add_(0, tgt, torch.ones_like(rs_h))
            acc['Smax'].scatter_reduce_(0, tgt, rs_h, reduce='amax')
            m50 = rk_h < 50
            if m50.any():
                acc['S50'].index_add_(0, tgt[m50], rs_h[m50])
                acc['C50'].index_add_(0, tgt[m50], torch.ones_like(rs_h[m50]))
            m10 = rk_h < 10
            if m10.any():
                acc['S10'].index_add_(0, tgt[m10], rs_h[m10])
                acc['C10'].index_add_(0, tgt[m10], torch.ones_like(rs_h[m10]))

        S50 = acc['S50'].double().cpu().numpy()
        C50 = acc['C50'].double().cpu().numpy()
        S10 = acc['S10'].double().cpu().numpy()
        C10 = acc['C10'].double().cpu().numpy()
        S200 = acc['S200'].double().cpu().numpy()
        C200 = acc['C200'].double().cpu().numpy()
        Smax = acc['Smax'].double().cpu().numpy()
        tot50 = nb_s[:, :50].sum(1).double().cpu().numpy()[row_feed]

        cii = np.maximum(ci, 0)
        dfb = np.where(ci >= 0, snap['df'][cii], 0).astype(np.float64)
        if len(snap['pair_key']):
            pk = self.person[feeds][row_feed] * self.NI + cii
            jj = np.minimum(np.searchsorted(snap['pair_key'], pk), len(snap['pair_key']) - 1)
            own = (ci >= 0) & (snap['pair_key'][jj] == pk)
            dfb = np.maximum(dfb - own, 0.0)

        lbase = np.full(n_rows, np.log1p(snap['n_persons']) / 15.0, dtype=np.float32)
        base = np.stack(
            [
                np.log1p(10.0 * S50),
                np.log1p(C50) / 3.0,
                np.log1p(10.0 * S10),
                np.log1p(C10) / 2.0,
                np.log1p(10.0 * S200),
                np.log1p(C200) / 4.0,
                Smax,
                np.where(tot50 > 0, S50 / np.maximum(tot50, 1e-12), 0.0),
                np.log1p(dfb) / 8.0,
                lbase,
            ],
            axis=1,
        ).astype(np.float32)

        local_c_off = np.r_[0, np.cumsum(M)]
        rel = _within_feed_z_rank(local_c_off, base[:, [0, 2, 4, 8]])
        X = np.concatenate([base, rel], axis=1).astype(np.float32)
        return X, S50.astype(np.float32), C50.astype(np.float32)


def build_causal_cf_for_store(
    store: Path,
    train_tags: list[str],
    out_name: str = 'cf18',
    *,
    df_cap: int = 5000,
    k_max: int = 200,
    device: str = 'cpu',
) -> dict:
    t0 = time.time()
    all_tags = list(train_tags) + ['val', 'test']
    F = load_store_feeds(store, all_tags)
    engine = CausalUserCF(F, df_cap=df_cap, k_max=k_max, device=device)

    n_train_tags = len(train_tags)
    val_tag_idx = n_train_tags
    test_tag_idx = n_train_tags + 1

    val_max_day = int(F['day'][F['tag_of'] == val_tag_idx].max()) + 1
    test_max_day = int(F['day'][F['tag_of'] == test_tag_idx].max()) + 1

    meta = {'name': out_name, 'columns': CF_COLUMNS, 'df_cap': df_cap, 'k_max': k_max, 'splits': {}}

    tr_mask = F['tag_of'] < n_train_tags
    tr_feeds = np.flatnonzero(tr_mask)
    tr_days = np.unique(F['day'][tr_feeds])

    per_tag_out = {}
    for ti, t in enumerate(train_tags):
        m_t = F['tag_of'] == ti
        n_rows_t = int(F['M'][m_t].sum())
        per_tag_out[ti] = np.zeros((n_rows_t, N_CF_FEATURES), dtype=np.float16)

    local_start = np.zeros(len(F['feed_id']), dtype=np.int64)
    for ti in range(len(all_tags)):
        idx = np.flatnonzero(F['tag_of'] == ti)
        if len(idx):
            local_start[idx] = np.r_[0, np.cumsum(F['M'][idx])[:-1]]

    tr_cov_num = 0
    tr_cov_den = 0
    for d in tr_days:
        day_feeds = tr_feeds[F['day'][tr_feeds] == d]
        X_d, _, C_d = engine.compute_for_feeds(day_feeds, max_day_exclusive=int(d))
        tr_cov_num += int((C_d > 0).sum())
        tr_cov_den += len(C_d)
        pos = 0
        for f in day_feeds:
            m = int(F['M'][f])
            ti = int(F['tag_of'][f])
            ls = int(local_start[f])
            per_tag_out[ti][ls : ls + m] = X_d[pos : pos + m].astype(np.float16)
            pos += m

    for ti, t in enumerate(train_tags):
        np.save(store / t / f'xcand_{out_name}.npy', per_tag_out[ti])
    meta['splits']['train'] = {'rows': tr_cov_den, 'coverage_k50': float(tr_cov_num / max(tr_cov_den, 1))}

    val_feeds = np.flatnonzero(F['tag_of'] == val_tag_idx)
    X_val, S_val, C_val = engine.compute_for_feeds(val_feeds, max_day_exclusive=val_max_day)
    np.save(store / 'val' / f'xcand_{out_name}.npy', X_val.astype(np.float16))
    meta['splits']['val'] = {'rows': len(X_val), 'coverage_k50': float((C_val > 0).mean()) if len(C_val) else 0.0}

    test_feeds = np.flatnonzero(F['tag_of'] == test_tag_idx)
    X_test, S_test, C_test = engine.compute_for_feeds(test_feeds, max_day_exclusive=test_max_day)
    np.save(store / 'test' / f'xcand_{out_name}.npy', X_test.astype(np.float16))
    meta['splits']['test'] = {'rows': len(X_test), 'coverage_k50': float((C_test > 0).mean()) if len(C_test) else 0.0}

    meta['elapsed_sec'] = round(time.time() - t0, 2)
    (store / f'cfcand_{out_name}.json').write_text(json.dumps(meta, indent=2))
    return meta
