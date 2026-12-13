from __future__ import annotations

import numpy as np

from recipes_0400.common.constants import CUT_DAYS, TRAIN_DAY0, TRAIN_LAST_DAY, moscow_day

POP_COLUMNS = [
    'log_imp',
    'log_clk',
    'smooth_ctr',
    'log_imp_cap50',
    'log_hist',
    'is_cold_cand',
    'seen_in_hist_only',
    'pop_age',
    'pop_cover',
    'ctr_z',
]
N_POP_FEATURES = len(POP_COLUMNS)
AGE_LAGS = (2, 4, 6, 8, 10, 12)


class CausalAgePopTable:
    """Per-day cumulative item impression/click/history counts over train for exact aged lookup."""

    def __init__(self, store, train_tags: list[str], allowed_items: np.ndarray | None = None):
        self.day0 = TRAIN_DAY0
        self.n_days = TRAIN_LAST_DAY - TRAIN_DAY0 + 1
        allow_sorted = np.unique(np.asarray(allowed_items, dtype=np.int64)) if allowed_items is not None else None

        def _filter_allowed(arr: np.ndarray) -> np.ndarray | None:
            if allow_sorted is None or len(allow_sorted) == 0:
                return None
            idx = np.searchsorted(allow_sorted, arr)
            return (idx < len(allow_sorted)) & (allow_sorted[np.minimum(idx, len(allow_sorted) - 1)] == arr)

        imp_items, imp_days, imp_clk = [], [], []
        h_items, h_days = [], []

        for t in train_tags:
            p = store / t
            with np.load(p / 'feeds.npz') as f:
                days = moscow_day(f['ts'])
                M = np.diff(f['c_off']).astype(np.int64)
                H = np.diff(f['h_off']).astype(np.int64)
            with np.load(p / 'cand.npz') as c:
                ci = c['item'].astype(np.int64)
                cd = np.repeat(days, M)
                cc = (c['tgt'] > 0).astype(np.int64)
                m = _filter_allowed(ci)
                if m is not None:
                    ci, cd, cc = ci[m], cd[m], cc[m]
                imp_items.append(ci)
                imp_days.append(cd)
                imp_clk.append(cc)
            if (p / 'hitem.npy').exists():
                hi = np.load(p / 'hitem.npy').astype(np.int64)
                hd = np.repeat(days, H)
                ok = hi > 0
                hi, hd = hi[ok], hd[ok]
                m = _filter_allowed(hi)
                if m is not None:
                    hi, hd = hi[m], hd[m]
                h_items.append(hi)
                h_days.append(hd)

        all_imp_i = np.concatenate(imp_items)
        all_imp_d = np.clip(np.concatenate(imp_days) - self.day0, 0, self.n_days - 1)
        all_imp_c = np.concatenate(imp_clk)

        all_h_i = np.concatenate(h_items) if h_items else np.zeros(0, np.int64)
        all_h_d = np.clip(np.concatenate(h_days) - self.day0, 0, self.n_days - 1) if h_days else np.zeros(0, np.int64)

        self.uniq = np.unique(np.concatenate([all_imp_i, all_h_i]))
        ni = len(self.uniq)

        imp_mat = np.zeros((ni, self.n_days), dtype=np.int32)
        clk_mat = np.zeros((ni, self.n_days), dtype=np.int32)
        hist_mat = np.zeros((ni, self.n_days), dtype=np.int32)

        idx_imp = np.searchsorted(self.uniq, all_imp_i)
        np.add.at(imp_mat, (idx_imp, all_imp_d), 1)
        pos_m = all_imp_c > 0
        if pos_m.any():
            np.add.at(clk_mat, (idx_imp[pos_m], all_imp_d[pos_m]), 1)
        if len(all_h_i):
            idx_h = np.searchsorted(self.uniq, all_h_i)
            np.add.at(hist_mat, (idx_h, all_h_d), 1)

        day_has_data = (imp_mat.sum(axis=0) > 0).astype(np.int32)
        np.cumsum(imp_mat, axis=1, out=imp_mat)
        np.cumsum(clk_mat, axis=1, out=clk_mat)
        np.cumsum(hist_mat, axis=1, out=hist_mat)
        self.cum_imp = imp_mat
        self.cum_clk = clk_mat
        self.cum_hist = hist_mat
        self.cum_active_days = np.cumsum(day_has_data)

    def lookup(
        self,
        item_ids: np.ndarray,
        feed_days: np.ndarray,
        c_off: np.ndarray,
        *,
        max_cut_day: int | None = None,
        sample_lag_rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Compute 10 aged popularity features per candidate row.

        Args:
          max_cut_day: hard exclusive cutoff (e.g. CUT_DAYS["k4"]=20712, CUT_DAYS["k7"]=20709, or fresh=1<<30).
          sample_lag_rng: if provided (train mode), samples a per-feed lag a in AGE_LAGS = {2,4,6,8,10,12}
                          so each feed sees strictly older train days <= feed_day - a.
        """
        n_rows = len(item_ids)
        nf = len(feed_days)
        M = np.diff(c_off).astype(np.int64)
        out = np.zeros((n_rows, N_POP_FEATURES), dtype=np.float32)
        if n_rows == 0 or len(self.uniq) == 0:
            return out

        if sample_lag_rng is not None:
            lags = sample_lag_rng.choice(AGE_LAGS, size=nf)
            cut_inc = np.minimum(feed_days - lags, TRAIN_LAST_DAY)
        else:
            hard_inc = TRAIN_LAST_DAY if max_cut_day is None else min(int(max_cut_day) - 1, TRAIN_LAST_DAY)
            cut_inc = np.minimum(feed_days - 1, hard_inc)

        cut_idx = cut_inc - self.day0
        row_cut = np.repeat(cut_idx, M)
        row_age = np.repeat(np.maximum(feed_days - cut_inc, 0).astype(np.float32), M)

        j = np.searchsorted(self.uniq, item_ids)
        found = (j < len(self.uniq)) & (self.uniq[np.minimum(j, len(self.uniq) - 1)] == item_ids) & (row_cut >= 0)

        imp = np.zeros(n_rows, dtype=np.float32)
        clk = np.zeros(n_rows, dtype=np.float32)
        hst = np.zeros(n_rows, dtype=np.float32)
        cov = np.zeros(n_rows, dtype=np.float32)

        if found.any():
            jj = j[found]
            cc = np.clip(row_cut[found], 0, self.n_days - 1)
            imp[found] = self.cum_imp[jj, cc]
            clk[found] = self.cum_clk[jj, cc]
            hst[found] = self.cum_hist[jj, cc]
        valid_cut = row_cut >= 0
        if valid_cut.any():
            cov[valid_cut] = self.cum_active_days[np.clip(row_cut[valid_cut], 0, self.n_days - 1)]

        smooth_ctr = (clk + 0.3) / (imp + 15.0)
        is_cold = (imp == 0).astype(np.float32)
        seen_in_hist_only = np.where((imp == 0) & (hst > 0), 1.0, 0.0).astype(np.float32)

        out[:, 0] = np.log1p(imp) / 8.0
        out[:, 1] = np.log1p(clk) / 5.0
        out[:, 2] = smooth_ctr
        out[:, 3] = np.log1p(np.minimum(imp, 50.0)) / 4.0
        out[:, 4] = np.log1p(hst) / 8.0
        out[:, 5] = is_cold
        out[:, 6] = seen_in_hist_only
        out[:, 7] = np.clip(row_age / 14.0, 0.0, 2.0)
        out[:, 8] = cov / 14.0

        code = np.repeat(np.arange(nf, dtype=np.int64), M)
        cnt = np.maximum(M, 1).astype(np.float64)
        v64 = smooth_ctr.astype(np.float64)
        mu = np.bincount(code, weights=v64, minlength=nf) / cnt
        var = np.bincount(code, weights=(v64 - mu[code]) ** 2, minlength=nf) / cnt
        sd = np.sqrt(np.maximum(var, 0.0))
        out[:, 9] = np.where(
            (M[code] > 1) & (sd[code] > 1e-4), np.clip((v64 - mu[code]) / np.maximum(sd[code], 1e-4), -6.0, 6.0), 0.0
        ).astype(np.float32)
        return out
