from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np

from common import (
    OUT_ROOT,
    STORE_ROOT,
    list_train_shards,
    load_split_store,
    log,
    upload_to_gdrive,
)
from module1_disentangle import apply_f4_to_age


def profile_all_train() -> Dict[str, object]:
    t0 = time.time()
    out_dir = OUT_ROOT / 'taxonomy'
    out_dir.mkdir(parents=True, exist_ok=True)

    dis_dir = OUT_ROOT / 'disentangle'
    knot_dict = dict(np.load(dis_dir / 'f4_age_knots.npz'))
    basis = dict(np.load(dis_dir / 'disentangle_basis.npz'))

    train_shards = list_train_shards()

    cand_cnt = np.zeros(54, dtype=np.int64)
    click_cnt = np.zeros(54, dtype=np.int64)
    rand_cand_cnt = np.zeros(54, dtype=np.int64)
    rand_click_cnt = np.zeros(54, dtype=np.int64)
    f2_zero_cnt = np.zeros(54, dtype=np.int64)
    f2_home_cnt = np.zeros(54, dtype=np.int64)
    f5_pos_cnt = np.zeros(54, dtype=np.int64)
    f1_nz_cnt = np.zeros(54, dtype=np.int64)
    f3_nz_cnt = np.zeros(54, dtype=np.int64)
    age_lt1h_cnt = np.zeros(54, dtype=np.int64)
    age_lt24h_cnt = np.zeros(54, dtype=np.int64)
    age_gt30d_cnt = np.zeros(54, dtype=np.int64)

    age_bins = np.linspace(0.0, np.log1p(400 * 86400.0), 121)
    age_hist = np.zeros((54, 120), dtype=np.int64)
    feed_presence = np.zeros(54, dtype=np.int64)

    hist_cat_cnt = np.zeros(54, dtype=np.int64)
    hist_typ_cnt = np.zeros(11, dtype=np.int64)
    hist_src_cnt = np.zeros(31, dtype=np.int64)
    typ_src_cooc = np.zeros((11, 31), dtype=np.int64)
    cat_typ_cooc = np.zeros((54, 11), dtype=np.int64)
    cat_src_cooc = np.zeros((54, 31), dtype=np.int64)

    T_adj = np.zeros((54, 54), dtype=np.int64)

    F_typ_sameitem = np.zeros((11, 11), dtype=np.int64)

    sat_cands = np.zeros((54, 11), dtype=np.int64)
    sat_clicks = np.zeros((54, 11), dtype=np.int64)

    reclick_cands = np.zeros(11, dtype=np.int64)
    reclick_clicks = np.zeros(11, dtype=np.int64)

    cross_nohist_exp = np.zeros((54, 54), dtype=np.int64)
    cross_nohist_clk = np.zeros((54, 54), dtype=np.int64)

    cross_all_exp = np.zeros((54, 54), dtype=np.int64)
    cross_all_clk = np.zeros((54, 54), dtype=np.int64)

    log(f'Streaming across {len(train_shards)} train shards...')
    for s_idx, sh in enumerate(train_shards):
        st = load_split_store(sh, load_hist=True, load_hitem=True)
        c_cat = np.clip(st['c_cat'], 0, 53).astype(np.int64)
        c_tgt = (st['c_tgt'] > 0).astype(np.int64)
        c_f = st['c_f']
        c_off = st['f_c_off']
        h_off = st['f_h_off']
        n_f = len(c_off) - 1
        dom = st.get('f_dom', np.zeros(n_f, dtype=np.float32))
        M = np.diff(c_off)
        row_rand = np.repeat(dom > 0.5, M)

        cand_cnt += np.bincount(c_cat, minlength=54)
        click_cnt += np.bincount(c_cat, weights=c_tgt, minlength=54).astype(np.int64)
        if row_rand.any():
            rand_cand_cnt += np.bincount(c_cat[row_rand], minlength=54)
            rand_click_cnt += np.bincount(c_cat[row_rand], weights=c_tgt[row_rand], minlength=54).astype(np.int64)

        f1, f2, f3, f4, f5 = c_f[:, 0], c_f[:, 1], c_f[:, 2], c_f[:, 3], c_f[:, 4]
        f2_zero_cnt += np.bincount(c_cat, weights=(f2 == 0).astype(np.int64), minlength=54).astype(np.int64)
        f5_pos_cnt += np.bincount(c_cat, weights=(f5 > 0).astype(np.int64), minlength=54).astype(np.int64)
        f1_nz_cnt += np.bincount(c_cat, weights=(f1 != 0).astype(np.int64), minlength=54).astype(np.int64)
        f3_nz_cnt += np.bincount(c_cat, weights=(f3 != 0).astype(np.int64), minlength=54).astype(np.int64)

        age_s = apply_f4_to_age(f4, knot_dict)
        age_lt1h_cnt += np.bincount(c_cat, weights=(age_s < 3600.0).astype(np.int64), minlength=54).astype(np.int64)
        age_lt24h_cnt += np.bincount(c_cat, weights=(age_s < 86400.0).astype(np.int64), minlength=54).astype(np.int64)
        age_gt30d_cnt += np.bincount(c_cat, weights=(age_s > 30 * 86400.0).astype(np.int64), minlength=54).astype(
            np.int64
        )

        sub_c = c_cat[::4]
        sub_la = np.log1p(np.maximum(age_s[::4], 0.0))
        b_idx = np.clip(np.searchsorted(age_bins, sub_la) - 1, 0, 119)
        np.add.at(age_hist, (sub_c, b_idx), 1)

        h_cat = np.clip(st['h_cat'], 0, 53).astype(np.int64)
        h_typ = np.clip(st['h_typ'], 0, 10).astype(np.int64)
        h_src = np.clip(st['h_src'], 0, 30).astype(np.int64)
        h_item = np.asarray(st['h_item'])

        hist_cat_cnt += np.bincount(h_cat, minlength=54)
        hist_typ_cnt += np.bincount(h_typ, minlength=11)
        hist_src_cnt += np.bincount(h_src, minlength=31)
        typ_src_cooc += np.bincount(h_typ * 31 + h_src, minlength=11 * 31).reshape(11, 31)
        cat_typ_cooc += np.bincount(h_cat * 11 + h_typ, minlength=54 * 11).reshape(54, 11)
        cat_src_cooc += np.bincount(h_cat * 31 + h_src, minlength=54 * 31).reshape(54, 31)

        if len(h_cat) > 1:
            same_feed = np.ones(len(h_cat) - 1, dtype=bool)
            bnds = h_off[1:-1]
            valid_b = bnds[(bnds > 0) & (bnds < len(h_cat))]
            same_feed[valid_b - 1] = False

            c_prev = h_cat[1:][same_feed]
            c_next = h_cat[:-1][same_feed]
            T_adj += np.bincount(c_prev * 54 + c_next, minlength=54 * 54).reshape(54, 54)

            for d_lag in (1, 2, 3, 4):
                sf = np.ones(len(h_cat) - d_lag, dtype=bool)
                for off_b in range(1, d_lag + 1):
                    vb = bnds[(bnds >= off_b) & (bnds < len(h_cat))]
                    sf[vb - off_b] = False
                si_m = sf & (h_item[:-d_lag] > 0) & (h_item[:-d_lag] == h_item[d_lag:])
                if si_m.any():
                    t_old = h_typ[d_lag:][si_m]
                    t_new = h_typ[:-d_lag][si_m]
                    F_typ_sameitem += np.bincount(t_old * 11 + t_new, minlength=11 * 11).reshape(11, 11)

        step_f = max(1, n_f // 25_000)
        c_item = st['c_item']
        for fi in range(0, n_f, step_f):
            ca, cb = int(c_off[fi]), int(c_off[fi + 1])
            ha, hb = int(h_off[fi]), int(h_off[fi + 1])
            if cb <= ca:
                continue
            cc = c_cat[ca:cb]
            cy = c_tgt[ca:cb]
            f2_f = f2[ca:cb]
            pos_f2 = f2_f[f2_f > 0]
            if len(pos_f2) >= 3:
                qf2 = np.round(pos_f2 * 10000.0).astype(np.int64)
                uv, cnts = np.unique(qf2, return_counts=True)
                hm = np.round(f2_f * 10000.0).astype(np.int64) == uv[np.argmax(cnts)]
                if hm.any():
                    f2_home_cnt += np.bincount(cc[hm], minlength=54)

            u_cc = np.unique(cc)
            feed_presence[u_cc] += 1

            if hb > ha:
                hc = h_cat[ha:hb]
                ht = h_typ[ha:hb]
                hi = h_item[ha:hb]
                u_hc = np.unique(hc)
                u_hc = u_hc[u_hc > 0]

                u_cc_pos = u_cc[u_cc > 0]
                clk_cats = np.unique(cc[cy > 0])
                clk_cats = clk_cats[clk_cats > 0]
                if len(u_hc) > 0 and len(u_cc_pos) > 0:
                    cross_all_exp[np.ix_(u_hc, u_cc_pos)] += 1
                    if len(clk_cats) > 0:
                        cross_all_clk[np.ix_(u_hc, clk_cats)] += 1

                    nohist_cc = np.setdiff1d(u_cc_pos, u_hc, assume_unique=True)
                    if len(nohist_cc) > 0:
                        cross_nohist_exp[np.ix_(u_hc, nohist_cc)] += 1
                        nohist_clk = np.intersect1d(clk_cats, nohist_cc, assume_unique=True)
                        if len(nohist_clk) > 0:
                            cross_nohist_clk[np.ix_(u_hc, nohist_clk)] += 1

                ct_pairs = np.unique(hc * 11 + ht)
                for p in ct_pairs:
                    pc, pt = int(p // 11), int(p % 11)
                    if pc <= 0:
                        continue
                    m_c = cc == pc
                    if m_c.any():
                        sat_cands[pc, pt] += int(m_c.sum())
                        sat_clicks[pc, pt] += int(cy[m_c].sum())

                ci = c_item[ca:cb]
                valid_hi = hi > 0
                if valid_hi.any():
                    hi_v = hi[valid_hi]
                    ht_v = ht[valid_hi]

                    in_h = np.isin(ci, hi_v)
                    if in_h.any():
                        for idx_c in np.nonzero(in_h)[0]:
                            it_id = ci[idx_c]
                            typs_it = np.unique(ht_v[hi_v == it_id])
                            reclick_cands[typs_it] += 1
                            if cy[idx_c] > 0:
                                reclick_clicks[typs_it] += 1

        if (s_idx + 1) % 4 == 0:
            log(f'  Profiled {s_idx + 1}/{len(train_shards)} shards ({time.time() - t0:.1f}s)')

    avg_step = 3_151_208.0 / (16 * 25_000.0)
    f2_home_rate = np.minimum(1.0, (f2_home_cnt * avg_step) / np.maximum(cand_cnt, 1))

    age_q = np.zeros((54, 5), dtype=np.float64)
    centers = 0.5 * (age_bins[:-1] + age_bins[1:])
    for c in range(54):
        h = age_hist[c]
        if h.sum() > 0:
            cdf = np.cumsum(h) / h.sum()
            for j, q in enumerate([0.1, 0.25, 0.5, 0.75, 0.9]):
                idx_q = int(np.searchsorted(cdf, q))
                idx_q = min(idx_q, len(centers) - 1)
                age_q[c, j] = np.expm1(centers[idx_q]) / 3600.0

    cm = basis['cat_means'].astype(np.float64)
    gm = basis['global_mean'].astype(np.float64)
    cm_c = cm - gm[None, :]
    cm_cn = cm_c / np.maximum(np.linalg.norm(cm_c, axis=1, keepdims=True), 1e-9)
    Cos_cat = cm_cn @ cm_cn.T

    T_f = T_adj.astype(np.float64)
    T_off = T_f.copy()
    np.fill_diagonal(T_off, 0.0)
    T_off[0, :] = 0.0
    T_off[:, 0] = 0.0
    tot_off = max(T_off.sum(), 1.0)
    p_row = T_off.sum(axis=1) / tot_off
    p_col = T_off.sum(axis=0) / tot_off
    P_joint = T_off / tot_off
    denom = np.outer(p_row, p_col)
    T_pmi = np.where((P_joint > 0) & (denom > 0), np.log(np.maximum(P_joint, 1e-15) / np.maximum(denom, 1e-15)), -5.0)
    np.fill_diagonal(T_pmi, 0.0)

    base_nohist_clk = cross_nohist_clk.sum(axis=0) / np.maximum(cross_nohist_exp.sum(axis=0), 1.0)
    cond_nohist_clk = (cross_nohist_clk + 5.0 * base_nohist_clk[None, :]) / (cross_nohist_exp + 5.0)
    Click_nohist_loglift = np.log(np.maximum(cond_nohist_clk, 1e-8) / np.maximum(base_nohist_clk[None, :], 1e-8))
    np.fill_diagonal(Click_nohist_loglift, 0.0)

    sat_ctr = sat_clicks / np.maximum(sat_cands, 1.0)
    sat_logodds = np.log(np.maximum(sat_ctr, 1e-6) / np.maximum(sat_ctr[:, 1:2], 1e-6))

    np.savez_compressed(
        out_dir / 'taxonomy_empirical.npz',
        cand_cnt=cand_cnt,
        click_cnt=click_cnt,
        rand_cand_cnt=rand_cand_cnt,
        rand_click_cnt=rand_click_cnt,
        hist_cat_cnt=hist_cat_cnt,
        hist_typ_cnt=hist_typ_cnt,
        hist_src_cnt=hist_src_cnt,
        typ_src_cooc=typ_src_cooc,
        cat_typ_cooc=cat_typ_cooc,
        cat_src_cooc=cat_src_cooc,
        T_adj=T_adj,
        T_pmi=T_pmi.astype(np.float32),
        F_typ_sameitem=F_typ_sameitem,
        sat_cands=sat_cands,
        sat_clicks=sat_clicks,
        sat_logodds=sat_logodds.astype(np.float32),
        reclick_cands=reclick_cands,
        reclick_clicks=reclick_clicks,
        cross_nohist_exp=cross_nohist_exp,
        cross_nohist_clk=cross_nohist_clk,
        Click_nohist_loglift=Click_nohist_loglift.astype(np.float32),
        Cos_cat=Cos_cat.astype(np.float32),
        age_q_hours=age_q.astype(np.float32),
        f2_home_rate=f2_home_rate.astype(np.float32),
        f2_zero_rate=(f2_zero_cnt / np.maximum(cand_cnt, 1)).astype(np.float32),
        f5_pos_rate=(f5_pos_cnt / np.maximum(cand_cnt, 1)).astype(np.float32),
        age_lt1h_rate=(age_lt1h_cnt / np.maximum(cand_cnt, 1)).astype(np.float32),
        age_gt30d_rate=(age_gt30d_cnt / np.maximum(cand_cnt, 1)).astype(np.float32),
    )

    cat_profiles = {}
    tot_cand = max(int(cand_cnt[1:].sum()), 1)
    tot_hist = max(int(hist_cat_cnt[1:].sum()), 1)
    for c in range(1, 54):
        sc_cos = Cos_cat[c].copy()
        sc_cos[0] = -9.0
        sc_cos[c] = -9.0
        nb_cos = [(int(j), round(float(sc_cos[j]), 3)) for j in np.argsort(-sc_cos)[:5]]

        sc_pmi = np.where(T_off[c] >= 500, T_pmi[c], -9.0)
        sc_pmi[0] = -9.0
        sc_pmi[c] = -9.0
        nb_pmi = [(int(j), round(float(sc_pmi[j]), 2)) for j in np.argsort(-sc_pmi)[:5]]

        self_p = float(T_adj[c, c] / max(T_adj[c].sum(), 1))
        cat_profiles[str(c)] = {
            'cand_share_pct': round(100.0 * cand_cnt[c] / tot_cand, 3),
            'hist_share_pct': round(100.0 * hist_cat_cnt[c] / tot_hist, 3),
            'ctr_pct': round(100.0 * click_cnt[c] / max(cand_cnt[c], 1), 3),
            'rand_ctr_pct': round(100.0 * rand_click_cnt[c] / max(rand_cand_cnt[c], 1), 3),
            'med_age_h': round(float(age_q[c, 2]), 1),
            'p10_p90_age_h': [round(float(age_q[c, 0]), 1), round(float(age_q[c, 4]), 1)],
            'f2_home_rate': round(float(f2_home_rate[c]), 3),
            'f2_zero_rate': round(float(f2_zero_cnt[c] / max(cand_cnt[c], 1)), 3),
            'f5_pos_rate': round(float(f5_pos_cnt[c] / max(cand_cnt[c], 1)), 3),
            'self_trans_p': round(self_p, 3),
            'nb_emb_cos': nb_cos,
            'nb_trans_pmi': nb_pmi,
        }

    typ_profiles = {}
    tot_ht = max(int(hist_typ_cnt[1:].sum()), 1)
    for t in range(1, 11):
        prec = F_typ_sameitem[t, 1:].sum() - F_typ_sameitem[t, t]
        foll = F_typ_sameitem[1:, t].sum() - F_typ_sameitem[t, t]

        p_c_given_t = cat_typ_cooc[1:, t] / max(cat_typ_cooc[1:, t].sum(), 1)
        p_c = hist_cat_cnt[1:] / tot_hist
        lift_c = p_c_given_t / np.maximum(p_c, 1e-9)
        top_cats = [(int(j + 1), round(float(lift_c[j]), 2)) for j in np.argsort(-lift_c)[:5]]

        top_srcs = [
            (int(j), round(float(typ_src_cooc[t, j] / max(hist_typ_cnt[t], 1)), 3))
            for j in np.argsort(-typ_src_cooc[t])[:5]
            if typ_src_cooc[t, j] > 0
        ]
        typ_profiles[str(t)] = {
            'count': int(hist_typ_cnt[t]),
            'share_pct': round(100.0 * hist_typ_cnt[t] / tot_ht, 3),
            'reclick_rate_pct': round(100.0 * reclick_clicks[t] / max(reclick_cands[t], 1), 3),
            'reclick_cands': int(reclick_cands[t]),
            'funnel_prec_frac': round(float(prec / max(prec + foll, 1)), 3),
            'top_followed_by': [
                (int(j), int(F_typ_sameitem[t, j]))
                for j in np.argsort(-F_typ_sameitem[t])[:4]
                if j != t and F_typ_sameitem[t, j] > 0
            ],
            'top_preceded_by': [
                (int(j), int(F_typ_sameitem[j, t]))
                for j in np.argsort(-F_typ_sameitem[:, t])[:4]
                if j != t and F_typ_sameitem[j, t] > 0
            ],
            'top_cat_lifts': top_cats,
            'top_sources': top_srcs,
        }

    src_profiles = {}
    tot_hs = max(int(hist_src_cnt[1:].sum()), 1)
    for s in range(1, 31):
        if hist_src_cnt[s] == 0:
            continue
        top_typs = [
            (int(j), round(float(typ_src_cooc[j, s] / max(hist_src_cnt[s], 1)), 3))
            for j in np.argsort(-typ_src_cooc[:, s])[:4]
            if typ_src_cooc[j, s] > 0
        ]
        src_profiles[str(s)] = {
            'count': int(hist_src_cnt[s]),
            'share_pct': round(100.0 * hist_src_cnt[s] / tot_hs, 3),
            'top_types': top_typs,
        }

    report = {
        'elapsed_sec': round(time.time() - t0, 1),
        'total_train_cands': int(cand_cnt.sum()),
        'total_train_hists': int(hist_cat_cnt.sum()),
        'categories': cat_profiles,
        'event_types': typ_profiles,
        'event_sources': src_profiles,
    }
    (out_dir / 'empirical_profiles.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    log(f'Module 2 empirical profiling complete in {report["elapsed_sec"]}s!')
    return report


if __name__ == '__main__':
    profile_all_train()
