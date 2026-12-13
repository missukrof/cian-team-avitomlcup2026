from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, verify_submission_frame, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import (
    R6,
    STORE,
    SUB_DIR,
    ResidualGateNet,
    _load_split,
    _make_segments,
    _top1_flip,
)
from recipes_0400.v3_0410.build_final7_record import _build_X_v7, _load_split_v7
from recipes_0400.v3_0410.forensic_041_deep_audit import _reproduce_real_final6


def _moscow_days(ts: np.ndarray) -> np.ndarray:
    return (ts.astype(np.int64) + 3 * 3600) // 86400


def _audit_paired(
    cand: dict[str, np.ndarray],
    base: dict[str, np.ndarray],
    va_code: np.ndarray,
    va_tgt: np.ndarray,
    va_sc: np.ndarray,
    va_uid: np.ndarray,
    va_fid: np.ndarray,
    va_ts: np.ndarray,
    va_M: np.ndarray,
    va_seg_f: np.ndarray,
    va_coff: np.ndarray,
) -> dict:
    uid_k = np.where(va_uid == 0, -va_fid.astype(np.int64) - 1, va_uid.astype(np.int64))
    halves = []
    for mult in (2654435761, 2246822519, 3266489917):
        h = (np.abs(uid_k * np.int64(mult)) % 2) == 0
        halves.append(h & va_sc)
        halves.append((~h) & va_sc)

    msk_day = _moscow_days(va_ts)
    uniq_days = sorted(np.unique(msk_day[va_sc]).tolist())
    seg_names = ['short<=40', 'mid_40..120', 'long>120', 'anon_or_H0']

    out = {'regimes': {}}
    nd_cache = {}
    for r in ('fresh', 'pub_k4', 'priv_k7', 'x2off_k7'):
        n_c = ndcg_pessimistic_per_feed(va_code, va_tgt, cand[r])
        n_b = ndcg_pessimistic_per_feed(va_code, va_tgt, base[r])
        d = n_c - n_b
        nd_cache[r] = (n_c, n_b, d)
        ds = d[va_sc]
        mean_d = float(ds.mean())
        se = float(ds.std(ddof=1) / np.sqrt(len(ds)))
        t_stat = mean_d / se if se > 0 else 0.0
        h_deltas = [float(d[hm].mean()) for hm in halves]
        day_deltas = {f'msk_d{i}': round(float(d[va_sc & (msk_day == dv)].mean()), 6) for i, dv in enumerate(uniq_days)}
        day_counts = {f'msk_d{i}': int((va_sc & (msk_day == dv)).sum()) for i, dv in enumerate(uniq_days)}
        segs = {seg_names[s]: round(float(d[va_sc & (va_seg_f == s)].mean()), 6) for s in range(4)}
        long60 = float(d[va_sc & (va_M > 60)].mean())
        flip = float(_top1_flip(base[r], cand[r], va_sc, va_coff))
        out['regimes'][r] = {
            'base': round(float(n_b[va_sc].mean()), 6),
            'cand': round(float(n_c[va_sc].mean()), 6),
            'delta': round(mean_d, 6),
            'se': round(se, 6),
            't_stat': round(t_stat, 2),
            'halves_won': int(sum(x > 0 for x in h_deltas)),
            'min_half_delta': round(float(min(h_deltas)), 6),
            'msk_days_won': int(sum(v > 0 for v in day_deltas.values())),
            'msk_days_total': len(uniq_days),
            'msk_day_deltas': day_deltas,
            'msk_day_counts': day_counts,
            'top1_flip_rate': round(flip, 4),
            'long_M_gt_60': round(long60, 6),
            'segs': segs,
        }
    out['min_hw_3reg'] = min(out['regimes'][r]['halves_won'] for r in ('pub_k4', 'priv_k7', 'x2off_k7'))
    out['min_hw_all4'] = min(out['regimes'][r]['halves_won'] for r in ('fresh', 'pub_k4', 'priv_k7', 'x2off_k7'))
    out['J_delta'] = round(
        0.25 * out['regimes']['pub_k4']['delta']
        + 0.45 * out['regimes']['priv_k7']['delta']
        + 0.30 * out['regimes']['x2off_k7']['delta'],
        6,
    )
    return out, nd_cache


def _portfolio_sim(
    nd_p1: np.ndarray, nd_p2: np.ndarray, mask: np.ndarray, n_feeds: int, n_boot: int = 2000, seed: int = 42
) -> dict:
    """Bootstrap E[max(P1, P2)] on a test split of size n_feeds (e.g., 19,966 Private feeds)."""
    rng = np.random.default_rng(seed)
    a = nd_p1[mask]
    b = nd_p2[mask]
    m = len(a)

    mu1, mu2 = float(a.mean()), float(b.mean())
    d = b - a
    mud = float(d.mean())
    sdd = float(d.std(ddof=1))
    se_n = sdd / np.sqrt(n_feeds)

    draws = rng.normal(mud, se_n, size=n_boot)
    opt_val = float(np.maximum(0.0, draws).mean())
    win_prob_p2 = float((draws > 0).mean())
    return {
        'n_feeds': n_feeds,
        'p1_mean': round(mu1, 6),
        'p2_mean': round(mu2, 6),
        'p2_minus_p1': round(mud, 6),
        'se_at_N': round(se_n, 6),
        'E_max_minus_p1': round(opt_val, 6),
        'E_max_minus_best_single': round(opt_val - max(0.0, mud), 6),
        'prob_p2_beats_p1': round(win_prob_p2, 4),
    }


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}

    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_tgt = c['item'], c['tgt'].astype(np.float64)
    va_M = np.diff(va_coff).astype(np.int64)
    va_H = np.diff(va_hoff).astype(np.int64)
    va_code = np.repeat(np.arange(len(va_fid), dtype=np.int64), va_M)
    va_M_row = np.repeat(va_M, va_M)
    va_H_row = np.repeat(va_H, va_M)
    va_u0_row = np.repeat((va_uid == 0).astype(np.float32), va_M)
    va_seg_f = _make_segments(va_M, va_H, va_uid)
    va_seg_row = np.repeat(va_seg_f, va_M)
    va_sc = scored_feed_mask(va_fid, va_uid, va_ts)
    va_key = pl.DataFrame({'feed_id': np.repeat(va_fid, va_M), 'item_id': va_item}).with_row_index('_r')

    print('[1/4] Loading val splits (4 regimes)...', flush=True)
    V = {r: _load_split_v7(va_key, va_code, va_M_row, va_seg_row, suf) for r, suf in reg_map.items()}
    bases = {r: V[r]['final4'] for r in reg_map}
    bases_z = {r: zfeed(va_code, bases[r]) for r in reg_map}
    non_cold_va = (va_seg_row != 3).astype(np.float64)

    real_f6 = _reproduce_real_final6(
        V,
        va_fid,
        va_uid,
        va_ts,
        va_coff,
        va_M,
        va_H,
        va_code,
        va_M_row,
        va_H_row,
        va_u0_row,
        va_seg_f,
        va_seg_row,
        va_tgt,
    )
    print(
        f'  REAL final6 priv_k7={ndcg_pessimistic_per_feed(va_code, va_tgt, real_f6["priv_k7"])[va_sc].mean():.6f} '
        f'x2off_k7={ndcg_pessimistic_per_feed(va_code, va_tgt, real_f6["x2off_k7"])[va_sc].mean():.6f}',
        flush=True,
    )

    u_hash = (np.abs(va_uid.astype(np.int64)) * np.int64(2654435761) + va_fid.astype(np.int64) * (va_uid == 0)) % 5
    has_clk = np.add.reduceat((va_tgt > 0.5).astype(np.int32), va_coff[:-1]) > 0
    seg_t = torch.from_numpy(va_seg_f.astype(np.int64))
    nf = len(va_fid)
    K_PAD = 64
    SEEDS5 = (82, 182, 282, 382, 482)
    TRAIN_REGS = ('pub_k4', 'priv_k7', 'x2off_k7')

    def fit_oof_5seed(add_gbdt: bool, wd: float, use_seg: bool):
        X_val, feat_names = {}, []
        for r in reg_map:
            X_val[r], feat_names = _build_X_v7(
                V[r],
                va_code,
                va_M_row,
                va_H_row,
                va_u0_row,
                add_xdec83=True,
                add_gbdt=add_gbdt,
                add_hawkes=False,
                include_e5_ns=True,
            )
        d_in = len(feat_names)
        packs = []
        for reg in TRAIN_REGS:
            bz, X = bases_z[reg], X_val[reg]
            Xp = np.zeros((nf, K_PAD, d_in), dtype=np.float32)
            bp = np.full((nf, K_PAD), -1e4, dtype=np.float32)
            yp = np.zeros((nf, K_PAD), dtype=np.float32)
            mp = np.zeros((nf, K_PAD), dtype=np.float32)
            for i in range(nf):
                a, b = int(va_coff[i]), int(va_coff[i + 1])
                idx = np.arange(a, b) if (b - a) <= K_PAD else (a + np.argpartition(bz[a:b], -K_PAD)[-K_PAD:])
                L = len(idx)
                Xp[i, :L], bp[i, :L], yp[i, :L], mp[i, :L] = (
                    X[idx],
                    bz[idx],
                    (va_tgt[idx] > 0.5).astype(np.float32),
                    1.0,
                )
            packs.append((torch.from_numpy(Xp), torch.from_numpy(bp), torch.from_numpy(yp), torch.from_numpy(mp)))

        oof_delta = {r: np.zeros(len(va_code), dtype=np.float64) for r in reg_map}
        models = []
        for fk in range(5):
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk & (va_seg_f != 3))
            va_mask_r = (u_hash == fk)[va_code]
            sr = torch.from_numpy(va_seg_row[va_mask_r].astype(np.int64))
            for sd in SEEDS5:
                torch.manual_seed(sd + fk)
                model = ResidualGateNet(d_in, use_seg=use_seg)
                opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
                for ep in range(25):
                    perm = np.random.default_rng(sd + fk * 100 + ep).permutation(tr_idx)
                    for bi in range(0, len(perm), 256):
                        fi = perm[bi : bi + 256]
                        loss_tot = 0.0
                        for Xp, bp, yp, mp in packs:
                            xb, bb, yb, mb = Xp[fi], bp[fi], yp[fi], mp[fi]
                            sb = seg_t[fi].unsqueeze(1).expand(-1, K_PAD)
                            scores = model(xb.reshape(-1, d_in), bb.reshape(-1), sb.reshape(-1)).reshape(len(fi), K_PAD)
                            sm = scores.masked_fill(mb < 0.5, -1e9)
                            logp = F.log_softmax(sm, dim=-1)
                            ys = yb.sum(dim=-1, keepdim=True).clamp(min=1.0)
                            valid = (yb.sum(dim=-1) > 0).float()
                            loss_tot = loss_tot + (-(yb / ys * logp).sum(dim=-1) * valid).sum() / valid.sum().clamp(
                                min=1.0
                            )
                        opt.zero_grad()
                        loss_tot.backward()
                        opt.step()
                model.eval()
                models.append(model)
                with torch.no_grad():
                    for r in reg_map:
                        xr = torch.from_numpy(X_val[r][va_mask_r])
                        oof_delta[r][va_mask_r] += model.delta(xr, sr).numpy().astype(np.float64) / float(len(SEEDS5))
        return oof_delta, models, feat_names

    print('\n[2/4] Training 4 clean 5-seed x2off-aware models...', flush=True)
    specs = [
        ('M1_lin_gbdt_wd1.2', True, 1.2, False),
        ('M2_lin_gbdt_wd1.0', True, 1.0, False),
        ('M3_lin_nogbdt_wd1.0', False, 1.0, False),
        ('M4_seg_gbdt_wd1.0', True, 1.0, True),
    ]
    trained = {}
    for name, ag, wd, use_seg in specs:
        ts1 = time.time()
        oof_d, models, fnames = fit_oof_5seed(ag, wd, use_seg)
        trained[name] = (oof_d, models, fnames, ag, wd, use_seg)
        print(f'  trained {name} in {time.time() - ts1:.1f}s', flush=True)

    real_f7 = {r: bases_z[r] + 0.50 * non_cold_va * trained['M1_lin_gbdt_wd1.2'][0][r] for r in reg_map}
    print(
        f'  REAL final7 ref: fresh={ndcg_pessimistic_per_feed(va_code, va_tgt, real_f7["fresh"])[va_sc].mean():.6f} '
        f'k4={ndcg_pessimistic_per_feed(va_code, va_tgt, real_f7["pub_k4"])[va_sc].mean():.6f} '
        f'k7={ndcg_pessimistic_per_feed(va_code, va_tgt, real_f7["priv_k7"])[va_sc].mean():.6f} '
        f'x2off={ndcg_pessimistic_per_feed(va_code, va_tgt, real_f7["x2off_k7"])[va_sc].mean():.6f}',
        flush=True,
    )

    cand_pool = {}
    for name, (oof_d, _, _, _, _, _) in trained.items():
        for g in (0.38, 0.44, 0.50):
            cand_pool[f'{name}_g{g:.2f}'] = {r: bases_z[r] + g * non_cold_va * oof_d[r] for r in reg_map}
    for g in (0.38, 0.44):
        cand_pool[f'BAG_M2lin_M4seg_g{g:.2f}'] = {
            r: bases_z[r]
            + g * non_cold_va * (0.5 * trained['M2_lin_gbdt_wd1.0'][0][r] + 0.5 * trained['M4_seg_gbdt_wd1.0'][0][r])
            for r in reg_map
        }

    print('\n[3/4] Comprehensive 4-regime audit (vs REAL final6 AND vs REAL final7)...', flush=True)
    results = {}
    best_name, best_key = None, None
    for cname, cdict in cand_pool.items():
        a_f6, nd_f6 = _audit_paired(
            cdict, real_f6, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_M, va_seg_f, va_coff
        )
        a_f7, _ = _audit_paired(cdict, real_f7, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_M, va_seg_f, va_coff)

        port_priv = _portfolio_sim(nd_f6['priv_k7'][1], nd_f6['priv_k7'][0], va_sc, 19966)
        port_x2 = _portfolio_sim(nd_f6['x2off_k7'][1], nd_f6['x2off_k7'][0], va_sc, 19966)
        port_pub = _portfolio_sim(nd_f6['pub_k4'][1], nd_f6['pub_k4'][0], va_sc, 8521)
        results[cname] = {
            'vs_final6': a_f6,
            'vs_final7': a_f7,
            'portfolio_priv_k7': port_priv,
            'portfolio_x2off_k7': port_x2,
            'portfolio_pub_k4': port_pub,
        }
        r6, r7 = a_f6['regimes'], a_f7['regimes']
        print(
            f'  {cname:26s} | vs_f6: k4={r6["pub_k4"]["delta"]:+.6f}({r6["pub_k4"]["halves_won"]}/6) '
            f'k7={r6["priv_k7"]["delta"]:+.6f}({r6["priv_k7"]["halves_won"]}/6) '
            f'x2={r6["x2off_k7"]["delta"]:+.6f}({r6["x2off_k7"]["halves_won"]}/6) flip={r6["priv_k7"]["top1_flip_rate"]:.3f} '
            f'| vs_f7: J={a_f7["J_delta"]:+.6f}(k4={r7["pub_k4"]["delta"]:+.6f},k7={r7["priv_k7"]["delta"]:+.6f},x2={r7["x2off_k7"]["delta"]:+.6f},hw3={a_f7["min_hw_3reg"]}/6) '
            f'| Emax_x2={port_x2["E_max_minus_p1"]:+.6f}',
            flush=True,
        )

        if cname != 'M1_lin_gbdt_wd1.2_g0.50':
            flip_ok = r6['priv_k7']['top1_flip_rate'] >= 0.05
            key = (
                flip_ok,
                a_f7['min_hw_3reg'] >= 5,
                a_f6['min_hw_3reg'] >= 5,
                0.5 * port_priv['E_max_minus_p1'] + 0.5 * port_x2['E_max_minus_p1'],
            )
            if best_key is None or key > best_key:
                best_key, best_name = key, cname

    print(f'\n[BEST CLEAN CANDIDATE]: {best_name}', flush=True)
    b_res = results[best_name]
    f7_res = results['M1_lin_gbdt_wd1.2_g0.50']
    print('  Best clean vs final6:', json.dumps(b_res['vs_final6']['regimes'], indent=2), flush=True)
    print('  Best clean vs final7:', json.dumps(b_res['vs_final7']['regimes'], indent=2), flush=True)
    print('  Portfolio Priv_k7 (final6 + best_clean):', b_res['portfolio_priv_k7'], flush=True)
    print('  Portfolio Priv_k7 (final6 + final7):    ', f7_res['portfolio_priv_k7'], flush=True)
    print('  Portfolio x2off_k7 (final6 + best_clean):', b_res['portfolio_x2off_k7'], flush=True)
    print('  Portfolio x2off_k7 (final6 + final7):    ', f7_res['portfolio_x2off_k7'], flush=True)

    r7 = b_res['vs_final7']['regimes']
    strict_pass = (
        all(r7[r]['delta'] > 0 and r7[r]['halves_won'] >= 5 for r in ('pub_k4', 'priv_k7', 'x2off_k7'))
        and max(r7[r]['t_stat'] for r in ('pub_k4', 'priv_k7', 'x2off_k7')) >= 1.5
    )
    print(f'\n[STRICT GATE vs final7]: PASS={strict_pass}', flush=True)

    print('\n[4/4] Exporting best clean candidate on test + applying bit-exact anonlink...', flush=True)
    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_ts, te_coff, te_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_item = c['item']
    te_M = np.diff(te_coff).astype(np.int64)
    te_H = np.diff(te_hoff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_M_row = np.repeat(te_M, te_M)
    te_H_row = np.repeat(te_H, te_M)
    te_u0_row = np.repeat((te_uid == 0).astype(np.float32), te_M)
    te_seg_f = _make_segments(te_M, te_H, te_uid)
    te_seg_row = np.repeat(te_seg_f, te_M)
    te_key = pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_item}).with_row_index('_r')
    td = _load_split_v7(te_key, te_code, te_M_row, te_seg_row, 'test')
    bz_te = zfeed(te_code, td['final4'])
    seg_te_t = torch.from_numpy(te_seg_row.astype(np.int64))
    non_cold_te = (te_seg_row != 3).astype(np.float64)

    def predict_test(mname: str):
        _, models, _, ag, _, _ = trained[mname]
        X_te, _ = _build_X_v7(
            td,
            te_code,
            te_M_row,
            te_H_row,
            te_u0_row,
            add_xdec83=True,
            add_gbdt=ag,
            add_hawkes=False,
            include_e5_ns=True,
        )
        xr_te = torch.from_numpy(X_te)
        with torch.no_grad():
            return np.mean([m.delta(xr_te, seg_te_t).numpy().astype(np.float64) for m in models], axis=0)

    gamma_best = float(best_name.split('_g')[-1])
    if best_name.startswith('BAG_M2lin_M4seg'):
        delta_te = 0.5 * predict_test('M2_lin_gbdt_wd1.0') + 0.5 * predict_test('M4_seg_gbdt_wd1.0')
    else:
        mkey = best_name.rsplit('_g', 1)[0]
        delta_te = predict_test(mkey)
    raw_te = bz_te + gamma_best * non_cold_te * delta_te

    am = np.load(ROOT / 'analysis/audit_dec6/test_anonlink_mask.npz')
    up_m, dn_m = am['up'], am['down']
    s = raw_te.astype(np.float64).copy()
    nf_te = len(te_fid)
    mx = np.full(nf_te, -np.inf)
    np.maximum.at(mx, te_code, s)
    mn = np.full(nf_te, np.inf)
    np.minimum.at(mn, te_code, s)
    span = mx - mn + 1.0
    s[up_m] = s[up_m] + span[te_code[up_m]] + 1.0
    s[dn_m] = s[dn_m] - span[te_code[dn_m]] - 1.0
    o = np.lexsort((s, te_code))
    rk = np.empty(len(s), dtype=np.float64)
    rk[o] = np.arange(len(s)) - np.repeat(te_coff[:-1], te_M)
    anon_te = (rk / 4096.0).astype(np.float32)

    f6a = (
        te_key.join(
            pl.read_parquet(ROOT / 'submissions/final6_anonlink.parquet').with_columns(
                pl.col('feed_id').cast(te_key.schema['feed_id']), pl.col('item_id').cast(te_key.schema['item_id'])
            ),
            on=['feed_id', 'item_id'],
            how='left',
        )
        .sort('_r')['score']
        .to_numpy()
    )
    f7a = (
        te_key.join(
            pl.read_parquet(ROOT / 'submissions/final7_anonlink.parquet').with_columns(
                pl.col('feed_id').cast(te_key.schema['feed_id']), pl.col('item_id').cast(te_key.schema['item_id'])
            ),
            on=['feed_id', 'item_id'],
            how='left',
        )
        .sort('_r')['score']
        .to_numpy()
    )
    te_flip_f6 = float(_top1_flip(f6a, anon_te, np.ones(nf_te, bool), te_coff))
    te_flip_f7 = float(_top1_flip(f7a, anon_te, np.ones(nf_te, bool), te_coff))
    te_flip_cold = float(_top1_flip(f6a, anon_te, te_seg_f == 3, te_coff))
    print(
        f'  [TEST] flip_vs_f6a={te_flip_f6:.4f}, flip_vs_f7a={te_flip_f7:.4f}, flip_cold_vs_f6a={te_flip_cold:.4f}',
        flush=True,
    )

    tmpl = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    out_frame = te_key.drop('_r').with_columns(pl.Series('score', anon_te))
    sub = (
        tmpl.with_row_index('_i')
        .join(
            out_frame.with_columns(
                pl.col('feed_id').cast(tmpl['feed_id'].dtype), pl.col('item_id').cast(tmpl['item_id'].dtype)
            ),
            on=['feed_id', 'item_id'],
            how='left',
            validate='1:1',
        )
        .sort('_i')
        .drop('_i')
    )
    out_path = ROOT / 'submissions/final67_clean_x2off_anonlink.parquet'
    sub.write_parquet(out_path)
    ver = verify_submission_frame(pl.read_parquet(out_path), tmpl)
    print(f'  [SAVED] {out_path} | verify={ver}', flush=True)

    audit = {
        'best_clean_name': best_name,
        'strict_gate_vs_final7_pass': strict_pass,
        'test_flip_vs_final6_anonlink': round(te_flip_f6, 4),
        'test_flip_vs_final7_anonlink': round(te_flip_f7, 4),
        'test_flip_cold_vs_final6_anonlink': round(te_flip_cold, 4),
        'verify_submission_frame': ver,
        'final7_ref': f7_res,
        'best_clean': b_res,
        'all_candidates': results,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    audit_path = ROOT / 'analysis/audit_dec6/final67_clean_x2off_audit.json'
    audit_path.write_text(json.dumps(audit, indent=2))
    print(f'[DONE] Saved audit to {audit_path} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
