from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(os.environ.get('WORK_ROOT', '.'))
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, verify_submission_frame, zfeed
from recipes_0400.r6_ensemble_submit.judge_0400 import make_six_user_halves

R6 = ROOT / 'r6_prelim_work'
STORE = R6 / 'store'
SUB_DIR = R6 / 'submissions'


def _load_col(path: Path, key_df: pl.DataFrame, col: str = 'score') -> np.ndarray:
    d = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('item_id').cast(pl.Int64),
        pl.col(col).cast(pl.Float64).alias('s'),
    )
    j = key_df.join(d, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['s'].null_count() == 0, f'Nulls in {path} col={col}'
    return j['s'].to_numpy()


def _make_segments(M: np.ndarray, H: np.ndarray, uid: np.ndarray) -> np.ndarray:
    seg = np.zeros(len(M), dtype=np.int32)
    seg[(M > 40) & (M <= 120)] = 1
    seg[M > 120] = 2
    seg[(uid == 0) | (H == 0)] = 3
    return seg


def _softmax_prob_by_feed(code: np.ndarray, s: np.ndarray, tau: float = 0.5) -> np.ndarray:
    nf = int(code.max()) + 1
    x = s / max(tau, 1e-4)
    mx = np.full(nf, -1e9, dtype=np.float64)
    np.maximum.at(mx, code, x)
    ex = np.exp(np.clip(x - mx[code], -30.0, 0.0))
    denom = np.bincount(code, weights=ex, minlength=nf)
    return ex / np.maximum(denom[code], 1e-12)


def _load_split(
    key_df: pl.DataFrame, code: np.ndarray, M_row: np.ndarray, seg_row: np.ndarray, suf: str, has_jv2_s83: bool
) -> dict[str, np.ndarray]:
    alt_suf = 'val_k7' if suf == 'val_k7_x2off' else suf
    b96p = ROOT / f'interface/b96parts/b96parts_{alt_suf}.parquet'
    out: dict[str, np.ndarray] = {}
    for c in ('zform', 'zm5', 'zm6', 'fm', 'mean', 's'):
        out[f'b96_{c}'] = _load_col(b96p, key_df, c)

    out['b96'] = zfeed(code, out['b96_s'])
    out['f5t2'] = _load_col(ROOT / f'deliveries/f5t2/f5t2_{alt_suf}.parquet', key_df)
    out['e10j'] = zfeed(code, _load_col(R6 / f'alt10_parts/e10j80_{alt_suf}.parquet', key_df))
    out['e11j'] = zfeed(code, _load_col(R6 / f'alt10_parts/e11j82_{alt_suf}.parquet', key_df))
    out['ln_all6'] = zfeed(code, _load_col(ROOT / f'deliveries/ln_all6/ln_all6_{alt_suf}.parquet', key_df))
    out['ln_ft2'] = zfeed(code, _load_col(ROOT / f'deliveries/ln_ft2/ln_ft2_{alt_suf}.parquet', key_df))
    out['ln_s1ft'] = zfeed(code, _load_col(ROOT / f'deliveries/ln_s1ft/ln_s1ft_{alt_suf}.parquet', key_df))
    out['ln_t123s1'] = zfeed(code, _load_col(ROOT / f'deliveries/ln_t123s1/ln_t123s1_{alt_suf}.parquet', key_df))
    out['e5_ns_T1'] = zfeed(code, _load_col(ROOT / f'e8ns/results/e5_ns_T1_{alt_suf}.parquet', key_df))
    out['skipmem'] = _load_col(ROOT / f'deliveries/skipmem/skipmem_{alt_suf}.parquet', key_df)

    run_names = [
        'r1_joint_s82',
        'r1_xdec_s82',
        'r2_cf_full_s82',
        'r2_cf_primary_s91',
        'r3_debiased_s82',
        'joint_v2_s82',
        'xdec_v2_s82',
        'hstu_rf_s82',
        'hstu_rf_s83',
    ]
    if has_jv2_s83:
        run_names.append('joint_v2_s83')

    for name in run_names:
        p = R6 / f'run_{name}/out/{name}_{suf}.parquet'
        if not p.exists() and suf == 'val_k7_x2off':
            p = R6 / f'run_{name}/out/{name}_val_k7.parquet'
        out[name] = zfeed(code, _load_col(p, key_df))

    out['alt10'] = (
        out['b96']
        + 0.3 * np.maximum(out['f5t2'], 0.0)
        + 0.05 * out['e10j']
        + 0.2 * (M_row > 120).astype(np.float64) * out['e11j']
    )
    w_lut = np.array([0.0, 0.12, 0.06, 0.22], dtype=np.float64)
    out['final4'] = out['alt10'] + w_lut[seg_row] * out['r1_joint_s82']
    return out


def _top1_flip_rate(code: np.ndarray, a: np.ndarray, b: np.ndarray, va_sc: np.ndarray, coff: np.ndarray) -> float:
    flips = 0
    tot = 0
    for i in np.flatnonzero(va_sc):
        lo, hi = int(coff[i]), int(coff[i + 1])
        if np.argmax(a[lo:hi]) != np.argmax(b[lo:hi]):
            flips += 1
        tot += 1
    return flips / max(tot, 1)


def _audit_6halves(
    name: str,
    cands: dict[str, np.ndarray],
    bases: dict[str, np.ndarray],
    va_code: np.ndarray,
    va_tgt: np.ndarray,
    va_sc: np.ndarray,
    va_uid: np.ndarray,
    va_fid: np.ndarray,
    va_ts: np.ndarray,
    va_seg_f: np.ndarray,
    va_coff: np.ndarray,
) -> dict:

    raw_halves = make_six_user_halves(va_uid, va_fid)
    six_halves = []
    for hm in raw_halves:
        six_halves.append(hm & va_sc)
        six_halves.append((~hm) & va_sc)

    days = (va_ts // 86400).astype(np.int64)
    udays = np.sort(np.unique(days[va_sc]))
    day_bins = np.array_split(udays, 3)

    rep = {'name': name, 'regimes': {}, 'pass_strict': True, 'min_hw': 6, 'min_dw': 3}
    for rname in ('fresh', 'pub_k4', 'priv_k7', 'x2off_k7'):
        sb = ndcg_pessimistic_per_feed(va_code, va_tgt, bases[rname])
        sc = ndcg_pessimistic_per_feed(va_code, va_tgt, cands[rname])
        diff = sc[va_sc] - sb[va_sc]
        delta = float(diff.mean())
        se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
        hw = sum(1 for hm in six_halves if float((sc[hm] - sb[hm]).mean()) > 0)
        min_hd = min(float((sc[hm] - sb[hm]).mean()) for hm in six_halves)
        dw = sum(
            1 for db in day_bins if float((sc[va_sc & np.isin(days, db)] - sb[va_sc & np.isin(days, db)]).mean()) > 0
        )
        day_deltas = {
            f'd{di}': round(float((sc[va_sc & np.isin(days, db)] - sb[va_sc & np.isin(days, db)]).mean()), 6)
            for di, db in enumerate(day_bins)
        }
        segs = {}
        for si, sn in enumerate(('short<=40', 'mid_40..120', 'long>120', 'anon_or_H0')):
            sm = va_sc & (va_seg_f == si)
            segs[sn] = round(float((sc[sm] - sb[sm]).mean()), 6) if sm.any() else 0.0
        flip = _top1_flip_rate(va_code, bases[rname], cands[rname], va_sc, va_coff)
        rep['regimes'][rname] = {
            'base': round(float(sb[va_sc].mean()), 6),
            'cand': round(float(sc[va_sc].mean()), 6),
            'delta': round(delta, 6),
            'se': round(se, 6),
            't_stat': round(delta / max(se, 1e-12), 2),
            'halves_won': hw,
            'min_half_delta': round(min_hd, 6),
            'days_won': dw,
            'day_deltas': day_deltas,
            'top1_flip_rate': round(flip, 4),
            'segs': segs,
        }
        if delta <= 0 or hw < 6 or dw < 3:
            rep['pass_strict'] = False
        rep['min_hw'] = min(rep['min_hw'], hw)
        rep['min_dw'] = min(rep['min_dw'], dw)
    rep['J_delta'] = round(
        0.25 * rep['regimes']['pub_k4']['delta']
        + 0.55 * rep['regimes']['priv_k7']['delta']
        + 0.20 * rep['regimes']['x2off_k7']['delta'],
        6,
    )
    return rep


def _build_features(
    d: dict[str, np.ndarray],
    code: np.ndarray,
    M_row: np.ndarray,
    H_row: np.ndarray,
    u0_row: np.ndarray,
    cand_f: np.ndarray,
    has_jv2_s83: bool,
    include_e5_ns: bool = True,
    include_probs: bool = True,
) -> tuple[np.ndarray, list[str]]:
    names: list[str] = []
    cols: list[np.ndarray] = []

    def add(nm: str, arr: np.ndarray):
        names.append(nm)
        cols.append(arr)

    add('b96_zform', zfeed(code, d['b96_zform']))
    add('b96_zm5', zfeed(code, d['b96_zm5']))
    add('b96_zm6', zfeed(code, d['b96_zm6']))
    add('b96_fm_clip', np.clip(d['b96_fm'], -5.0, 5.0))
    add('f5t2_pos', np.clip(np.maximum(d['f5t2'], 0.0), 0.0, 5.0))
    add('f5t2_neg', np.clip(np.minimum(d['f5t2'], 0.0), -5.0, 0.0))
    add('e10j', d['e10j'])
    add('e11j', d['e11j'])
    add('skipmem', d['skipmem'])

    add('ln_all6', d['ln_all6'])
    add('ln_ft2', d['ln_ft2'])
    add('ln_s1ft', d['ln_s1ft'])
    if include_e5_ns:
        add('e5_ns_T1', d['e5_ns_T1'])
    add('r1_joint_s82', d['r1_joint_s82'])
    add('joint_v2_s82', d['joint_v2_s82'])
    if has_jv2_s83:
        add('joint_v2_s83', d['joint_v2_s83'])
    add('r1_xdec_s82', d['r1_xdec_s82'])
    add('r3_debiased_s82', d['r3_debiased_s82'])
    add('xdec_v2_s82', d['xdec_v2_s82'])
    add('hstu_rf_s82', d['hstu_rf_s82'])
    add('hstu_rf_s83', d['hstu_rf_s83'])
    add('r2_cf_full_s82', d['r2_cf_full_s82'])

    zf4 = zfeed(code, d['final4'])
    add('z_final4', zf4)

    v_list = [
        d['joint_v2_s82'],
        d['ln_all6'],
        d['xdec_v2_s82'],
        d['r1_joint_s82'],
        0.5 * (d['hstu_rf_s82'] + d['hstu_rf_s83']),
    ]
    if has_jv2_s83:
        v_list.append(d['joint_v2_s83'])
    if include_e5_ns:
        v_list.append(d['e5_ns_T1'])
    V = np.column_stack(v_list)
    add('v_mean_minus_f4', V.mean(axis=1) - zf4)
    add('v_std', V.std(axis=1))

    if include_probs:
        add('p_f4_t05', np.log(np.maximum(_softmax_prob_by_feed(code, zf4, 0.5), 1e-8)))
        add('p_jv2_t05', np.log(np.maximum(_softmax_prob_by_feed(code, d['joint_v2_s82'], 0.5), 1e-8)))
        add('p_ln_t05', np.log(np.maximum(_softmax_prob_by_feed(code, d['ln_all6'], 0.5), 1e-8)))
        add('p_zm5_t05', np.log(np.maximum(_softmax_prob_by_feed(code, zfeed(code, d['b96_zm5']), 0.5), 1e-8)))
        if has_jv2_s83:
            add('p_jv3_t05', np.log(np.maximum(_softmax_prob_by_feed(code, d['joint_v2_s83'], 0.5), 1e-8)))

    for fi in range(5):
        add(f'z_f{fi + 1}', zfeed(code, cand_f[:, fi].astype(np.float64)))

    X = np.column_stack(cols).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, names


class ResidualListNetCombiner(nn.Module):
    """Zero-initialized residual over z(final4): exact final4 at init, L2-regularized global + segment weights."""

    def __init__(self, d_in: int, use_seg: bool = True, seg_scale: float = 0.5):
        super().__init__()
        self.use_seg = use_seg
        self.seg_scale = seg_scale
        self.w_glob = nn.Linear(d_in, 1, bias=False)
        nn.init.zeros_(self.w_glob.weight)
        if use_seg:
            self.w_seg = nn.Linear(d_in, 4, bias=False)
            nn.init.zeros_(self.w_seg.weight)

    def forward(self, x: torch.Tensor, base: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        out = base + self.w_glob(x).squeeze(-1)
        if self.use_seg:
            out = out + self.seg_scale * self.w_seg(x).gather(1, seg.unsqueeze(-1)).squeeze(-1)
        return out


def _lambda_ndcg_loss(scores: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """ListNet + top-weighted pairwise ranking loss directly aligned with NDCG@10."""
    scores_m = scores.masked_fill(mask < 0.5, -1e9)

    logp = F.log_softmax(scores_m, dim=-1)
    y_sum = y.sum(dim=-1, keepdim=True).clamp(min=1.0)
    valid = (y.sum(dim=-1) > 0).float()
    ln = (-(y / y_sum * logp).sum(dim=-1) * valid).sum() / valid.sum().clamp(min=1.0)

    with torch.no_grad():
        order = torch.argsort(scores_m, dim=-1, descending=True)
        ranks = torch.empty_like(order, dtype=torch.float32)
        ranks.scatter_(
            1,
            order,
            torch.arange(1, scores.size(1) + 1, device=scores.device, dtype=torch.float32)
            .unsqueeze(0)
            .expand_as(order),
        )
        disc = 1.0 / torch.log2(ranks + 1.0)

        delta_d = (disc.unsqueeze(2) - disc.unsqueeze(1)).abs()
        pos_neg = (
            (y.unsqueeze(2) > 0.5) & (y.unsqueeze(1) < 0.5) & (mask.unsqueeze(2) > 0.5) & (mask.unsqueeze(1) > 0.5)
        )
    diff = scores.unsqueeze(2) - scores.unsqueeze(1)
    pair_l = F.softplus(-diff) * delta_d * pos_neg.float()
    pair_cnt = pos_neg.float().sum().clamp(min=1.0)
    return ln + 0.5 * (pair_l.sum() / pair_cnt)


def main():
    t0 = time.time()
    has_jv2_s83 = (R6 / 'run_joint_v2_s83/out/joint_v2_s83_val.parquet').exists() and (
        R6 / 'run_joint_v2_s83/out/joint_v2_s83_test.parquet'
    ).exists()
    print(f'[final6_v2] has_joint_v2_s83={has_jv2_s83}', flush=True)

    with np.load(STORE / 'val/feeds.npz') as f:
        va_fid, va_uid, va_ts, va_coff, va_hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        va_item, va_f, va_tgt = c['item'], c['f'].astype(np.float32), c['tgt'].astype(np.float64)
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

    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
    V = {r: _load_split(va_key, va_code, va_M_row, va_seg_row, suf, has_jv2_s83) for r, suf in reg_map.items()}
    bases = {r: V[r]['final4'] for r in reg_map}

    u_hash = (np.abs(va_uid.astype(np.int64)) * np.int64(2654435761) + va_fid.astype(np.int64) * (va_uid == 0)) % 5
    has_clk = np.add.reduceat((va_tgt > 0.5).astype(np.int32), va_coff[:-1]) > 0
    seg_t = torch.from_numpy(va_seg_f.astype(np.int64))
    nf = len(va_fid)
    K_PAD = 64

    def _run_config(
        cfg_name: str,
        *,
        include_e5_ns: bool,
        include_probs: bool,
        use_seg: bool,
        wd: float,
        use_lambda: bool,
        epochs: int = 25,
        lr: float = 2.5e-3,
    ):
        X_val = {}
        feat_names = []
        for r in reg_map:
            X_val[r], feat_names = _build_features(
                V[r],
                va_code,
                va_M_row,
                va_H_row,
                va_u0_row,
                va_f,
                has_jv2_s83,
                include_e5_ns=include_e5_ns,
                include_probs=include_probs,
            )
        d_in = len(feat_names)

        def _pack(reg: str):
            base_z = zfeed(va_code, V[reg]['final4'])
            X = X_val[reg]
            Xp = np.zeros((nf, K_PAD, d_in), dtype=np.float32)
            bp = np.full((nf, K_PAD), -1e4, dtype=np.float32)
            yp = np.zeros((nf, K_PAD), dtype=np.float32)
            mp = np.zeros((nf, K_PAD), dtype=np.float32)
            for i in range(nf):
                a, b = int(va_coff[i]), int(va_coff[i + 1])
                m = b - a
                if m <= K_PAD:
                    idx = np.arange(a, b)
                else:
                    loc = np.argpartition(base_z[a:b], -K_PAD)[-K_PAD:]
                    idx = a + loc
                L = len(idx)
                Xp[i, :L] = X[idx]
                bp[i, :L] = base_z[idx]
                yp[i, :L] = (va_tgt[idx] > 0.5).astype(np.float32)
                mp[i, :L] = 1.0
            return torch.from_numpy(Xp), torch.from_numpy(bp), torch.from_numpy(yp), torch.from_numpy(mp)

        packs = [_pack('pub_k4'), _pack('priv_k7'), _pack('x2off_k7')]
        oof = {r: np.zeros(len(va_code), dtype=np.float64) for r in reg_map}
        models = []
        for fk in range(5):
            torch.manual_seed(82 + fk)
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk)
            va_mask_r = (u_hash == fk)[va_code]
            model = ResidualListNetCombiner(d_in, use_seg=use_seg)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

            for ep in range(epochs):
                perm = np.random.default_rng(82 + fk * 100 + ep).permutation(tr_idx)
                for bi in range(0, len(perm), 256):
                    fi = perm[bi : bi + 256]
                    loss_tot = 0.0
                    for Xp, bp, yp, mp in packs:
                        xb, bb, yb, mb = Xp[fi], bp[fi], yp[fi], mp[fi]
                        sb = seg_t[fi].unsqueeze(1).expand(-1, K_PAD)
                        scores = model(xb.reshape(-1, d_in), bb.reshape(-1), sb.reshape(-1)).reshape(len(fi), K_PAD)
                        if use_lambda:
                            loss_tot = loss_tot + _lambda_ndcg_loss(scores, yb, mb)
                        else:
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
                seg_r_t = torch.from_numpy(va_seg_row[va_mask_r].astype(np.int64))
                for r in reg_map:
                    xr = torch.from_numpy(X_val[r][va_mask_r])
                    br = torch.from_numpy(zfeed(va_code, V[r]['final4'])[va_mask_r].astype(np.float32))
                    oof[r][va_mask_r] = model(xr, br, seg_r_t).numpy().astype(np.float64)

        rep = _audit_6halves(cfg_name, oof, bases, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff)
        r = rep['regimes']
        print(
            f'[{cfg_name:28s}] PASS={str(rep["pass_strict"]):5s} '
            f'fresh={r["fresh"]["delta"]:+.6f}({r["fresh"]["halves_won"]}/6) '
            f'k4={r["pub_k4"]["delta"]:+.6f}({r["pub_k4"]["halves_won"]}/6,t={r["pub_k4"]["t_stat"]:.1f}) '
            f'k7={r["priv_k7"]["delta"]:+.6f}({r["priv_k7"]["halves_won"]}/6,t={r["priv_k7"]["t_stat"]:.1f}) '
            f'x2off={r["x2off_k7"]["delta"]:+.6f}({r["x2off_k7"]["halves_won"]}/6) '
            f'flip={r["priv_k7"]["top1_flip_rate"]:.3f} dw={rep["min_dw"]}/3 J_d={rep["J_delta"]:+.6f}',
            flush=True,
        )
        return (
            rep,
            models,
            feat_names,
            {
                'include_e5_ns': include_e5_ns,
                'include_probs': include_probs,
                'use_seg': use_seg,
                'wd': wd,
                'use_lambda': use_lambda,
            },
        )

    configs = [
        ('lin_only_wd2_ln', dict(include_e5_ns=True, include_probs=True, use_seg=False, wd=2.0, use_lambda=False)),
        ('lin_only_wd4_ln', dict(include_e5_ns=True, include_probs=True, use_seg=False, wd=4.0, use_lambda=False)),
        ('lin_only_wd2_lam', dict(include_e5_ns=True, include_probs=True, use_seg=False, wd=2.0, use_lambda=True)),
        ('lin_seg_wd2_ln', dict(include_e5_ns=True, include_probs=True, use_seg=True, wd=2.0, use_lambda=False)),
        ('lin_seg_wd4_ln', dict(include_e5_ns=True, include_probs=True, use_seg=True, wd=4.0, use_lambda=False)),
        ('lin_seg_wd2_lam', dict(include_e5_ns=True, include_probs=True, use_seg=True, wd=2.0, use_lambda=True)),
        ('lin_seg_wd4_lam', dict(include_e5_ns=True, include_probs=True, use_seg=True, wd=4.0, use_lambda=True)),
        ('no_e5ns_seg_wd3_lam', dict(include_e5_ns=False, include_probs=True, use_seg=True, wd=3.0, use_lambda=True)),
    ]

    best = None
    for cname, kw in configs:
        res = _run_config(cname, **kw)
        rep = res[0]
        if rep['pass_strict'] and (best is None or rep['J_delta'] > best[0]['J_delta']):
            best = res

    if best is None:
        print('\n[GATE] No config passed strict 6/6 halves + 3/3 days + all 4 regimes!', flush=True)
        return

    rep, models, feat_names, meta = best
    print(f'\n=== STRICT WINNER: {rep["name"]} (J_delta={rep["J_delta"]:+.6f}) ===', flush=True)
    print(json.dumps(rep, indent=2), flush=True)

    w_mean = np.mean([m.w_glob.weight.detach().numpy()[0] for m in models], axis=0)
    w_std = np.std([m.w_glob.weight.detach().numpy()[0] for m in models], axis=0)
    order = np.argsort(-np.abs(w_mean))
    print('\nTop 15 learned residual global weights (mean ± std across 5 user folds):', flush=True)
    for idx in order[:15]:
        print(f'  {feat_names[idx]:20s}: {w_mean[idx]:+.4f} ± {w_std[idx]:.4f}', flush=True)

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_coff, te_hoff = f['feed_id'], f['user_id'], f['c_off'], f['h_off']
    with np.load(STORE / 'test/cand.npz') as c:
        te_item, te_f = c['item'], c['f'].astype(np.float32)
    te_M = np.diff(te_coff).astype(np.int64)
    te_H = np.diff(te_hoff).astype(np.int64)
    te_code = np.repeat(np.arange(len(te_fid), dtype=np.int64), te_M)
    te_M_row = np.repeat(te_M, te_M)
    te_H_row = np.repeat(te_H, te_M)
    te_u0_row = np.repeat((te_uid == 0).astype(np.float32), te_M)
    te_seg_f = _make_segments(te_M, te_H, te_uid)
    te_seg_row = np.repeat(te_seg_f, te_M)
    te_key = pl.DataFrame({'feed_id': np.repeat(te_fid, te_M), 'item_id': te_item}).with_row_index('_r')

    td = _load_split(te_key, te_code, te_M_row, te_seg_row, 'test', has_jv2_s83)
    X_te, _ = _build_features(
        td,
        te_code,
        te_M_row,
        te_H_row,
        te_u0_row,
        te_f,
        has_jv2_s83,
        include_e5_ns=meta['include_e5_ns'],
        include_probs=meta['include_probs'],
    )
    br_te = torch.from_numpy(zfeed(te_code, td['final4']).astype(np.float32))
    seg_te_t = torch.from_numpy(te_seg_row.astype(np.int64))
    xr_te = torch.from_numpy(X_te)

    preds = []
    with torch.no_grad():
        for m in models:
            preds.append(m(xr_te, br_te, seg_te_t).numpy().astype(np.float64))
    final_te = np.mean(preds, axis=0)

    te_flip = _top1_flip_rate(te_code, td['final4'], final_te, np.ones(len(te_fid), dtype=bool), te_coff)
    print(f'\n[TEST] top1_flip_rate vs final4 = {te_flip:.4f}', flush=True)

    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    fids_te = np.repeat(te_fid, te_M)
    clean_te = break_ties_fp32(fids_te, te_item, final_te)
    sub = sample.join(
        pl.DataFrame({'feed_id': fids_te, 'item_id': te_item, 'score': clean_te}), on=['feed_id', 'item_id'], how='left'
    )
    assert sub['score'].null_count() == 0

    out_path = SUB_DIR / 'final6_res_listnet_v2_verified.parquet'
    sub.write_parquet(out_path)
    ver = verify_submission_frame(sub, sample)
    audit = {
        'winner': rep['name'],
        'meta': meta,
        'has_joint_v2_s83': has_jv2_s83,
        'test_top1_flip_vs_final4': round(te_flip, 4),
        'gate_audit': rep,
        'top_weights': {
            feat_names[i]: {'mean': round(float(w_mean[i]), 5), 'std': round(float(w_std[i]), 5)} for i in order[:15]
        },
        'verify_submission_frame': ver,
        'elapsed_sec': round(time.time() - t0, 1),
        'path': str(out_path),
    }
    (SUB_DIR / 'final6_res_listnet_v2_verified_audit.json').write_text(json.dumps(audit, indent=2))
    print(f'[SAVED] {out_path} | verify={ver}', flush=True)


if __name__ == '__main__':
    main()
