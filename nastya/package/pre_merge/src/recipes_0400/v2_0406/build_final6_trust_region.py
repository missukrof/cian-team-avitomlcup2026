from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, verify_submission_frame, zfeed
from recipes_0400.r6_ensemble_submit.judge_0400 import make_six_user_halves

R6 = ROOT / 'r6_prelim_work'
STORE = R6 / 'store'
SUB_DIR = R6 / 'submissions'


def _load_col(path: Path, key_df: pl.DataFrame, col: str = 'score') -> np.ndarray:
    d = pl.read_parquet(path).select(
        pl.col('feed_id').cast(key_df.schema['feed_id']),
        pl.col('item_id').cast(key_df.schema['item_id']),
        pl.col(col).cast(pl.Float64).alias('s'),
    )
    if d.height != key_df.height:
        raise ValueError(f'Wrong number of rows in {path}')
    j = key_df.join(d, on=['feed_id', 'item_id'], how='left', validate='1:1').sort('_r')
    if j['s'].null_count() or not j['s'].is_finite().all():
        raise ValueError(f'Invalid or missing scores in {path} col={col}')
    return j['s'].to_numpy()


def _make_segments(M: np.ndarray, H: np.ndarray, uid: np.ndarray) -> np.ndarray:
    seg = np.zeros(len(M), dtype=np.int32)
    seg[(M > 40) & (M <= 120)] = 1
    seg[M > 120] = 2
    seg[(uid == 0) | (H == 0)] = 3
    return seg


def _load_split(
    key_df: pl.DataFrame, code: np.ndarray, M_row: np.ndarray, seg_row: np.ndarray, suf: str
) -> dict[str, np.ndarray]:
    alt_suf = 'val_k7' if suf == 'val_k7_x2off' else suf
    b96p = ROOT / f'interface/b96parts/b96parts_{alt_suf}.parquet'
    out: dict[str, np.ndarray] = {}
    for c in ('zform', 'zm5', 'zm6', 'fm', 's'):
        out[f'b96_{c}'] = _load_col(b96p, key_df, c)

    out['b96'] = zfeed(code, out['b96_s'])
    out['f5t2'] = _load_col(ROOT / f'deliveries/f5t2/f5t2_{alt_suf}.parquet', key_df)
    out['e10j'] = zfeed(code, _load_col(R6 / f'alt10_parts/e10j80_{alt_suf}.parquet', key_df))
    out['e11j'] = zfeed(code, _load_col(R6 / f'alt10_parts/e11j82_{alt_suf}.parquet', key_df))
    out['ln_all6'] = zfeed(code, _load_col(ROOT / f'deliveries/ln_all6/ln_all6_{alt_suf}.parquet', key_df))
    out['e5_ns_T1'] = zfeed(code, _load_col(ROOT / f'e8ns/results/e5_ns_T1_{alt_suf}.parquet', key_df))

    run_names = [
        'r1_joint_s82',
        'r1_xdec_s82',
        'r2_cf_full_s82',
        'r3_debiased_s82',
        'joint_v2_s82',
        'joint_v2_s83',
        'xdec_v2_s82',
        'hstu_rf_s82',
        'hstu_rf_s83',
    ]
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


def _build_clean_X(
    d: dict[str, np.ndarray],
    code: np.ndarray,
    M_row: np.ndarray,
    H_row: np.ndarray,
    u0_row: np.ndarray,
    include_e5_ns: bool = True,
) -> tuple[np.ndarray, list[str]]:
    feat_keys = [
        'b96_zform',
        'b96_zm5',
        'b96_zm6',
        'b96_fm',
        'f5t2',
        'e10j',
        'e11j',
        'ln_all6',
        'r1_joint_s82',
        'joint_v2_s82',
        'joint_v2_s83',
        'r1_xdec_s82',
        'r3_debiased_s82',
        'xdec_v2_s82',
        'hstu_rf_s82',
        'hstu_rf_s83',
        'r2_cf_full_s82',
    ]
    if include_e5_ns:
        feat_keys.insert(8, 'e5_ns_T1')

    cols, names = [], []
    for k in feat_keys:
        if k == 'b96_fm':
            cols.append(np.clip(d[k], -5.0, 5.0))
            names.append('b96_fm')
        elif k == 'f5t2':
            cols.append(np.clip(d[k], -5.0, 5.0))
            names.append('f5t2_raw')
            cols.append(np.clip(np.maximum(d[k], 0.0), 0.0, 5.0))
            names.append('f5t2_pos')
            cols.append(np.clip(np.minimum(d[k], 0.0), -5.0, 0.0))
            names.append('f5t2_neg')
        else:
            cols.append(zfeed(code, d[k]))
            names.append(k)

    zf4 = zfeed(code, d['final4'])
    v_stack = [
        d['joint_v2_s82'],
        d['joint_v2_s83'],
        d['ln_all6'],
        d['xdec_v2_s82'],
        d['r1_joint_s82'],
        0.5 * (d['hstu_rf_s82'] + d['hstu_rf_s83']),
    ]
    if include_e5_ns:
        v_stack.append(d['e5_ns_T1'])
    V = np.column_stack(v_stack)
    cols.extend(
        [
            zf4,
            V.mean(axis=1) - zf4,
            V.std(axis=1),
            (M_row <= 40).astype(np.float64),
            ((M_row > 40) & (M_row <= 120)).astype(np.float64),
            (M_row > 120).astype(np.float64),
            ((u0_row > 0.5) | (H_row == 0)).astype(np.float64),
        ]
    )
    names.extend(['z_final4', 'v_mean_minus_f4', 'v_std', 'seg_short', 'seg_mid', 'seg_long', 'seg_cold'])
    X = np.nan_to_num(np.column_stack(cols).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return X, names


class ResidualGateNet(nn.Module):
    def __init__(self, d_in: int, use_seg: bool = True):
        super().__init__()
        self.use_seg = use_seg
        self.w_glob = nn.Linear(d_in, 1, bias=False)
        nn.init.zeros_(self.w_glob.weight)
        if use_seg:
            self.w_seg = nn.Linear(d_in, 4, bias=False)
            nn.init.zeros_(self.w_seg.weight)

    def delta(self, x: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        d = self.w_glob(x).squeeze(-1)
        if self.use_seg:
            d = d + 0.5 * self.w_seg(x).gather(1, seg.unsqueeze(-1)).squeeze(-1)
        return d

    def forward(self, x: torch.Tensor, base: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        return base + self.delta(x, seg)


def _top1_flip(a: np.ndarray, b: np.ndarray, va_sc: np.ndarray, coff: np.ndarray) -> float:
    flips = sum(
        1 for i in np.flatnonzero(va_sc) if np.argmax(a[coff[i] : coff[i + 1]]) != np.argmax(b[coff[i] : coff[i + 1]])
    )
    return flips / max(int(va_sc.sum()), 1)


def _audit_6h(
    name: str,
    cands: dict[str, np.ndarray],
    bases: dict[str, np.ndarray],
    va_code,
    va_tgt,
    va_sc,
    va_uid,
    va_fid,
    va_ts,
    va_seg_f,
    va_coff,
) -> dict:
    raw_h = make_six_user_halves(va_uid, va_fid)
    six_h = [hm & va_sc for hm in raw_h] + [(~hm) & va_sc for hm in raw_h]
    days = (va_ts // 86400).astype(np.int64)
    udays = np.sort(np.unique(days[va_sc]))
    day_bins = np.array_split(udays, 3)

    rep = {'name': name, 'regimes': {}, 'pass_6_6': True, 'pass_5_6': True, 'min_hw': 6, 'min_dw': 3}
    for rname in ('fresh', 'pub_k4', 'priv_k7', 'x2off_k7'):
        sb = ndcg_pessimistic_per_feed(va_code, va_tgt, bases[rname])
        sc = ndcg_pessimistic_per_feed(va_code, va_tgt, cands[rname])
        diff = sc[va_sc] - sb[va_sc]
        delta = float(diff.mean())
        se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
        hw = sum(1 for hm in six_h if float((sc[hm] - sb[hm]).mean()) > 0)
        min_hd = min(float((sc[hm] - sb[hm]).mean()) for hm in six_h)
        dw = sum(
            1 for db in day_bins if float((sc[va_sc & np.isin(days, db)] - sb[va_sc & np.isin(days, db)]).mean()) > 0
        )
        day_d = {
            f'd{di}': round(float((sc[va_sc & np.isin(days, db)] - sb[va_sc & np.isin(days, db)]).mean()), 6)
            for di, db in enumerate(day_bins)
        }
        segs = {
            sn: round(float((sc[va_sc & (va_seg_f == si)] - sb[va_sc & (va_seg_f == si)]).mean()), 6)
            for si, sn in enumerate(('short<=40', 'mid_40..120', 'long>120', 'anon_or_H0'))
        }
        flip = _top1_flip(bases[rname], cands[rname], va_sc, va_coff)
        rep['regimes'][rname] = {
            'base': round(float(sb[va_sc].mean()), 6),
            'cand': round(float(sc[va_sc].mean()), 6),
            'delta': round(delta, 6),
            'se': round(se, 6),
            't_stat': round(delta / max(se, 1e-12), 2),
            'halves_won': hw,
            'min_half_delta': round(min_hd, 6),
            'days_won': dw,
            'day_deltas': day_d,
            'top1_flip_rate': round(flip, 4),
            'segs': segs,
        }
        if delta <= 0 or hw < 6 or dw < 3:
            rep['pass_6_6'] = False
        if delta <= 0 or hw < 5 or dw < 2:
            rep['pass_5_6'] = False
        rep['min_hw'] = min(rep['min_hw'], hw)
        rep['min_dw'] = min(rep['min_dw'], dw)
    rep['J_delta'] = round(
        0.25 * rep['regimes']['pub_k4']['delta']
        + 0.55 * rep['regimes']['priv_k7']['delta']
        + 0.20 * rep['regimes']['x2off_k7']['delta'],
        6,
    )
    return rep


def main():
    t0 = time.time()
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

    reg_map = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
    V = {r: _load_split(va_key, va_code, va_M_row, va_seg_row, suf) for r, suf in reg_map.items()}
    bases = {r: V[r]['final4'] for r in reg_map}
    bases_z = {r: zfeed(va_code, bases[r]) for r in reg_map}

    u_hash = (np.abs(va_uid.astype(np.int64)) * np.int64(2654435761) + va_fid.astype(np.int64) * (va_uid == 0)) % 5
    has_clk = np.add.reduceat((va_tgt > 0.5).astype(np.int32), va_coff[:-1]) > 0
    seg_t = torch.from_numpy(va_seg_f.astype(np.int64))
    nf = len(va_fid)
    K_PAD = 64

    def _fit_oof_delta(include_e5_ns: bool, use_seg: bool, wd: float):
        X_val, feat_names = {}, []
        for r in reg_map:
            X_val[r], feat_names = _build_clean_X(
                V[r], va_code, va_M_row, va_H_row, va_u0_row, include_e5_ns=include_e5_ns
            )
        d_in = len(feat_names)

        def _pack(reg: str):
            bz = bases_z[reg]
            X = X_val[reg]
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
            return torch.from_numpy(Xp), torch.from_numpy(bp), torch.from_numpy(yp), torch.from_numpy(mp)

        packs = [_pack('pub_k4'), _pack('priv_k7')]
        oof_delta = {r: np.zeros(len(va_code), dtype=np.float64) for r in reg_map}
        models = []
        for fk in range(5):
            torch.manual_seed(82 + fk)
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk)
            va_mask_r = (u_hash == fk)[va_code]
            model = ResidualGateNet(d_in, use_seg=use_seg)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
            for ep in range(25):
                perm = np.random.default_rng(82 + fk * 100 + ep).permutation(tr_idx)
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
                        loss_tot = loss_tot + (-(yb / ys * logp).sum(dim=-1) * valid).sum() / valid.sum().clamp(min=1.0)
                    opt.zero_grad()
                    loss_tot.backward()
                    opt.step()
            model.eval()
            models.append(model)
            with torch.no_grad():
                sr = torch.from_numpy(va_seg_row[va_mask_r].astype(np.int64))
                for r in reg_map:
                    xr = torch.from_numpy(X_val[r][va_mask_r])
                    oof_delta[r][va_mask_r] = model.delta(xr, sr).numpy().astype(np.float64)
        return oof_delta, models, feat_names

    specs = [
        ('full18_seg_wd1.0', True, True, 1.0),
        ('full18_seg_wd0.5', True, True, 0.5),
        ('full18_lin_wd1.0', True, False, 1.0),
        ('no_e5ns_seg_wd1.0', False, True, 1.0),
        ('no_e5ns_lin_wd1.0', False, False, 1.0),
    ]

    best = None
    for sname, inc_e5, use_seg, wd in specs:
        print(f'\n=== Training 5-fold User-OOF: {sname} ===', flush=True)
        oof_d, models, feat_names = _fit_oof_delta(inc_e5, use_seg, wd)
        for gamma in (0.15, 0.25, 0.35, 0.50, 0.70, 1.00):
            cands = {r: bases_z[r] + gamma * oof_d[r] for r in reg_map}
            rep = _audit_6h(
                f'{sname}_g{gamma:.2f}', cands, bases, va_code, va_tgt, va_sc, va_uid, va_fid, va_ts, va_seg_f, va_coff
            )
            rg = rep['regimes']
            print(
                f'  [g={gamma:.2f}] 6/6={str(rep["pass_6_6"]):5s} 5/6={str(rep["pass_5_6"]):5s} '
                f'fresh={rg["fresh"]["delta"]:+.6f}({rg["fresh"]["halves_won"]}/6) '
                f'k4={rg["pub_k4"]["delta"]:+.6f}({rg["pub_k4"]["halves_won"]}/6,t={rg["pub_k4"]["t_stat"]:.2f}) '
                f'k7={rg["priv_k7"]["delta"]:+.6f}({rg["priv_k7"]["halves_won"]}/6,t={rg["priv_k7"]["t_stat"]:.2f}) '
                f'x2off={rg["x2off_k7"]["delta"]:+.6f}({rg["x2off_k7"]["halves_won"]}/6,t={rg["x2off_k7"]["t_stat"]:.2f}) '
                f'flip={rg["priv_k7"]["top1_flip_rate"]:.3f} dw={rep["min_dw"]}/3 J_d={rep["J_delta"]:+.6f}',
                flush=True,
            )

            key = (rep['pass_6_6'], rep['pass_5_6'], rg['priv_k7']['top1_flip_rate'] <= 0.13, rep['J_delta'])
            if rep['pass_5_6'] and (best is None or key > best[0]):
                best = (
                    key,
                    rep,
                    models,
                    feat_names,
                    {'sname': sname, 'include_e5_ns': inc_e5, 'use_seg': use_seg, 'wd': wd, 'gamma': gamma},
                )

    if best is None:
        print('\n[GATE] No config passed >=5/6 halves across all 4 regimes.', flush=True)
        return

    _, rep, models, feat_names, meta = best
    print(f'\n=== STRICT WINNER: {rep["name"]} (6/6={rep["pass_6_6"]}, J_delta={rep["J_delta"]:+.6f}) ===', flush=True)
    print(json.dumps(rep, indent=2), flush=True)

    w_mean = np.mean([m.w_glob.weight.detach().numpy()[0] for m in models], axis=0)
    w_std = np.std([m.w_glob.weight.detach().numpy()[0] for m in models], axis=0)
    order = np.argsort(-np.abs(w_mean))
    print('\nTop 15 learned global residual weights (mean ± std across 5 user folds):', flush=True)
    for idx in order[:15]:
        print(f'  {feat_names[idx]:20s}: {w_mean[idx]:+.4f} ± {w_std[idx]:.4f}', flush=True)

    with np.load(STORE / 'test/feeds.npz') as f:
        te_fid, te_uid, te_coff, te_hoff = f['feed_id'], f['user_id'], f['c_off'], f['h_off']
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

    td = _load_split(te_key, te_code, te_M_row, te_seg_row, 'test')
    X_te, _ = _build_clean_X(td, te_code, te_M_row, te_H_row, te_u0_row, include_e5_ns=meta['include_e5_ns'])
    bz_te = zfeed(te_code, td['final4'])
    seg_te_t = torch.from_numpy(te_seg_row.astype(np.int64))
    xr_te = torch.from_numpy(X_te)

    with torch.no_grad():
        delta_te = np.mean([m.delta(xr_te, seg_te_t).numpy().astype(np.float64) for m in models], axis=0)
    final_te = bz_te + meta['gamma'] * delta_te

    te_flip = _top1_flip(td['final4'], final_te, np.ones(len(te_fid), dtype=bool), te_coff)
    print(f'\n[TEST] top1_flip_rate vs final4 = {te_flip:.4f}', flush=True)

    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    fids_te = np.repeat(te_fid, te_M)
    clean_te = break_ties_fp32(fids_te, te_item, final_te)
    sub = sample.join(
        pl.DataFrame({'feed_id': fids_te, 'item_id': te_item, 'score': clean_te}), on=['feed_id', 'item_id'], how='left'
    )
    assert sub['score'].null_count() == 0

    out_path = SUB_DIR / 'final6_trust_region_v2_verified.parquet'
    sub.write_parquet(out_path)
    ver = verify_submission_frame(sub, sample)
    audit = {
        'winner': rep['name'],
        'meta': meta,
        'test_top1_flip_vs_final4': round(te_flip, 4),
        'gate_audit': rep,
        'top_weights': {
            feat_names[i]: {'mean': round(float(w_mean[i]), 5), 'std': round(float(w_std[i]), 5)} for i in order[:15]
        },
        'verify_submission_frame': ver,
        'elapsed_sec': round(time.time() - t0, 1),
        'path': str(out_path),
    }
    (SUB_DIR / 'final6_trust_region_v2_verified_audit.json').write_text(json.dumps(audit, indent=2))
    print(f'[SAVED] {out_path} | verify={ver}', flush=True)


if __name__ == '__main__':
    main()
