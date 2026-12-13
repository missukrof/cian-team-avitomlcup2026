from __future__ import annotations

import copy
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_union import (
    N_UNION_DIM,
    SL_BBRIDGE,
    SL_CROSSPOP,
    SL_HAWKES,
    SL_MODA,
    SL_OMNIFUT,
    UnionShard,
    to_device,
)

P0_OUT = Path('runs/prism_phase0/out')
RCLONE_CONF = Path('runs/avito_v5/rclone.conf')
GDRIVE_P1 = 'gdrive:avito_s10_v2/prism_phase1'


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def upload_p1(local_dir: Path, subdir: str, exclude_latest: bool = True) -> None:
    if not RCLONE_CONF.exists():
        log(f'[WARN] no rclone.conf, skip upload {subdir}')
        return
    dest = f'{GDRIVE_P1}/{subdir}'
    cmd = [
        'rclone',
        '--config',
        str(RCLONE_CONF),
        'copy',
        str(local_dir),
        dest,
        '--drive-chunk-size',
        '64M',
        '--transfers',
        '4',
        '--checkers',
        '4',
        '--stats-one-line',
    ]
    if exclude_latest:
        cmd += ['--exclude', 'latest.pt']
    log(f'Uploading {local_dir} -> {dest}')
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        log(f'[WARN] rclone upload rc={res.returncode}: {res.stderr[-400:]}')
    else:
        log(f'Uploaded OK -> {dest}')


def upload_p1_async(local_dir: Path, subdir: str) -> None:
    """Non-blocking background sync of best.pt + val_*.npy + audit.json to Google Drive on every NEW BEST!"""
    if not RCLONE_CONF.exists():
        return
    dest = f'{GDRIVE_P1}/{subdir}'
    cmd = [
        'rclone',
        '--config',
        str(RCLONE_CONF),
        'copy',
        str(local_dir),
        dest,
        '--exclude',
        'latest.pt',
        '--drive-chunk-size',
        '64M',
        '--transfers',
        '2',
        '--checkers',
        '2',
    ]
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log(f'  [GDrive async sync triggered -> {dest}]')


def safe_unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    n = xf.norm(dim=-1, keepdim=True)
    out = xf * ((n > eps).float() / n.clamp_min(eps))
    return out.to(x.dtype)


def _std_mat(m: np.ndarray, mask: Optional[np.ndarray] = None, clip: float = 4.0) -> np.ndarray:
    a = m.astype(np.float32).copy()
    if mask is None:
        mu = float(a[1:].mean())
        sd = max(float(a[1:].std()), 1e-6)
    else:
        mu = float(a[mask].mean())
        sd = max(float(a[mask].std()), 1e-6)
    out = np.clip((a - mu) / sd, -clip, clip)
    out[0] = 0.0
    if out.ndim == 2 and out.shape[1] == 54:
        out[:, 0] = 0.0
    return out.astype(np.float32)


class PRISMPhysicsModule(nn.Module):
    D_PHYS = 79
    D_CROSS_EDGE = 12
    D_PAIR_EDGE = 24
    K_LEARN = 4

    def __init__(self, p0_root: Path = P0_OUT):
        super().__init__()
        dis = np.load(p0_root / 'disentangle' / 'disentangle_basis.npz')
        Q_reg16 = dis['Q_reg'][:, :16].astype(np.float32)
        cat_means = dis['cat_means'].astype(np.float32)
        W_u2reg = dis['W_u2reg'][:, :16].astype(np.float32)
        global_mean = dis['global_mean'].astype(np.float32)

        av_dir = p0_root / 'avibe'
        E_av64 = np.load(av_dir / 'E_avibe_64.npy').astype(np.float32)
        E_av_cos = (E_av64 @ E_av64.T).astype(np.float32)
        T_br = np.load(av_dir / 'T_avibe_browse.npy').astype(np.float32)
        T_ct = np.load(av_dir / 'T_avibe_contact.npy').astype(np.float32)
        S_av = np.load(av_dir / 'S_avibe.npy').astype(np.float32)
        P_av = np.load(av_dir / 'P_avibe.npy').astype(np.float32)

        off_m = np.ones((54, 54), dtype=bool)
        np.fill_diagonal(off_m, False)
        off_m[0, :] = False
        off_m[:, 0] = False

        P_z = np.zeros_like(P_av)
        P_z[1:] = np.clip(
            (P_av[1:] - P_av[1:].mean(0, keepdims=True)) / np.maximum(P_av[1:].std(0, keepdims=True), 1e-6), -4.0, 4.0
        )

        self.register_buffer('Q_reg16', torch.from_numpy(Q_reg16))
        self.register_buffer('cat_means', torch.from_numpy(cat_means))
        self.register_buffer('W_u2reg', torch.from_numpy(W_u2reg))
        self.register_buffer('global_mean', torch.from_numpy(global_mean))
        self.register_buffer('E_avibe_64', torch.from_numpy(E_av64))
        self.register_buffer('E_avibe_cos', torch.from_numpy(E_av_cos))
        self.register_buffer('T_browse', torch.from_numpy(_std_mat(T_br, off_m)))
        self.register_buffer('T_contact', torch.from_numpy(_std_mat(T_ct, off_m)))
        self.register_buffer('S_avibe', torch.from_numpy(_std_mat(S_av)))
        self.register_buffer('P_avibe', torch.from_numpy(P_z))

        deep_lut = torch.zeros(11, dtype=torch.bool)
        deep_lut[4:] = True
        self.register_buffer('deep_lut', deep_lut)
        self.register_buffer('decay_w', torch.exp(-torch.arange(256, dtype=torch.float32) / 16.0))

        self.sv = nn.Linear(128, 32 * self.K_LEARN, bias=False)

    def _feed_z(self, xs: torch.Tensor, cm: torch.Tensor, eps: float = 0.03) -> torch.Tensor:
        mf = cm.float().unsqueeze(-1)
        cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        mu = (xs * mf).sum(dim=1, keepdim=True) / cnt
        var = (((xs - mu) ** 2) * mf).sum(dim=1, keepdim=True) / cnt
        return (xs - mu) / var.clamp_min(eps * eps).sqrt()

    def forward(self, b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        cm, hm = b['cm'], b['hm']
        cok, hok = b['cok'] & cm, b['hok'] & hm
        ccat = b['ccat'].clamp(0, 53)
        hcat = b['hcat'].clamp(0, 53)
        het = b['het'].clamp(0, 10)
        cf = b['cf'].float()
        xu = b['x_union'].float()
        B, M = cm.shape
        H = hm.shape[1]

        cn = safe_unit(b['cx'].float())
        hn = safe_unit(b['hx'].float())
        un = safe_unit(b['ue'].float())

        Qr = self.Q_reg16
        c_pure = safe_unit(cn - (cn @ Qr) @ Qr.T) * cok.float().unsqueeze(-1)
        h_pure = safe_unit(hn - (hn @ Qr) @ Qr.T) * hok.float().unsqueeze(-1)
        u_pure = safe_unit((un - self.global_mean) - ((un - self.global_mean) @ Qr) @ Qr.T)

        c_ec = (cn - self.cat_means[ccat]) * cok.float().unsqueeze(-1)
        h_ec = (hn - self.cat_means[hcat]) * hok.float().unsqueeze(-1)
        c_reg_raw = c_ec @ Qr
        h_reg_raw = h_ec @ Qr
        c_reg = safe_unit(c_reg_raw) * cok.float().unsqueeze(-1)
        h_reg = safe_unit(h_reg_raw) * hok.float().unsqueeze(-1)
        u_reg_pred = safe_unit(un @ self.W_u2reg)

        f2_pos = ((cf[:, :, 1] > 0) & cok).float().unsqueeze(-1)
        home_reg = (c_reg_raw * f2_pos).sum(dim=1)

        has_f2 = f2_pos.sum(dim=1) >= 2.0
        home_reg = torch.where(has_f2, home_reg, (c_reg_raw * cok.float().unsqueeze(-1)).sum(dim=1))
        home_reg = safe_unit(home_reg)

        S_raw = torch.bmm(cn, hn.transpose(1, 2))
        S_pure = torch.bmm(c_pure, h_pure.transpose(1, 2))
        S_reg = torch.bmm(c_reg, h_reg.transpose(1, 2))

        zc = safe_unit(self.sv(c_pure).view(B, M, self.K_LEARN, 32))
        zh = safe_unit(self.sv(h_pure).view(B, H, self.K_LEARN, 32))
        zu = safe_unit(self.sv(u_pure).view(B, 1, self.K_LEARN, 32))
        S_learn = torch.einsum('bmkd,bhkd->bmhk', zc, zh) * hok[:, None, :, None].float()

        same_ch = (ccat.unsqueeze(2) == hcat.unsqueeze(1)) & hm.unsqueeze(1)
        Tb_ch = self.T_browse[hcat.unsqueeze(1), ccat.unsqueeze(2)] * hm.unsqueeze(1).float()
        Tc_ch = self.T_contact[hcat.unsqueeze(1), ccat.unsqueeze(2)] * hm.unsqueeze(1).float()
        Ec_ch = self.E_avibe_cos[hcat.unsqueeze(1), ccat.unsqueeze(2)] * hm.unsqueeze(1).float()
        Sav_ch = self.S_avibe[ccat.unsqueeze(2), het.unsqueeze(1)] * same_ch.float()

        cross_edge = torch.cat(
            [
                torch.stack([S_raw, S_pure, S_reg, same_ch.float(), Tb_ch, Tc_ch, Sav_ch, Ec_ch], dim=-1),
                S_learn,
            ],
            dim=-1,
        )

        out_f: List[torch.Tensor] = []

        out_f.append(cf * 2.0 - 1.0)
        out_f.append(self._feed_z(cf, cm, 0.05))
        for k in (1.0, 2.0):
            out_f.append(torch.sin(2.0 * math.pi * k * cf))
            out_f.append(torch.cos(2.0 * math.pi * k * cf))
        cnt_m = cm.sum(dim=1, keepdim=True).float().clamp_min(1.0)
        out_f.append((cnt_m.log() / 3.0 - 1.0).expand(B, M).unsqueeze(-1))
        out_f.append((~cok).float().unsqueeze(-1))
        out_f.append((cn[:, :, 6] * cok.float()).unsqueeze(-1))

        hok_m = hok.unsqueeze(1)
        any_h = hok.any(dim=1, keepdim=True) & cok
        Sp_m = S_pure.masked_fill(~hok_m, -2.0)
        Sr_m = S_raw.masked_fill(~hok_m, -2.0)
        p_max = torch.where(any_h, Sp_m.max(dim=2).values, torch.zeros((), device=cm.device))
        r_max = torch.where(any_h, Sr_m.max(dim=2).values, torch.zeros((), device=cm.device))
        k3 = min(3, H)
        tk = Sp_m.topk(k3, dim=2).values
        tk_ok = tk > -1.5
        p_top3 = torch.where(
            any_h,
            (tk * tk_ok.float()).sum(dim=2) / tk_ok.sum(dim=2).clamp_min(1).float(),
            torch.zeros((), device=cm.device),
        )
        dw = self.decay_w[:H].unsqueeze(0) * hok.float()
        dw_n = dw / dw.sum(dim=1, keepdim=True).clamp_min(1e-6)
        p_dec = torch.bmm(S_pure * hok_m.float(), dw_n.unsqueeze(-1)).squeeze(-1) * any_h.float()
        sc_ok = hok_m & (ccat.unsqueeze(2) == hcat.unsqueeze(1))
        has_sc = sc_ok.any(dim=2) & cok
        p_sc = torch.where(
            has_sc, S_pure.masked_fill(~sc_ok, -2.0).max(dim=2).values, torch.zeros((), device=cm.device)
        )
        dp_ok = hok_m & self.deep_lut[het].unsqueeze(1)
        has_dp = dp_ok.any(dim=2) & cok
        p_dp = torch.where(
            has_dp, S_pure.masked_fill(~dp_ok, -2.0).max(dim=2).values, torch.zeros((), device=cm.device)
        )
        p_ucos = (c_pure * u_pure.unsqueeze(1)).sum(dim=-1)
        xs_pure = torch.stack([p_max, p_top3, p_dec, p_sc, p_dp, p_max - r_max, p_ucos], dim=-1)
        out_f.append(xs_pure * 2.5)
        out_f.append(self._feed_z(xs_pure, cm, 0.03))

        reg_home_cos = (c_reg * home_reg.unsqueeze(1)).sum(dim=-1)
        reg_upred_cos = (c_reg * u_reg_pred.unsqueeze(1)).sum(dim=-1)
        reg_hdec = torch.bmm(S_reg * hok_m.float(), dw_n.unsqueeze(-1)).squeeze(-1) * any_h.float()
        reg_ratio = c_reg_raw.norm(dim=-1) / c_ec.norm(dim=-1).clamp_min(1e-4) * cok.float()
        xs_reg = torch.stack([reg_home_cos, reg_upred_cos, reg_hdec, reg_ratio], dim=-1)
        out_f.append(xs_reg * 2.0)
        out_f.append(self._feed_z(xs_reg, cm, 0.03))

        sl_m = S_learn.masked_fill(~hok[:, None, :, None], -2.0).max(dim=2).values
        sl_m = torch.where(any_h.unsqueeze(-1), sl_m, torch.zeros((), device=cm.device))
        sl_dec = (S_learn * dw_n[:, None, :, None]).sum(dim=2) * any_h.float().unsqueeze(-1)
        sl_u = (zc * zu).sum(dim=-1)
        out_f.append(torch.cat([sl_m, sl_dec, sl_u], dim=-1) * 2.5)

        hm_f = hm.float()
        any_hm = hm.any(dim=1, keepdim=True) & cm
        dw_h = self.decay_w[:H].unsqueeze(0) * hm_f
        dw_hn = dw_h / dw_h.sum(dim=1, keepdim=True).clamp_min(1e-6)
        tb_max = torch.where(
            any_hm, Tb_ch.masked_fill(~hm.unsqueeze(1), -5.0).max(dim=2).values, torch.zeros((), device=cm.device)
        )
        tb_dec = (Tb_ch * dw_hn.unsqueeze(1)).sum(dim=2) * any_hm.float()
        dp_h = hm.unsqueeze(1) & self.deep_lut[het].unsqueeze(1)
        tc_dp = torch.where(
            dp_h.any(dim=2) & cm, Tc_ch.masked_fill(~dp_h, -5.0).max(dim=2).values, torch.zeros((), device=cm.device)
        )
        ec_dec = (Ec_ch * dw_hn.unsqueeze(1)).sum(dim=2) * any_hm.float()
        sav_mean = Sav_ch.sum(dim=2) / same_ch.sum(dim=2).float().clamp_min(1.0)
        nohist_flag = (~same_ch.any(dim=2)).float() * cm.float()
        out_f.append(torch.stack([tb_max, tb_dec, tc_dp, ec_dec, sav_mean, nohist_flag], dim=-1))
        out_f.append(self.P_avibe[ccat])

        cand_phys = torch.cat(out_f, dim=-1)

        cos_pure_cc = torch.bmm(c_pure, c_pure.transpose(1, 2))
        cos_reg_cc = torch.bmm(c_reg, c_reg.transpose(1, 2))
        cos_raw_cc = torch.bmm(cn, cn.transpose(1, 2))
        same_cc = (ccat.unsqueeze(2) == ccat.unsqueeze(1)) & cm.unsqueeze(2) & cm.unsqueeze(1)
        Tb_cc = self.T_browse[ccat.unsqueeze(2), ccat.unsqueeze(1)]
        Ec_cc = self.E_avibe_cos[ccat.unsqueeze(2), ccat.unsqueeze(1)]
        Sl_cc = torch.einsum('bmkd,bnkd->bmnk', zc, zc)

        df = cf.unsqueeze(2) - cf.unsqueeze(1)
        adf4 = df[:, :, :, 3:4].abs()

        key_cols = xu[:, :, [177, 188, 194, 197, 101, 161, 0, 6]]
        dkey = (key_cols.unsqueeze(2) - key_cols.unsqueeze(1)).clamp(-6.0, 6.0) / 3.0

        pair_edge = torch.cat(
            [
                torch.stack([cos_pure_cc, cos_reg_cc, cos_raw_cc, same_cc.float(), Tb_cc, Ec_cc], dim=-1),
                Sl_cc,
                df,
                adf4,
                dkey,
            ],
            dim=-1,
        )

        eye = torch.eye(M, dtype=torch.bool, device=cm.device).unsqueeze(0)
        ok_nb = cm.unsqueeze(1) & (~eye)
        w_sim = F.softmax(cos_pure_cc.float().masked_fill(~ok_nb, -1e4) * 6.0, dim=-1) * ok_nb.float()
        sc_nb = same_cc & (~eye)
        w_cat = sc_nb.float() / sc_nb.sum(dim=-1, keepdim=True).float().clamp_min(1.0)

        return {
            'c_pure': c_pure,
            'h_pure': h_pure,
            'u_pure': u_pure,
            'c_reg': c_reg,
            'h_reg': h_reg,
            'u_reg_pred': u_reg_pred,
            'cand_phys': cand_phys,
            'cross_edge': cross_edge,
            'pair_edge': pair_edge,
            'w_sim': w_sim,
            'w_cat': w_cat,
            'key_cols': key_cols,
        }


class PLR(nn.Module):
    """Periodic Linear-ReLU numerical embedder."""

    def __init__(self, n_in: int, d_out: int, k: int = 8, dout_per: int = 4, sigma: float = 0.25):
        super().__init__()
        self.c = nn.Parameter(torch.randn(n_in, k) * sigma)
        self.w = nn.Parameter(torch.randn(n_in, 2 * k, dout_per) * ((2 * k) ** -0.5))
        self.b = nn.Parameter(torch.zeros(n_in, dout_per))
        self.out = nn.Sequential(nn.Linear(n_in * (dout_per + 1), d_out), nn.GELU(), nn.Linear(d_out, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float().clamp(-20.0, 20.0)
        v = (2.0 * math.pi) * xf.unsqueeze(-1) * self.c
        p = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)
        e = F.relu(torch.einsum('...nk,nkd->...nd', p, self.w) + self.b)
        feat = torch.cat([e, xf.unsqueeze(-1)], dim=-1).flatten(-2)
        return self.out(feat.to(self.out[0].weight.dtype))


class PAL(nn.Module):
    """Position-bias tower (train ONLY on non-random feeds; strictly zeroed at val/test)."""

    def __init__(self, d: int = 64):
        super().__init__()
        self.r_emb = nn.Embedding(64, d)
        self.e_emb = nn.Embedding(32, d)
        self.mlp = nn.Sequential(nn.Linear(2 * d + 5, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, pos: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
        big = pos.masked_fill(~cm, 10**6)
        r = (big.unsqueeze(1) < big.unsqueeze(2)).sum(-1)
        M = cm.sum(1, keepdim=True).clamp_min(1)
        e = (M - 1 - r).clamp_min(0)
        rf, ef = r.float(), e.float()
        x = torch.stack(
            [
                rf / M.float(),
                torch.log1p(rf) / 5.0,
                torch.log1p(ef) / 5.0,
                (M.float().log() / 5.0).expand_as(rf),
                torch.log1p(pos.clamp(0, 5000).float()) / 5.0,
            ],
            dim=-1,
        )
        return self.mlp(torch.cat([self.r_emb(r.clamp(max=63)), self.e_emb(e.clamp(max=31)), x], dim=-1)).squeeze(-1)


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def apply_to(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        sd = model.state_dict()
        for k, v in self.shadow.items():
            if k in sd:
                sd[k].copy_(v.to(sd[k].dtype))
        return backup

    def restore(self, model: nn.Module, backup: Dict[str, torch.Tensor]) -> None:
        model.load_state_dict(backup)


def ranking_loss(
    logits: torch.Tensor,
    aux_cat_logits: Optional[torch.Tensor],
    pal_bias: Optional[torch.Tensor],
    b: Dict[str, torch.Tensor],
    aux_cat_w: float = 0.15,
) -> torch.Tensor:
    cm = b['cm']
    y = b['tgt'].float() * cm.float()
    dom = b['dom'].float()
    pos = b['pos']
    B, M = cm.shape

    s = logits.float()
    if pal_bias is not None:
        use_pal = (dom < 0.5) & (torch.rand(B, device=s.device) > 0.25)
        s = s + pal_bias.float() * use_pal.float().unsqueeze(1)

    w_feed = (1.0 + 2.5 * dom) * b['order_w'].float().clamp(0.25, 4.0)
    has_pos = (y.sum(dim=1) > 0) & (cm.sum(dim=1) >= 2)
    if not has_pos.any():
        return s.sum() * 0.0

    big = pos.masked_fill(~cm, -1)
    max_pos = big.max(dim=1, keepdim=True).values
    is_tail = (pos >= max_pos - 1) & (dom.unsqueeze(1) < 0.5)
    y_w = y * torch.where(is_tail, torch.full_like(y, 0.35), torch.ones_like(y))
    y_sum = y_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
    p_tgt = y_w / y_sum

    s_m = s.masked_fill(~cm, -1e4)
    log_p = F.log_softmax(s_m, dim=-1)
    l_list = -(p_tgt * log_p).sum(dim=-1)
    loss_main = (l_list * w_feed * has_pos.float()).sum() / (w_feed * has_pos.float()).sum().clamp_min(1.0)

    diff = s.unsqueeze(2) - s.unsqueeze(1)
    pair_m = (y.unsqueeze(2) > 0.5) & (y.unsqueeze(1) < 0.5) & cm.unsqueeze(2) & cm.unsqueeze(1)
    if pair_m.any():
        l_pair = F.softplus(-diff) * pair_m.float()
        per_feed_pair = l_pair.sum(dim=(1, 2)) / pair_m.sum(dim=(1, 2)).float().clamp_min(1.0)
        loss_pair = (per_feed_pair * w_feed * has_pos.float()).sum() / (w_feed * has_pos.float()).sum().clamp_min(1.0)
        loss = loss_main + 0.35 * loss_pair
    else:
        loss = loss_main

    if aux_cat_logits is not None and aux_cat_w > 0.0:
        is_prod = dom < 0.2
        if is_prod.any():
            a_s = aux_cat_logits.float()[is_prod]
            a_cm = cm[is_prod]
            a_cat = b['ccat'][is_prod]
            a_pos = pos[is_prod]

            same_c = (a_cat.unsqueeze(2) == a_cat.unsqueeze(1)) & a_cm.unsqueeze(2) & a_cm.unsqueeze(1)
            cnt_c = same_c.sum(dim=2)

            rk_c = (same_c & (a_pos.unsqueeze(1) < a_pos.unsqueeze(2))).sum(dim=2).float()

            ok_p = same_c & (a_pos.unsqueeze(2) < a_pos.unsqueeze(1)) & (cnt_c.unsqueeze(2) >= 3)
            if ok_p.any():
                da = a_s.unsqueeze(2) - a_s.unsqueeze(1)
                l_aux = (F.softplus(-da) * ok_p.float()).sum() / ok_p.float().sum().clamp_min(1.0)
                loss = loss + aux_cat_w * l_aux

    return loss


def exact_ndcg_pessimistic(scores: np.ndarray, tgt: np.ndarray, c_off: np.ndarray) -> float:
    """Exact competition full-feed binary-gain NDCG with pessimistic tie-breaking."""
    n_f = len(c_off) - 1
    max_m = int(np.max(np.diff(c_off)))
    disc = 1.0 / np.log2(np.arange(2, max_m + 2, dtype=np.float64))
    idcg = np.concatenate([[0.0], np.cumsum(disc)])
    tot = 0.0
    n_sc = 0
    for f in range(n_f):
        a, b = int(c_off[f]), int(c_off[f + 1])
        y = tgt[a:b] > 0
        k = int(y.sum())
        if k == 0:
            continue
        s = scores[a:b]
        order = np.lexsort((y, -s))
        tot += float(disc[: len(order)][y[order]].sum()) / float(idcg[k])
        n_sc += 1
    return tot / max(n_sc, 1)


@torch.no_grad()
def predict_shard(
    model: nn.Module,
    shard: UnionShard,
    device: torch.device,
    batch_size: int = 128,
    hcap: int = 192,
) -> np.ndarray:
    """Deterministic full-shard inference returning float32 scores aligned with cand.npz."""
    model.eval()
    out = np.zeros(shard.n_cands, dtype=np.float32)
    c_off = shard.c_off
    for b in shard.iter_batches(batch_size=batch_size, shuffle=False, hcap=hcap, mcap=1024):
        fids = b['fids'].numpy()
        bt = to_device(b, device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model(bt, return_aux=False)
        sc = logits.float().cpu().numpy()
        for i, fi in enumerate(fids):
            a, e = int(c_off[fi]), int(c_off[fi + 1])
            out[a:e] = sc[i, : e - a]
    return out


def eval_multi_horizon(
    model: nn.Module,
    val_shards: Dict[str, UnionShard],
    device: torch.device,
    cold_mask: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Evaluate model across val_fresh, val_k4, val_k7 (exact pessimistic NDCG)."""
    metrics = {}
    preds = {}
    for h_name, sh in val_shards.items():
        sc = predict_shard(model, sh, device=device)
        ndcg = exact_ndcg_pessimistic(sc, sh.c_tgt, sh.c_off)
        metrics[f'ndcg_{h_name}'] = round(ndcg, 5)
        preds[h_name] = sc
    if 'ndcg_k4' in metrics and 'ndcg_k7' in metrics:
        metrics['ndcg_k4k7_mean'] = round(0.5 * (metrics['ndcg_k4'] + metrics['ndcg_k7']), 5)
    return metrics, preds
