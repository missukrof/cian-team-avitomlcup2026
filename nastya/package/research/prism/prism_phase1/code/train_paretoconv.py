from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_union import N_UNION_DIM, STORE_ROOT, UnionShard, to_device
from prism_physics import (
    EMA,
    PAL,
    PLR,
    PRISMPhysicsModule,
    eval_multi_horizon,
    log,
    predict_shard,
    ranking_loss,
    upload_p1,
    upload_p1_async,
)
from train_pairedge_v6 import BiasedMHA

SC = 11.3


class DCNLayer(nn.Module):
    def __init__(self, d: int, rank: int = 96, drop: float = 0.08):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.v = nn.Linear(d, rank, bias=False)
        self.u = nn.Linear(rank, d)
        self.dp = nn.Dropout(drop)
        nn.init.zeros_(self.u.weight)
        nn.init.zeros_(self.u.bias)

    def forward(self, x: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        return x + self.dp(x0 * self.u(F.gelu(self.v(self.ln(x)))))


class SetMixBlock(nn.Module):
    """Attention-free multi-scale feed + pure-nearest competitor + same-category SwiGLU contrast mixer."""

    def __init__(self, d: int, drop: float = 0.08):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.w_g = nn.Linear(5 * d, 2 * d)
        self.w_v = nn.Linear(5 * d, 2 * d)
        self.out = nn.Linear(2 * d, d)
        self.dp = nn.Dropout(drop)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, cm: torch.Tensor, w_sim: torch.Tensor, w_cat: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        mf = cm.float().unsqueeze(-1)
        cnt = mf.sum(1, keepdim=True).clamp_min(1.0)
        m_all = (h * mf).sum(1, keepdim=True) / cnt
        mx_all = h.masked_fill(~cm.unsqueeze(-1), -1e4).max(1, keepdim=True).values
        m_sim = torch.bmm(w_sim.to(h.dtype), h)
        m_cat = torch.bmm(w_cat.to(h.dtype), h)
        ctx = torch.cat([h, h - m_all, h - m_sim, h - m_cat, mx_all - h], dim=-1)
        return x + self.dp(self.out(F.silu(self.w_g(ctx)) * self.w_v(ctx)))


class MissionSlotEM(nn.Module):
    def __init__(self, d: int, n_slots: int = 8, n_iters: int = 3, drop: float = 0.08):
        super().__init__()
        self.d, self.k, self.iters = d, n_slots, n_iters
        self.slot_mu = nn.Parameter(torch.randn(1, n_slots, d) * 0.02)
        self.norm_h = nn.LayerNorm(d)
        self.norm_s = nn.LayerNorm(d)
        self.to_k = nn.Linear(d, d, bias=False)
        self.to_v = nn.Linear(d, d, bias=False)
        self.to_q = nn.Linear(d, d, bias=False)
        self.gru = nn.GRUCell(d, d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.cand_q = nn.Linear(d, d, bias=False)
        self.miss_k = nn.Linear(d, d, bias=False)
        self.miss_v = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d)
        self.gate = nn.Parameter(torch.tensor(0.1))
        self.dp = nn.Dropout(drop)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self, c: torch.Tensor, h_enc: torch.Tensor, cm: torch.Tensor, hm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, D = c.shape
        hn = self.norm_h(h_enc)
        kh = self.to_k(hn).float()
        vh = self.to_v(hn).float()
        slots = self.slot_mu.expand(B, -1, -1).float()
        scale = D**-0.5
        hm_f = hm[:, None, :].float()
        with torch.amp.autocast('cuda', enabled=False):
            for _ in range(self.iters):
                qs = self.to_q(self.norm_s(slots.to(c.dtype))).float()
                logits = (torch.bmm(qs, kh.transpose(1, 2)) * scale).clamp(-20.0, 20.0)
                attn = F.softmax(logits, dim=1) * hm_f
                attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                upd = torch.bmm(attn, vh)
                slots = self.gru(upd.reshape(B * self.k, D), slots.reshape(B * self.k, D)).reshape(B, self.k, D)
                slots = slots + self.mlp(slots.to(c.dtype)).float()
            cm_f = cm.float().unsqueeze(-1)
            c_mean = (c.float() * cm_f).sum(1, keepdim=True) / cm_f.sum(1, keepdim=True).clamp_min(1.0)
            mk = self.miss_k(slots.to(c.dtype)).float()
            mv = self.miss_v(slots.to(c.dtype)).float()
            log_pi = F.log_softmax(
                (torch.bmm(self.cand_q(c_mean.to(c.dtype)).float(), mk.transpose(1, 2)) * scale).clamp(-20.0, 20.0),
                dim=-1,
            )
            u_mk = (torch.bmm(self.cand_q(c).float(), mk.transpose(1, 2)) * scale).clamp(-20.0, 20.0)
            joint = u_mk + log_pi
            lse_score = torch.logsumexp(joint, dim=-1)
            m_ctx = torch.bmm(F.softmax(joint, dim=-1), mv).to(c.dtype)
        return c + self.dp(self.out(m_ctx)), self.gate * lse_score


class SinkhornTournament(nn.Module):
    """Differentiable Log-Domain Sinkhorn Optimal-Transport pairwise tournament over 24D PRISM edges."""

    def __init__(self, d: int, e_dim: int, n_heads: int = 4, n_iters: int = 4, drop: float = 0.08):
        super().__init__()
        self.nh, self.iters, self.hd = n_heads, n_iters, d // n_heads
        self.ln = nn.LayerNorm(d)
        self.edge_mlp = nn.Sequential(nn.Linear(e_dim, 48), nn.GELU(), nn.Linear(48, n_heads))
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(2 * d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(3 * d, d))
        self.dp = nn.Dropout(drop)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, cm: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        B, M, D = x.shape
        h = self.ln(x)
        q = self.q(h).view(B, M, self.nh, self.hd).transpose(1, 2).float()
        k = self.k(h).view(B, M, self.nh, self.hd).transpose(1, 2).float()
        v = self.v(h).view(B, M, self.nh, self.hd).transpose(1, 2).float()
        eb = self.edge_mlp(edge_feat).permute(0, 3, 1, 2).float()
        with torch.amp.autocast('cuda', enabled=False):
            logits = ((torch.matmul(q, k.transpose(-1, -2)) * (self.hd**-0.5)) + eb).clamp(-20.0, 20.0)
            pair_ok = cm[:, None, :, None] & cm[:, None, None, :]
            log_p = logits.masked_fill(~pair_ok, -1e4)
            for _ in range(self.iters):
                log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
                log_p = log_p.masked_fill(~pair_ok, -1e4)
                log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
                log_p = log_p.masked_fill(~pair_ok, -1e4)
            P = torch.exp(log_p.clamp(max=0.0)) * pair_ok.float()
            fwd = torch.matmul(P, v).transpose(1, 2).reshape(B, M, D)
            rev = torch.matmul(P.transpose(-1, -2), v).transpose(1, 2).reshape(B, M, D)
        x = x + self.dp(self.out(torch.cat([fwd, fwd - rev], dim=-1).to(x.dtype)))
        return x + self.dp(self.ff(x))


class RankConvUNet1D(nn.Module):
    """Multi-scale 1D-Conv UNet operating on candidates sorted by preliminary rank."""

    def __init__(self, d: int, drop: float = 0.08):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.enc1 = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
        )
        self.down1 = nn.Conv1d(d, d, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
        )
        self.down2 = nn.Conv1d(d, d, 3, stride=2, padding=1)
        self.mid = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
            nn.Conv1d(d, d, 5, padding=2),
            nn.GroupNorm(8, d),
            nn.GELU(),
        )
        self.dec2 = nn.Sequential(nn.Conv1d(2 * d, d, 5, padding=2), nn.GroupNorm(8, d), nn.GELU())
        self.dec1 = nn.Sequential(nn.Conv1d(2 * d, d, 5, padding=2), nn.GroupNorm(8, d), nn.GELU())
        self.out = nn.Linear(d, d)
        self.dp = nn.Dropout(drop)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, cm: torch.Tensor, order_scores: torch.Tensor) -> torch.Tensor:
        B, M, D = x.shape
        key = order_scores.detach().float().masked_fill(~cm, -1e9)
        idx = torch.argsort(key, dim=1, descending=True)
        inv = torch.argsort(idx, dim=1)
        xs = torch.gather(self.ln(x), 1, idx.unsqueeze(-1).expand(-1, -1, D))
        ms = torch.gather(cm, 1, idx)
        xs = xs * ms.unsqueeze(-1).to(xs.dtype)
        pad = (4 - (M % 4)) % 4
        if M + pad < 4:
            pad = 4 - M
        xt = xs.transpose(1, 2)
        if pad > 0:
            xt = F.pad(xt, (0, pad))
        e1 = self.enc1(xt)
        e2 = self.enc2(self.down1(e1))
        m = self.mid(self.down2(e2))
        u2 = F.interpolate(m, size=e2.shape[-1], mode='nearest')
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-1], mode='nearest')
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        if pad > 0:
            d1 = d1[:, :, :M]
        ys = d1.transpose(1, 2) * ms.unsqueeze(-1).to(d1.dtype)
        y = torch.gather(ys, 1, inv.unsqueeze(-1).expand(-1, -1, D))
        return x + self.dp(self.out(y))


class CrossOnlyBlock(nn.Module):
    def __init__(self, d: int, nh: int, d_cross_e: int, drop: float = 0.08):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.ca = BiasedMHA(d, nh, drop)
        self.cbias = nn.Sequential(nn.Linear(d_cross_e, 32), nn.GELU(), nn.Linear(32, nh))
        nn.init.zeros_(self.cbias[2].weight)
        nn.init.zeros_(self.cbias[2].bias)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(3 * d, d))
        self.dp = nn.Dropout(drop)

    def forward(
        self, c: torch.Tensor, mem: torch.Tensor, am_base: torch.Tensor, cross_edge: torch.Tensor
    ) -> torch.Tensor:
        eb = self.cbias(cross_edge).permute(0, 3, 1, 2)
        B, nh, M, _ = eb.shape
        zero_u = torch.zeros((B, nh, M, 1), device=eb.device, dtype=eb.dtype)
        c = c + self.dp(self.ca(self.n1(c), mem, am_base + torch.cat([zero_u, eb], dim=-1)))
        return c + self.dp(self.ff(self.n2(c)))


class ParetoConvUnion(nn.Module):
    def __init__(self, d: int = 384, heads: int = 8, drop: float = 0.08):
        super().__init__()
        self.d = d
        self.phys = PRISMPhysicsModule()

        self.item_c = nn.Sequential(nn.Linear(128 + 16 + 64, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.item_h = nn.Sequential(nn.Linear(128 + 16 + 64, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.user_t = nn.Sequential(nn.Linear(128 + 16, d), nn.GELU(), nn.Linear(d, d))

        self.ccat = nn.Embedding(54, d)
        self.hcat = nn.Embedding(54, d)
        self.et = nn.Embedding(11, d)
        self.es = nn.Embedding(31, d)
        self.hpos = nn.Embedding(257, d)
        self.hour = nn.Embedding(24, d)
        self.wday = nn.Embedding(7, d)
        self.noemb = nn.Parameter(torch.zeros(2, d))

        self.phys_in = PLR(PRISMPhysicsModule.D_PHYS, d, k=6, dout_per=4, sigma=0.25)
        self.union_norm = nn.LayerNorm(N_UNION_DIM)
        self.union_in = nn.Sequential(nn.Linear(N_UNION_DIM, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.in_h = nn.LayerNorm(d)
        self.in_c = nn.LayerNorm(d)

        self.gru = nn.GRU(d, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=drop)
        self.gproj = nn.Linear(d, d)
        self.enc_norm = nn.LayerNorm(d)

        self.cross = nn.ModuleList([CrossOnlyBlock(d, heads, PRISMPhysicsModule.D_CROSS_EDGE, drop) for _ in range(2)])
        self.mission = MissionSlotEM(d, n_slots=8, n_iters=3, drop=drop)
        self.dcn = nn.ModuleList([DCNLayer(d, rank=96, drop=drop) for _ in range(3)])
        self.smix = nn.ModuleList([SetMixBlock(d, drop=drop) for _ in range(2)])
        self.sink = nn.ModuleList(
            [SinkhornTournament(d, PRISMPhysicsModule.D_PAIR_EDGE, n_heads=4, n_iters=4, drop=drop) for _ in range(2)]
        )
        self.pre_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.unet1 = RankConvUNet1D(d, drop=drop)
        self.unet2 = RankConvUNet1D(d, drop=drop)

        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.aux_cat_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.pal = PAL(64)

        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
        self, b: Dict[str, torch.Tensor], return_aux: bool = True
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        cm, hm = b['cm'], b['hm']
        B, M = cm.shape
        H = hm.shape[1]
        ccat = b['ccat'].clamp(0, 53)
        hcat = b['hcat'].clamp(0, 53)
        het = b['het'].clamp(0, 10)
        hes = b['hes'].clamp(0, 30)

        p = self.phys(b)
        e_av_c = self.phys.E_avibe_64[ccat]
        e_av_h = self.phys.E_avibe_64[hcat]

        h_in = torch.cat([p['h_pure'] * SC, p['h_reg'] * 4.0, e_av_h * 4.0], dim=-1)
        pos_idx = torch.arange(H, device=cm.device).clamp(max=256)
        h = (
            self.item_h(h_in)
            + self.hcat(hcat)
            + self.et(het)
            + self.es(hes)
            + self.hpos(pos_idx)[None]
            + (~b['hok']).float().unsqueeze(-1) * self.noemb[0]
        )
        h = self.in_h(h)

        L_h = hm.sum(1).clamp_min(1).cpu()
        with torch.amp.autocast('cuda', enabled=False):
            pk = nn.utils.rnn.pack_padded_sequence(h.float(), L_h, batch_first=True, enforce_sorted=False)
            go, _ = self.gru(pk)
            go, _ = nn.utils.rnn.pad_packed_sequence(go, batch_first=True, total_length=H)
        h_enc = h + self.gproj(go.to(h.dtype))

        u_in = torch.cat([p['u_pure'] * SC, p['u_reg_pred'] * 4.0], dim=-1)
        u = self.user_t(u_in)
        t_msk = b['ts'] + 3 * 3600
        u = u + self.hour((t_msk // 3600) % 24) + self.wday((t_msk // 86400) % 7)

        mem = self.enc_norm(torch.cat([u.unsqueeze(1), h_enc], dim=1))
        mm = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=cm.device), hm], dim=1)

        c_in = torch.cat([p['c_pure'] * SC, p['c_reg'] * 4.0, e_av_c * 4.0], dim=-1)
        xu = self.union_norm(b['x_union'].float().clamp(-25.0, 25.0))
        c = (
            self.item_c(c_in)
            + self.ccat(ccat)
            + self.phys_in(p['cand_phys'])
            + self.union_in(xu)
            + (~b['cok']).float().unsqueeze(-1) * self.noemb[1]
        )
        c = self.in_c(c)

        am_cross = torch.zeros((B, 1, M, 1 + H), device=cm.device, dtype=c.dtype).masked_fill(
            ~mm[:, None, None, :], -1e4
        )
        for blk in self.cross:
            c = blk(c, mem, am_cross, p['cross_edge'])

        c, lse_bonus = self.mission(c, mem[:, 1:], cm, hm)

        c0 = c
        for dcn_blk in self.dcn:
            c = dcn_blk(c, c0)

        for sm_blk in self.smix:
            c = sm_blk(c, cm, p['w_sim'], p['w_cat'])

        for sk_blk in self.sink:
            c = sk_blk(c, cm, p['pair_edge'])

        pre_s = self.pre_head(c).squeeze(-1) + lse_bonus
        c = self.unet1(c, cm, pre_s)
        pre_s2 = self.pre_head(c).squeeze(-1) + lse_bonus
        c = self.unet2(c, cm, pre_s2)

        logits = self.head(c).squeeze(-1) + lse_bonus.to(c.dtype)
        if not return_aux:
            return logits, None
        aux = {
            'aux_cat': self.aux_cat_head(c).squeeze(-1),
            'pal': self.pal(b['pos'], cm),
        }
        return logits, aux


def run_unit_test(device: torch.device) -> None:
    log('Running ParetoConv-Union unit tests (forward, backward, finite, permutation invariance)...')
    model = ParetoConvUnion(d=384, heads=8).to(device)
    n_p = sum(p.numel() for p in model.parameters())
    B, M, H = 4, 32, 48
    b = {
        'ts': torch.full((B,), 1790000000, dtype=torch.long, device=device),
        'dom': torch.tensor([0.05, 0.9, 0.1, 0.8], device=device),
        'order_w': torch.ones(B, device=device),
        'cx': torch.randn(B, M, 128, device=device),
        'hx': torch.randn(B, H, 128, device=device),
        'ue': torch.randn(B, 128, device=device),
        'cok': torch.ones(B, M, dtype=torch.bool, device=device),
        'hok': torch.ones(B, H, dtype=torch.bool, device=device),
        'ccat': torch.randint(1, 54, (B, M), device=device),
        'hcat': torch.randint(1, 54, (B, H), device=device),
        'het': torch.randint(1, 11, (B, H), device=device),
        'hes': torch.randint(0, 31, (B, H), device=device),
        'cf': torch.rand(B, M, 5, device=device),
        'x_union': torch.randn(B, M, N_UNION_DIM, device=device, dtype=torch.float16),
        'tgt': (torch.rand(B, M, device=device) < 0.1).float(),
        'pos': torch.arange(M, device=device).unsqueeze(0).expand(B, M),
        'cm': torch.ones(B, M, dtype=torch.bool, device=device),
        'hm': torch.ones(B, H, dtype=torch.bool, device=device),
    }
    b['tgt'][:, 0] = 1.0
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        logits, aux = model(b, return_aux=True)
        loss = ranking_loss(logits, aux['aux_cat'], aux['pal'], b)
    loss.backward()
    assert torch.isfinite(logits).all(), 'Non-finite logits!'
    assert torch.isfinite(loss), 'Non-finite loss!'
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            s1, _ = model(b, return_aux=False)
        perm = torch.randperm(M, device=device)
        b2 = dict(b)
        for k in ('cx', 'cok', 'ccat', 'cf', 'x_union', 'pos', 'cm'):
            b2[k] = b[k][:, perm]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            s2, _ = model(b2, return_aux=False)
        diff = float((s1[:, perm] - s2).abs().max().item())
        assert diff < 8e-2, f'Permutation invariance violated: max_diff={diff}'
    log(f'ParetoConv-Union UNIT TEST PASSED! params={n_p / 1e6:.2f}M loss={loss.item():.4f} perm_diff={diff:.5f}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--d', type=int, default=384)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--seed', type=int, default=202)
    ap.add_argument('--out-dir', type=str, default='runs/prism_phase1/out/paretoconv')
    ap.add_argument('--unit-test', action='store_true')
    args = ap.parse_args()

    device = torch.device('cuda')
    if args.unit_test:
        run_unit_test(device)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_unit_test(device)
    torch.cuda.empty_cache()

    log('Loading 3 val horizons (fresh, k4, k7) for multi-horizon evaluation...')
    val_shards = {
        'fresh': UnionShard(STORE_ROOT / 'val', 'val', horizon='fresh', is_train=False),
        'k4': UnionShard(STORE_ROOT / 'val', 'val', horizon='k4', is_train=False),
        'k7': UnionShard(STORE_ROOT / 'val', 'val', horizon='k7', is_train=False),
    }

    train_dirs = sorted(
        (Path(p) for p in glob.glob(str(STORE_ROOT / 'train_*'))), key=lambda p: int(p.name.split('_')[1])
    )
    model = ParetoConvUnion(d=args.d, heads=args.heads, drop=0.08).to(device)
    ema = EMA(model, decay=0.999)
    n_params = sum(p.numel() for p in model.parameters())
    log(f'ParetoConv-Union initialized: d={args.d}, heads={args.heads}, params={n_params / 1e6:.2f}M')

    est_steps_per_ep = int(3_151_208 // args.bs)
    total_steps = args.epochs * est_steps_per_ep
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))

    def lr_lambda(step: int) -> float:
        warm = 1500
        if step < warm:
            return (step + 1) / warm
        prog = min(1.0, (step - warm) / max(1, total_steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    start_ep, start_sh_idx, global_step = 0, 0, 0
    best_k4k7 = -1.0
    history_log = []
    resume_p = out_dir / 'latest.pt'
    if resume_p.exists():
        ck = torch.load(resume_p, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        ema.shadow = ck['ema']
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        start_ep = ck['epoch']
        start_sh_idx = ck['next_shard_idx']
        global_step = ck['global_step']
        best_k4k7 = ck.get('best_k4k7', -1.0)
        history_log = ck.get('history', [])
        log(
            f'Resumed ParetoConv-Union from ep={start_ep} shard_idx={start_sh_idx} step={global_step} best_k4k7={best_k4k7:.5f}'
        )

    t0 = time.time()
    for ep in range(start_ep, args.epochs):
        rng = np.random.default_rng(args.seed + ep * 131)
        sh_order = rng.permutation(len(train_dirs))
        for si in range(start_sh_idx if ep == start_ep else 0, len(train_dirs)):
            sh_dir = train_dirs[int(sh_order[si])]
            t_sh = time.time()
            sh = UnionShard(sh_dir, 'train', horizon='train', is_train=True, seed=args.seed + ep * 1000 + si)
            model.train()
            loss_acc, n_b = 0.0, 0
            for b in sh.iter_batches(
                batch_size=args.bs,
                shuffle=True,
                hcap=192,
                mcap=256,
                seed=args.seed + ep * 10000 + si,
                fut_drop=0.35,
                cold_drop=0.35,
            ):
                bt = to_device(b, device)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    logits, aux = model(bt, return_aux=True)
                    loss = ranking_loss(logits, aux['aux_cat'], aux['pal'], bt, aux_cat_w=0.15)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                sched.step()
                ema.update(model)
                global_step += 1
                loss_acc += float(loss.item())
                n_b += 1

            del sh
            gc.collect()
            log(
                f'[ParetoConv] ep {ep + 1}/{args.epochs} shard {si + 1:2d}/16 ({sh_dir.name}) '
                f'step={global_step:,} loss={loss_acc / max(n_b, 1):.4f} lr={sched.get_last_lr()[0]:.2e} '
                f'sh_time={time.time() - t_sh:.1f}s tot={(time.time() - t0) / 60:.1f}m'
            )

            if (si + 1) % 4 == 0 or (si + 1) == len(train_dirs):
                bak = ema.apply_to(model)
                met, preds = eval_multi_horizon(model, val_shards, device)
                ema.restore(model, bak)
                met['step'] = global_step
                met['epoch'] = ep + 1
                met['shard'] = si + 1
                history_log.append(met)
                log(
                    f'  >>> VAL EMA [step {global_step:,}]: fresh={met["ndcg_fresh"]:.5f} '
                    f'k4={met["ndcg_k4"]:.5f} k7={met["ndcg_k7"]:.5f} mean_k4k7={met["ndcg_k4k7_mean"]:.5f}'
                )
                if met['ndcg_k4k7_mean'] > best_k4k7:
                    best_k4k7 = met['ndcg_k4k7_mean']
                    torch.save({'ema': ema.shadow, 'args': vars(args), 'best_metrics': met}, out_dir / 'best.pt')
                    for hk, pv in preds.items():
                        np.save(out_dir / f'val_{hk}.npy', pv)
                    (out_dir / 'progress.json').write_text(
                        json.dumps({'best_metrics': met, 'history': history_log}, indent=2)
                    )
                    log(f'  *** NEW BEST k4k7_mean={best_k4k7:.5f} saved! ***')
                    upload_p1_async(out_dir, 'paretoconv')

                next_ep, next_si = (ep + 1, 0) if (si + 1) == len(train_dirs) else (ep, si + 1)
                torch.save(
                    {
                        'model': model.state_dict(),
                        'ema': ema.shadow,
                        'opt': opt.state_dict(),
                        'sched': sched.state_dict(),
                        'epoch': next_ep,
                        'next_shard_idx': next_si,
                        'global_step': global_step,
                        'best_k4k7': best_k4k7,
                        'history': history_log,
                    },
                    resume_p,
                )
        start_sh_idx = 0

    log('Loading best ParetoConv-Union EMA weights for TEST inference...')
    best_ck = torch.load(out_dir / 'best.pt', map_location='cpu', weights_only=False)
    ema.shadow = best_ck['ema']
    ema.apply_to(model)
    test_sh = UnionShard(STORE_ROOT / 'test', 'test', horizon='test', is_train=False)
    test_pred = predict_shard(model, test_sh, device=device)
    np.save(out_dir / 'test.npy', test_pred)
    log(f'Saved test.npy: shape={test_pred.shape} finite={np.isfinite(test_pred).all()}')

    audit = {
        'model': 'ParetoConv-Union',
        'args': vars(args),
        'n_params': n_params,
        'best_metrics': best_ck['best_metrics'],
        'history': history_log,
        'total_minutes': round((time.time() - t0) / 60.0, 1),
    }
    (out_dir / 'audit.json').write_text(json.dumps(audit, indent=2))
    if resume_p.exists():
        resume_p.unlink()
    upload_p1(out_dir, 'paretoconv')
    log('ParetoConv-Union COMPLETE!')


if __name__ == '__main__':
    main()
