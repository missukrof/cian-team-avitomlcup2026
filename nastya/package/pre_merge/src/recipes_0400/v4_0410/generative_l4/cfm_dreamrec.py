from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from recipes_0400.v4_0410.generative_l4.rq4_tiger import novel_event_mask


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ConditionalFlowMatcher(nn.Module):
    """Causal History Encoder (128-d embeddings + type/src/pos) + AdaLN-style Velocity Network v(x_t, t | ctx)."""

    def __init__(self, emb_dim: int = 128, d_model: int = 256, n_heads: int = 4, n_layers: int = 3, max_len: int = 64):
        super().__init__()
        self.emb_dim = emb_dim
        self.d_model = d_model
        self.max_len = max_len

        self.in_proj = nn.Linear(emb_dim, d_model)
        self.typ_emb = nn.Embedding(16, d_model)
        self.src_emb = nn.Embedding(32, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.u_proj = nn.Linear(emb_dim, d_model)
        self.null_ctx = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.in_norm = nn.LayerNorm(d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_model)

        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(64), nn.Linear(64, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )
        self.x_proj = nn.Linear(emb_dim, d_model)
        self.vel_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model)
                )
                for _ in range(3)
            ]
        )
        self.vel_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, emb_dim))

    def encode_history(
        self,
        h_emb: torch.Tensor,
        typs: torch.Tensor,
        srcs: torch.Tensor,
        pad_mask: torch.Tensor,
        u_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """h_emb: [B, L, 128] unit vectors, pad_mask: [B, L] (True = PAD)."""
        B, L, _ = h_emb.shape
        pos = torch.arange(L, device=h_emb.device).unsqueeze(0)
        x = self.in_proj(h_emb) + self.typ_emb(typs.clamp(0, 15)) + self.src_emb(srcs.clamp(0, 31)) + self.pos_emb(pos)
        if u_emb is not None:
            x = x + 0.25 * self.u_proj(u_emb).unsqueeze(1)
        x = self.in_norm(x)
        causal_mask = torch.triu(torch.ones(L, L, device=h_emb.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        return self.out_norm(h)

    def predict_velocity(self, x_t: torch.Tensor, t: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """x_t: [..., 128], t: [...] in [0, 1], ctx: [..., D] -> velocity u_hat: [..., 128]."""
        orig_shape = x_t.shape[:-1]
        xf = x_t.reshape(-1, self.emb_dim)
        tf = t.reshape(-1)
        cf = ctx.reshape(-1, self.d_model)
        h = self.x_proj(xf) + self.time_emb(tf) + cf
        for blk in self.vel_blocks:
            h = h + blk(h)
        return self.vel_head(h).reshape(*orig_shape, self.emb_dim)

    @torch.no_grad()
    def sample_multimodal_ode(
        self,
        ctx: torch.Tensor,
        k_samples: int = 8,
        n_steps: int = 6,
        cfg_scale: float = 1.5,
        seed: int = 123,
    ) -> torch.Tensor:
        """Generate K multi-modal unit oracle vectors [B, K, 128] via Classifier-Free Guided Euler ODE."""
        B, D = ctx.shape
        device = ctx.device
        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((B, k_samples, self.emb_dim), generator=gen, device=device, dtype=torch.float32)
        ctx_k = ctx.unsqueeze(1).expand(B, k_samples, D)
        null_k = self.null_ctx.unsqueeze(0).expand(B, k_samples, D)
        dt = 1.0 / float(n_steps)
        for s in range(n_steps):
            t_val = torch.full((B, k_samples), (s + 0.5) * dt, device=device, dtype=torch.float32)
            v_c = self.predict_velocity(x, t_val, ctx_k)
            if cfg_scale != 1.0:
                v_u = self.predict_velocity(x, t_val, null_k)
                v = v_u + cfg_scale * (v_c - v_u)
            else:
                v = v_c
            x = x + dt * v
        return F.normalize(x, dim=-1, eps=1e-6)

    @torch.no_grad()
    def compute_cfg_llr(
        self,
        e_cand: torch.Tensor,
        ctx: torch.Tensor,
        t_levels: tuple[float, ...] = (0.20, 0.50, 0.80),
        n_antithetic_pairs: int = 2,
        seed: int = 777,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact Diffusion Bayes Factor (CFG-LLR) & conditional denoising error per t_level.

        Returns:
          llr: [N, len(t_levels)]  = ||v(x_t|null) - u||^2 - ||v(x_t|ctx) - u||^2  (higher = higher conditional density!)
          neg_mse: [N, len(t_levels)] = -||v(x_t|ctx) - u||^2
        """
        N = e_cand.shape[0]
        device = e_cand.device
        gen = torch.Generator(device=device).manual_seed(seed)
        null = self.null_ctx.expand_as(ctx)
        llrs = []
        nmses = []
        for t_scalar in t_levels:
            t_vec = torch.full((N,), t_scalar, device=device, dtype=torch.float32)
            acc_llr = torch.zeros(N, device=device, dtype=torch.float32)
            acc_nmse = torch.zeros(N, device=device, dtype=torch.float32)
            n_tot = 2 * n_antithetic_pairs
            for _ in range(n_antithetic_pairs):
                eps = torch.randn((N, self.emb_dim), generator=gen, device=device, dtype=torch.float32)
                for sign in (1.0, -1.0):
                    e_n = sign * eps

                    x_t = t_scalar * e_cand + (1.0 - t_scalar) * e_n
                    u_true = e_cand - e_n
                    v_c = self.predict_velocity(x_t, t_vec, ctx)
                    v_u = self.predict_velocity(x_t, t_vec, null)
                    err_c = ((v_c - u_true) ** 2).mean(dim=-1)
                    err_u = ((v_u - u_true) ** 2).mean(dim=-1)
                    acc_llr += err_u - err_c
                    acc_nmse += -err_c
            llrs.append(acc_llr / float(n_tot))
            nmses.append(acc_nmse / float(n_tot))
        return torch.stack(llrs, dim=-1), torch.stack(nmses, dim=-1)


def _open_emb_memmap(path: str) -> np.memmap:
    sz = os.path.getsize(path)
    return np.memmap(path, dtype=np.int8, mode='r', shape=(sz // 128, 128))


def _extract_cfm_file(
    fpath: str,
    E: np.memmap,
    max_len: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream one parquet file into (h_eidx, h_typ, h_src, pad, tgt_eidx, tgt_w) — tiny RAM (~30 MB)!"""
    df = pl.read_parquet(
        fpath,
        columns=['history__item_id__embedding_idx', 'history__event_type', 'history__event_source'],
    )
    max_e = E.shape[0]
    he_list = df['history__item_id__embedding_idx'].to_list()
    ht_list = df['history__event_type'].to_list()
    hs_list = df['history__event_source'].to_list()

    seqs_e, seqs_t, seqs_s, seqs_pad, tgt_e, tgt_w = [], [], [], [], [], []
    for he, ht, hs in zip(he_list, ht_list, hs_list):
        if not he or len(he) < 4:
            continue
        arr = np.asarray(he, dtype=np.int32)
        valid = (arr >= 0) & (arr < max_e)
        if valid.sum() < 4:
            continue
        idx_v = np.flatnonzero(valid)[: max_len + 1][::-1]
        e_chr = arr[idx_v]
        t_chr = np.asarray(ht, dtype=np.int32)[idx_v] if ht is not None else np.zeros(len(idx_v), dtype=np.int32)
        s_chr = np.asarray(hs, dtype=np.int32)[idx_v] if hs is not None else np.zeros(len(idx_v), dtype=np.int32)
        L = len(e_chr) - 1
        if L < 3:
            continue
        nov = novel_event_mask(e_chr)[1:]
        if not nov.any():
            continue

        e_in = np.zeros(max_len, dtype=np.int32)
        t_in = np.zeros(max_len, dtype=np.uint8)
        s_in = np.zeros(max_len, dtype=np.uint8)
        pad = np.ones(max_len, dtype=bool)
        e_tg = np.zeros(max_len, dtype=np.int32)
        w_tg = np.zeros(max_len, dtype=np.float32)

        e_in[:L] = e_chr[:-1]
        t_in[:L] = np.clip(t_chr[:-1], 0, 15).astype(np.uint8)
        s_in[:L] = np.clip(s_chr[:-1], 0, 31).astype(np.uint8)
        pad[:L] = False
        e_tg[:L] = e_chr[1:]
        is_fc = (t_chr[1:] == 1) & (s_chr[1:] == 1)
        w_tg[:L] = np.where(nov, np.where(is_fc, 1.0, 0.35), 0.0).astype(np.float32)

        seqs_e.append(e_in)
        seqs_t.append(t_in)
        seqs_s.append(s_in)
        seqs_pad.append(pad)
        tgt_e.append(e_tg)
        tgt_w.append(w_tg)

    if not seqs_e:
        return (
            np.zeros((0, max_len), np.int32),
            np.zeros((0, max_len), np.uint8),
            np.zeros((0, max_len), np.uint8),
            np.ones((0, max_len), bool),
            np.zeros((0, max_len), np.int32),
            np.zeros((0, max_len), np.float32),
        )
    return np.stack(seqs_e), np.stack(seqs_t), np.stack(seqs_s), np.stack(seqs_pad), np.stack(tgt_e), np.stack(tgt_w)


@torch.no_grad()
def score_split_cfm(
    model: ConditionalFlowMatcher,
    comp_dir: str,
    split: str,
    E: np.memmap,
    device: torch.device,
    max_len: int = 64,
) -> pl.DataFrame:
    model.eval()
    files = sorted(glob.glob(f'{comp_dir}/{split}/impressions/*.parquet'))
    cols = [
        'feed_id',
        'item_id',
        'item_id__embedding_idx',
        'history__item_id__embedding_idx',
        'history__event_type',
        'history__event_source',
    ]
    df_f = pl.scan_parquet(files).select(cols).collect().sort('feed_id')
    nf = len(df_f)
    max_e = E.shape[0]

    he_list = df_f['history__item_id__embedding_idx'].to_list()
    ht_list = df_f['history__event_type'].to_list()
    hs_list = df_f['history__event_source'].to_list()

    h_last = np.zeros((nf, model.d_model), dtype=np.float32)
    ode_samples = np.zeros((nf, 8, model.emb_dim), dtype=np.float32)
    B = 256
    for a in range(0, nf, B):
        b = min(nf, a + B)
        bs = b - a
        e_in = np.zeros((bs, max_len), dtype=np.int32)
        t_in = np.zeros((bs, max_len), dtype=np.int64)
        s_in = np.zeros((bs, max_len), dtype=np.int64)
        pad = np.ones((bs, max_len), dtype=bool)
        last_pos = np.zeros(bs, dtype=np.int64)
        for i in range(bs):
            he = he_list[a + i]
            if not he:
                continue
            arr = np.asarray(he, dtype=np.int32)
            valid = (arr >= 0) & (arr < max_e)
            if not valid.any():
                continue
            idx_v = np.flatnonzero(valid)[:max_len][::-1]
            L = len(idx_v)
            e_in[i, :L] = arr[idx_v]
            if ht_list[a + i] is not None:
                t_in[i, :L] = np.clip(np.asarray(ht_list[a + i], dtype=np.int64)[idx_v], 0, 15)
            if hs_list[a + i] is not None:
                s_in[i, :L] = np.clip(np.asarray(hs_list[a + i], dtype=np.int64)[idx_v], 0, 31)
            pad[i, :L] = False
            last_pos[i] = L - 1

        all_pad = pad.all(axis=1)
        pad[all_pad, 0] = False
        emb_np = E[e_in].astype(np.float32)
        emb_t = F.normalize(torch.from_numpy(emb_np).to(device), dim=-1, eps=1e-6)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            h_seq = model.encode_history(
                emb_t,
                torch.from_numpy(t_in).to(device),
                torch.from_numpy(s_in).to(device),
                torch.from_numpy(pad).to(device),
            )
            hl = h_seq[torch.arange(bs, device=device), torch.from_numpy(last_pos).to(device)]
            if all_pad.any():
                hl[torch.from_numpy(all_pad).to(device)] = model.null_ctx.to(hl.dtype)
        hl_f = hl.float()
        h_last[a:b] = hl_f.cpu().numpy()

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            samp = model.sample_multimodal_ode(hl_f, k_samples=8, n_steps=6, cfg_scale=1.5, seed=123 + a)
        ode_samples[a:b] = samp.float().cpu().numpy()

    lens = df_f['item_id'].list.len().to_numpy().astype(np.int64)
    coff = np.zeros(nf + 1, dtype=np.int64)
    np.cumsum(lens, out=coff[1:])
    flat = df_f.drop(['history__item_id__embedding_idx', 'history__event_type', 'history__event_source']).explode(
        ['item_id', 'item_id__embedding_idx']
    )
    n_rows = len(flat)
    c_eidx = flat['item_id__embedding_idx'].to_numpy().astype(np.int64)
    valid_c = (c_eidx >= 0) & (c_eidx < max_e)
    safe_eidx = np.where(valid_c, c_eidx, 0)
    feed_idx_row = np.repeat(np.arange(nf, dtype=np.int64), lens)

    llr_all = np.zeros((n_rows, 3), dtype=np.float32)
    nmse_all = np.zeros((n_rows, 3), dtype=np.float32)
    ode_max = np.zeros(n_rows, dtype=np.float32)
    ode_lse = np.zeros(n_rows, dtype=np.float32)
    ode_mean = np.zeros(n_rows, dtype=np.float32)
    ode_std = np.zeros(n_rows, dtype=np.float32)

    RB = 16384
    for a in range(0, n_rows, RB):
        b = min(n_rows, a + RB)
        ec = F.normalize(torch.from_numpy(E[safe_eidx[a:b]].astype(np.float32)).to(device), dim=-1, eps=1e-6)
        ctx_b = torch.from_numpy(h_last[feed_idx_row[a:b]]).to(device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            llr_b, nmse_b = model.compute_cfg_llr(
                ec, ctx_b, t_levels=(0.20, 0.50, 0.80), n_antithetic_pairs=2, seed=777
            )
        llr_all[a:b] = llr_b.float().cpu().numpy()
        nmse_all[a:b] = nmse_b.float().cpu().numpy()

        ec_np = ec.cpu().numpy()
        samp_b = ode_samples[feed_idx_row[a:b]]
        cos8 = np.einsum('nd,nkd->nk', ec_np, samp_b)
        ode_max[a:b] = cos8.max(axis=1)
        ode_mean[a:b] = cos8.mean(axis=1)
        ode_std[a:b] = cos8.std(axis=1)
        m = cos8.max(axis=1, keepdims=True)
        ode_lse[a:b] = (m[:, 0] + np.log(np.exp(5.0 * (cos8 - m)).mean(axis=1)) / 5.0).astype(np.float32)

    llr_all[~valid_c] = 0.0
    nmse_all[~valid_c] = 0.0
    ode_max[~valid_c] = 0.0
    ode_lse[~valid_c] = 0.0
    ode_mean[~valid_c] = 0.0
    ode_std[~valid_c] = 0.0

    llr_sum = llr_all.sum(axis=1)

    def _zfeed(v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v, dtype=np.float32)
        for fi in range(nf):
            aa, bb = int(coff[fi]), int(coff[fi + 1])
            s = v[aa:bb]
            sd = float(s.std())
            out[aa:bb] = (s - float(s.mean())) / (sd if sd > 1e-6 else 1.0)
        return out

    return pl.DataFrame(
        {
            'feed_id': flat['feed_id'],
            'item_id': flat['item_id'],
            'cfm_llr_t20': llr_all[:, 0],
            'cfm_llr_t50': llr_all[:, 1],
            'cfm_llr_t80': llr_all[:, 2],
            'cfm_llr_sum': llr_sum,
            'cfm_llr_sum_z': _zfeed(llr_sum),
            'cfm_nmse_t50': nmse_all[:, 1],
            'cfm_ode_max': ode_max,
            'cfm_ode_lse': ode_lse,
            'cfm_ode_mean': ode_mean,
            'cfm_ode_std': ode_std,
            'cfm_ode_max_z': _zfeed(ode_max),
            'cfm_ode_lse_z': _zfeed(ode_lse),
        }
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--d-model', type=int, default=256)
    ap.add_argument('--n-layers', type=int, default=3)
    ap.add_argument('--train-files-n', type=int, default=160)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1.0e-3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp = args.data

    E_maps = {sp: _open_emb_memmap(f'{comp}/{sp}/item_embeddings/data.memmap') for sp in ('train', 'val', 'test')}
    model = ConditionalFlowMatcher(emb_dim=128, d_model=args.d_model, n_heads=4, n_layers=args.n_layers, max_len=64).to(
        device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    tr_pick = sorted(glob.glob(f'{comp}/train/impressions/*.parquet'))[-args.train_files_n :]
    va_files = sorted(glob.glob(f'{comp}/val/impressions/*.parquet'))
    te_files = sorted(glob.glob(f'{comp}/test/impressions/*.parquet'))
    file_plan = [(f, 'train') for f in tr_pick] + [(f, 'val') for f in va_files] + [(f, 'test') for f in te_files]
    total_steps_est = max(1, args.epochs * len(file_plan) * 20)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps_est, eta_min=args.lr * 0.05)

    print(f'[CFM] Training Rectified Flow (CFG p=0.15) on {len(file_plan)} files x {args.epochs} epochs...', flush=True)
    gstep = 0
    rng = np.random.default_rng(args.seed)
    for ep in range(args.epochs):
        order = rng.permutation(len(file_plan))
        ep_loss = 0.0
        ep_n = 0
        for fi_i, idx in enumerate(order):
            fpath, sp = file_plan[idx]
            E = E_maps[sp]
            se, st, ss, spad, te, tw = _extract_cfm_file(fpath, E, max_len=64)
            n_seq = len(se)
            if n_seq == 0:
                continue
            perm = rng.permutation(n_seq)
            model.train()
            for a in range(0, n_seq, args.batch_size):
                sel = perm[a : a + args.batch_size]
                h_emb = F.normalize(
                    torch.from_numpy(E[se[sel]].astype(np.float32)).to(device, non_blocking=True), dim=-1, eps=1e-6
                )
                t_emb = F.normalize(
                    torch.from_numpy(E[te[sel]].astype(np.float32)).to(device, non_blocking=True), dim=-1, eps=1e-6
                )
                t_b = torch.from_numpy(st[sel].astype(np.int64)).to(device, non_blocking=True)
                s_b = torch.from_numpy(ss[sel].astype(np.int64)).to(device, non_blocking=True)
                p_b = torch.from_numpy(spad[sel]).to(device, non_blocking=True)
                w_b = torch.from_numpy(tw[sel]).to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    h = model.encode_history(h_emb, t_b, s_b, p_b)

                    pos_mask = w_b > 0
                    if not pos_mask.any():
                        continue
                    ctx_act = h[pos_mask]
                    x1 = t_emb[pos_mask]
                    w_act = w_b[pos_mask]

                    drop_m = torch.rand(ctx_act.shape[0], 1, device=device) < 0.15
                    ctx_act = torch.where(drop_m, model.null_ctx.expand_as(ctx_act), ctx_act)

                    t_flow = torch.rand(ctx_act.shape[0], device=device)
                    x0 = torch.randn_like(x1)
                    xt = t_flow.unsqueeze(-1) * x1 + (1.0 - t_flow.unsqueeze(-1)) * x0
                    u_true = x1 - x0
                    v_pred = model.predict_velocity(xt, t_flow, ctx_act)
                    mse = ((v_pred - u_true) ** 2).mean(dim=-1)
                    loss = (mse * w_act).sum() / w_act.sum().clamp(min=1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if gstep < total_steps_est:
                    sched.step()
                gstep += 1
                ep_loss += float(loss.item())
                ep_n += 1
            if (fi_i + 1) % 64 == 0 or (fi_i + 1) == len(order):
                print(
                    f'  [CFM ep {ep + 1}/{args.epochs}] file {fi_i + 1}/{len(order)} step={gstep} avg_mse={ep_loss / max(1, ep_n):.5f} [{time.time() - t0:.1f}s]',
                    flush=True,
                )
        torch.save(model.state_dict(), out_dir / 'cfm_dreamrec_model.pt')

    print('[CFM] Scoring val & test candidates (CFG-LLR + K=8 Multi-Modal ODE)...', flush=True)
    va_out = score_split_cfm(model, comp, 'val', E_maps['val'], device)
    te_out = score_split_cfm(model, comp, 'test', E_maps['test'], device)
    va_out.write_parquet(out_dir / 'cfm_dreamrec_feats_val.parquet')
    te_out.write_parquet(out_dir / 'cfm_dreamrec_feats_test.parquet')

    meta = {
        'd_model': args.d_model,
        'n_layers': args.n_layers,
        'train_files_n': args.train_files_n,
        'epochs': args.epochs,
        'steps': gstep,
        'val_rows': len(va_out),
        'test_rows': len(te_out),
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (out_dir / 'cfm_dreamrec_meta.json').write_text(json.dumps(meta, indent=2))
    print(f'[CFM] ALL DONE in {time.time() - t0:.1f}s! {json.dumps(meta)}', flush=True)


if __name__ == '__main__':
    main()
