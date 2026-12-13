from __future__ import annotations

import argparse
import gc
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


@torch.no_grad()
def fit_rq4_gpu(
    X_unit: torch.Tensor,
    n_levels: int = 4,
    codebook_size: int = 64,
    n_iters: int = 25,
    seed: int = 42,
) -> list[torch.Tensor]:
    """Fit 4-level Residual Quantization on GPU (unit-norm input X_unit: [N, 128])."""
    device = X_unit.device
    gen = torch.Generator(device=device).manual_seed(seed)
    residual = X_unit.float().clone()
    codebooks: list[torch.Tensor] = []
    N, D = residual.shape

    for lvl in range(n_levels):
        perm = torch.randperm(N, generator=gen, device=device)[:codebook_size]
        C = residual[perm].clone()
        for _ in range(n_iters):
            c_sq = (C * C).sum(dim=1)

            new_C = torch.zeros_like(C)
            counts = torch.zeros(codebook_size, device=device, dtype=torch.float32)
            for a in range(0, N, 65536):
                rb = residual[a : a + 65536]
                dists = c_sq.unsqueeze(0) - 2.0 * (rb @ C.T)
                idx = dists.argmin(dim=1)
                new_C.index_add_(0, idx, rb)
                counts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
            alive = counts > 0
            if alive.any():
                C[alive] = new_C[alive] / counts[alive].unsqueeze(1)
            dead = ~alive
            if dead.any():
                r_idx = torch.randint(0, N, (int(dead.sum()),), generator=gen, device=device)
                C[dead] = residual[r_idx]

        c_sq = (C * C).sum(dim=1)
        for a in range(0, N, 65536):
            rb = residual[a : a + 65536]
            idx = (c_sq.unsqueeze(0) - 2.0 * (rb @ C.T)).argmin(dim=1)
            residual[a : a + 65536] = rb - C[idx]
        rem_energy = float((residual * residual).sum(dim=1).mean().item())
        print(f'  [RQ4] level {lvl + 1}/{n_levels}: K={codebook_size}, residual_energy={rem_energy:.4f}', flush=True)
        codebooks.append(C.cpu())
    return codebooks


@torch.no_grad()
def encode_memmap_rq4(
    emb_path: str,
    codebooks: list[torch.Tensor],
    device: torch.device,
    chunk: int = 131072,
) -> np.ndarray:
    """Encode an int8 (N, 128) memmap into uint8 (N, 4) Semantic IDs."""
    sz = os.path.getsize(emb_path)
    N = sz // 128
    E = np.memmap(emb_path, dtype=np.int8, mode='r', shape=(N, 128))
    L = len(codebooks)
    codes = np.empty((N, L), dtype=np.uint8)
    cb_dev = [c.to(device) for c in codebooks]
    cb_sq = [(c * c).sum(dim=1) for c in cb_dev]

    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        r = torch.from_numpy(np.asarray(E[a:b], dtype=np.float32)).to(device)
        r = F.normalize(r, dim=-1, eps=1e-6)
        for lvl in range(L):
            idx = (cb_sq[lvl].unsqueeze(0) - 2.0 * (r @ cb_dev[lvl].T)).argmin(dim=1)
            codes[a:b, lvl] = idx.cpu().numpy().astype(np.uint8)
            r = r - cb_dev[lvl][idx]
    return codes


def novel_event_mask(eidxs: np.ndarray) -> np.ndarray:
    """Return boolean mask: True iff event at position t has NOT appeared in earlier positions < t (chronological)."""
    seen: set[int] = set()
    m = np.zeros(len(eidxs), dtype=bool)
    for i, x in enumerate(eidxs):
        xi = int(x)
        if xi >= 0 and xi not in seen:
            seen.add(xi)
            m[i] = True
    return m


class TigerRQ4Model(nn.Module):
    """Causal history encoder + 4-level autoregressive Semantic-ID conditional decoder.

    Input sequence (chronological, oldest -> newest, length <= L_hist):
      Each event has 4 RQ codes (c1, c2, c3, c4) in [0..K-1], event_type [0..15], event_source [0..31].
    At each causal step t, hidden state h_t predicts the NEXT event's 4 codes autoregressively:
      z1 = Head1(h_t)                    -> P(c1 | h_t)
      z2 = Head2(h_t + E1(c1))           -> P(c2 | c1, h_t)
      z3 = Head3(h_t + E1(c1) + E2(c2))  -> P(c3 | c1:2, h_t)
      z4 = Head4(h_t + E1(c1)+E2+E3)     -> P(c4 | c1:3, h_t)
    Also maintains a learned unconditional prior p_prior(c_k | c_<k) (trained jointly with p_drop=0.15)
    for exact Hierarchical PMI = log P(c_k | c_<k, h_t) - log P(c_k | c_<k, null)!
    """

    def __init__(self, k_code: int = 64, d_model: int = 256, n_heads: int = 4, n_layers: int = 4, max_len: int = 64):
        super().__init__()
        self.k_code = k_code
        self.d_model = d_model
        self.max_len = max_len

        self.code_embs = nn.ModuleList([nn.Embedding(k_code + 1, d_model, padding_idx=k_code) for _ in range(4)])
        self.typ_emb = nn.Embedding(16, d_model)
        self.src_emb = nn.Embedding(32, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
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

        self.dec_embs = nn.ModuleList([nn.Embedding(k_code, d_model) for _ in range(3)])
        self.dec_mlps = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model), nn.Linear(d_model, k_code))
                for _ in range(4)
            ]
        )

    def encode_history(
        self, codes: torch.Tensor, typs: torch.Tensor, srcs: torch.Tensor, pad_mask: torch.Tensor
    ) -> torch.Tensor:
        """codes: [B, L, 4], typs: [B, L], srcs: [B, L], pad_mask: [B, L] (True = PAD)."""
        B, L, _ = codes.shape
        x = (
            self.code_embs[0](codes[:, :, 0])
            + self.code_embs[1](codes[:, :, 1])
            + self.code_embs[2](codes[:, :, 2])
            + self.code_embs[3](codes[:, :, 3])
            + self.typ_emb(typs.clamp(0, 15))
            + self.src_emb(srcs.clamp(0, 31))
        )
        pos = torch.arange(L, device=codes.device).unsqueeze(0)
        x = self.in_norm(x + self.pos_emb(pos))
        causal_mask = torch.triu(torch.ones(L, L, device=codes.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        return self.out_norm(h)

    def decode_logprobs(self, ctx: torch.Tensor, target_codes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Compute exact teacher-forced log-probs at all 4 levels.
        ctx: [..., D], target_codes: [..., 4] in [0..k_code-1].
        Returns tuple of 4 tensors each of shape [...] containing log P(c_k | c_<k, ctx).
        """
        c0 = target_codes[..., 0]
        c1 = target_codes[..., 1]
        c2 = target_codes[..., 2]
        c3 = target_codes[..., 3]

        l0 = F.log_softmax(self.dec_mlps[0](ctx), dim=-1)
        s1 = ctx + self.dec_embs[0](c0)
        l1 = F.log_softmax(self.dec_mlps[1](s1), dim=-1)
        s2 = s1 + self.dec_embs[1](c1)
        l2 = F.log_softmax(self.dec_mlps[2](s2), dim=-1)
        s3 = s2 + self.dec_embs[2](c2)
        l3 = F.log_softmax(self.dec_mlps[3](s3), dim=-1)

        lp0 = l0.gather(-1, c0.unsqueeze(-1)).squeeze(-1)
        lp1 = l1.gather(-1, c1.unsqueeze(-1)).squeeze(-1)
        lp2 = l2.gather(-1, c2.unsqueeze(-1)).squeeze(-1)
        lp3 = l3.gather(-1, c3.unsqueeze(-1)).squeeze(-1)
        return lp0, lp1, lp2, lp3

    def compute_pmi(self, ctx: torch.Tensor, cand_codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logp_4: [..., 4], pmi_4: [..., 4]) where pmi = log P(c|ctx) - log P(c|null_ctx)."""
        lp_c = torch.stack(self.decode_logprobs(ctx, cand_codes), dim=-1)
        null = self.null_ctx.expand_as(ctx)
        lp_0 = torch.stack(self.decode_logprobs(null, cand_codes), dim=-1)
        return lp_c, lp_c - lp_0


def _extract_batch_from_parquet(
    fpath: str,
    codes_map: np.ndarray,
    max_len: int = 64,
    k_code: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read one parquet file into compact padded arrays for fast GPU training (< 200 MB per file!)."""
    df = pl.read_parquet(
        fpath,
        columns=['history__item_id__embedding_idx', 'history__event_type', 'history__event_source'],
    )
    max_e = len(codes_map)
    he_list = df['history__item_id__embedding_idx'].to_list()
    ht_list = df['history__event_type'].to_list()
    hs_list = df['history__event_source'].to_list()

    seqs_c, seqs_t, seqs_s, seqs_pad, tgt_c, tgt_w = [], [], [], [], [], []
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

        c_in = np.full((max_len, 4), k_code, dtype=np.uint8)
        t_in = np.zeros(max_len, dtype=np.uint8)
        s_in = np.zeros(max_len, dtype=np.uint8)
        pad = np.ones(max_len, dtype=bool)
        c_tg = np.zeros((max_len, 4), dtype=np.uint8)
        w_tg = np.zeros(max_len, dtype=np.float32)

        c_in[:L] = codes_map[e_chr[:-1]]
        t_in[:L] = np.clip(t_chr[:-1], 0, 15).astype(np.uint8)
        s_in[:L] = np.clip(s_chr[:-1], 0, 31).astype(np.uint8)
        pad[:L] = False
        c_tg[:L] = codes_map[e_chr[1:]]

        is_fc = (t_chr[1:] == 1) & (s_chr[1:] == 1)
        w_tg[:L] = np.where(nov, np.where(is_fc, 1.0, 0.35), 0.0).astype(np.float32)

        seqs_c.append(c_in)
        seqs_t.append(t_in)
        seqs_s.append(s_in)
        seqs_pad.append(pad)
        tgt_c.append(c_tg)
        tgt_w.append(w_tg)

    if not seqs_c:
        return (
            np.zeros((0, max_len, 4), np.uint8),
            np.zeros((0, max_len), np.uint8),
            np.zeros((0, max_len), np.uint8),
            np.ones((0, max_len), bool),
            np.zeros((0, max_len, 4), np.uint8),
            np.zeros((0, max_len), np.float32),
        )
    return (
        np.stack(seqs_c),
        np.stack(seqs_t),
        np.stack(seqs_s),
        np.stack(seqs_pad),
        np.stack(tgt_c),
        np.stack(tgt_w),
    )


@torch.no_grad()
def score_split_tiger(
    model: TigerRQ4Model,
    comp_dir: str,
    split: str,
    codes_map: np.ndarray,
    device: torch.device,
    max_len: int = 64,
    k_code: int = 64,
) -> pl.DataFrame:
    model.eval()
    files = sorted(glob.glob(f'{comp_dir}/{split}/impressions/*.parquet'))
    cols = [
        'feed_id',
        'item_id',
        'item_id__embedding_idx',
        'category_id',
        'history__item_id__embedding_idx',
        'history__event_type',
        'history__event_source',
    ]
    df_f = pl.scan_parquet(files).select(cols).collect().sort('feed_id')
    nf = len(df_f)
    max_e = len(codes_map)

    he_list = df_f['history__item_id__embedding_idx'].to_list()
    ht_list = df_f['history__event_type'].to_list()
    hs_list = df_f['history__event_source'].to_list()

    h_last = np.zeros((nf, model.d_model), dtype=np.float32)
    has_h = np.zeros(nf, dtype=bool)
    B = 256
    for a in range(0, nf, B):
        b = min(nf, a + B)
        bs = b - a
        c_in = np.full((bs, max_len, 4), k_code, dtype=np.int64)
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
            c_in[i, :L] = codes_map[arr[idx_v]]
            if ht_list[a + i] is not None:
                t_in[i, :L] = np.clip(np.asarray(ht_list[a + i], dtype=np.int64)[idx_v], 0, 15)
            if hs_list[a + i] is not None:
                s_in[i, :L] = np.clip(np.asarray(hs_list[a + i], dtype=np.int64)[idx_v], 0, 31)
            pad[i, :L] = False
            last_pos[i] = L - 1
            has_h[a + i] = True

        all_pad = pad.all(axis=1)
        pad[all_pad, 0] = False
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            h_seq = model.encode_history(
                torch.from_numpy(c_in).to(device),
                torch.from_numpy(t_in).to(device),
                torch.from_numpy(s_in).to(device),
                torch.from_numpy(pad).to(device),
            )
            idx_t = torch.from_numpy(last_pos).to(device)
            hl = h_seq[torch.arange(bs, device=device), idx_t]

            if all_pad.any():
                hl[torch.from_numpy(all_pad).to(device)] = model.null_ctx.to(hl.dtype)
        h_last[a:b] = hl.float().cpu().numpy()

    lens = df_f['item_id'].list.len().to_numpy().astype(np.int64)
    coff = np.zeros(nf + 1, dtype=np.int64)
    np.cumsum(lens, out=coff[1:])
    flat = df_f.drop(['history__item_id__embedding_idx', 'history__event_type', 'history__event_source']).explode(
        ['item_id', 'item_id__embedding_idx', 'category_id']
    )
    n_rows = len(flat)
    c_eidx = flat['item_id__embedding_idx'].to_numpy().astype(np.int64)
    valid_c = (c_eidx >= 0) & (c_eidx < max_e)
    c_codes = np.zeros((n_rows, 4), dtype=np.int64)
    c_codes[valid_c] = codes_map[c_eidx[valid_c]]
    feed_idx_row = np.repeat(np.arange(nf, dtype=np.int64), lens)

    lp_all = np.zeros((n_rows, 4), dtype=np.float32)
    pmi_all = np.zeros((n_rows, 4), dtype=np.float32)

    RB = 32768
    for a in range(0, n_rows, RB):
        b = min(n_rows, a + RB)
        ctx_b = torch.from_numpy(h_last[feed_idx_row[a:b]]).to(device)
        cc_b = torch.from_numpy(c_codes[a:b]).to(device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            lp_b, pmi_b = model.compute_pmi(ctx_b, cc_b)
        lp_all[a:b] = lp_b.float().cpu().numpy()
        pmi_all[a:b] = pmi_b.float().cpu().numpy()

    lp_all[~valid_c] = 0.0
    pmi_all[~valid_c] = 0.0

    lp_sum = lp_all.sum(axis=1)
    pmi_sum = pmi_all.sum(axis=1)
    pmi_12 = pmi_all[:, 0] + pmi_all[:, 1]
    pmi_34 = pmi_all[:, 2] + pmi_all[:, 3]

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
            'rq4_c1': c_codes[:, 0].astype(np.int16),
            'rq4_c2': c_codes[:, 1].astype(np.int16),
            'tiger_lp1': lp_all[:, 0],
            'tiger_lp2': lp_all[:, 1],
            'tiger_lp3': lp_all[:, 2],
            'tiger_lp4': lp_all[:, 3],
            'tiger_lp_sum': lp_sum,
            'tiger_pmi1': pmi_all[:, 0],
            'tiger_pmi2': pmi_all[:, 1],
            'tiger_pmi3': pmi_all[:, 2],
            'tiger_pmi4': pmi_all[:, 3],
            'tiger_pmi_sum': pmi_sum,
            'tiger_pmi_12': pmi_12,
            'tiger_pmi_34': pmi_34,
            'tiger_lp_sum_z': _zfeed(lp_sum),
            'tiger_pmi_sum_z': _zfeed(pmi_sum),
            'tiger_pmi_34_z': _zfeed(pmi_34),
        }
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--d-model', type=int, default=256)
    ap.add_argument('--n-layers', type=int, default=4)
    ap.add_argument('--n-heads', type=int, default=4)
    ap.add_argument(
        '--train-files-n', type=int, default=192, help='Number of train parquet files to stream (192 ~ 1.18M feeds)'
    )
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1.2e-3)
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

    cb_path = out_dir / 'rq4_codebooks.pt'
    if cb_path.exists():
        codebooks = torch.load(cb_path, map_location='cpu', weights_only=True)
        print(f'[TIGER] Loaded cached RQ-4 codebooks from {cb_path}', flush=True)
    else:
        print('[TIGER] Step 1: Fitting 4-level RQ (64x64x64x64) on 400k unit embeddings...', flush=True)
        rng = np.random.default_rng(args.seed)
        samp = []
        for sp, ns in (('train', 200000), ('val', 100000), ('test', 100000)):
            p = f'{comp}/{sp}/item_embeddings/data.memmap'
            N = os.path.getsize(p) // 128
            E = np.memmap(p, dtype=np.int8, mode='r', shape=(N, 128))
            idx = rng.choice(N, size=min(ns, N), replace=False)
            X = torch.from_numpy(np.asarray(E[idx], dtype=np.float32))
            samp.append(F.normalize(X, dim=-1, eps=1e-6))
        X_all = torch.cat(samp, dim=0).to(device)
        codebooks = fit_rq4_gpu(X_all, n_levels=4, codebook_size=64, n_iters=25, seed=args.seed)
        torch.save(codebooks, cb_path)
        del X_all, samp
        torch.cuda.empty_cache()

    codes_maps = {}
    for sp in ('train', 'val', 'test'):
        cp = out_dir / f'rq4_codes_{sp}.npy'
        if cp.exists():
            codes_maps[sp] = np.load(cp)
        else:
            print(f'[TIGER] Encoding {sp} embeddings to RQ-4 Semantic IDs...', flush=True)
            cm = encode_memmap_rq4(f'{comp}/{sp}/item_embeddings/data.memmap', codebooks, device)
            np.save(cp, cm)
            codes_maps[sp] = cm
        print(f'  {sp}: {codes_maps[sp].shape} [{time.time() - t0:.1f}s]', flush=True)

    model = TigerRQ4Model(k_code=64, d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers, max_len=64).to(
        device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    tr_all = sorted(glob.glob(f'{comp}/train/impressions/*.parquet'))

    tr_pick = tr_all[-args.train_files_n :]
    va_files = sorted(glob.glob(f'{comp}/val/impressions/*.parquet'))
    te_files = sorted(glob.glob(f'{comp}/test/impressions/*.parquet'))
    file_plan = [(f, 'train') for f in tr_pick] + [(f, 'val') for f in va_files] + [(f, 'test') for f in te_files]
    total_steps_est = max(1, args.epochs * len(file_plan) * 20)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps_est, eta_min=args.lr * 0.05)

    print(
        f'[TIGER] Step 3: Training on {len(file_plan)} files x {args.epochs} epochs (d={args.d_model}, L={args.n_layers})...',
        flush=True,
    )
    gstep = 0
    rng = np.random.default_rng(args.seed)
    for ep in range(args.epochs):
        order = rng.permutation(len(file_plan))
        ep_loss = 0.0
        ep_n = 0
        for fi_i, idx in enumerate(order):
            fpath, sp = file_plan[idx]
            sc, st, ss, spad, tc, tw = _extract_batch_from_parquet(fpath, codes_maps[sp], max_len=64, k_code=64)
            n_seq = len(sc)
            if n_seq == 0:
                continue
            perm = rng.permutation(n_seq)
            model.train()
            for a in range(0, n_seq, args.batch_size):
                sel = perm[a : a + args.batch_size]
                c_b = torch.from_numpy(sc[sel].astype(np.int64)).to(device, non_blocking=True)
                t_b = torch.from_numpy(st[sel].astype(np.int64)).to(device, non_blocking=True)
                s_b = torch.from_numpy(ss[sel].astype(np.int64)).to(device, non_blocking=True)
                p_b = torch.from_numpy(spad[sel]).to(device, non_blocking=True)
                tc_b = torch.from_numpy(tc[sel].astype(np.int64)).to(device, non_blocking=True)
                tw_b = torch.from_numpy(tw[sel]).to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    h = model.encode_history(c_b, t_b, s_b, p_b)

                    drop_m = torch.rand(h.shape[0], 1, 1, device=device) < 0.15
                    ctx = torch.where(drop_m, model.null_ctx.unsqueeze(1).expand_as(h), h)
                    lp0, lp1, lp2, lp3 = model.decode_logprobs(ctx, tc_b)

                    nll = -(lp0 + lp1 + lp2 + lp3)
                    denom = tw_b.sum().clamp(min=1.0)
                    loss = (nll * tw_b).sum() / denom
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
                    f'  [TIGER ep {ep + 1}/{args.epochs}] file {fi_i + 1}/{len(order)} step={gstep} '
                    f'avg_nll={ep_loss / max(1, ep_n):.4f} (random={4 * math.log(64):.2f}) [{time.time() - t0:.1f}s]',
                    flush=True,
                )
        torch.save(model.state_dict(), out_dir / 'tiger_rq4_model.pt')

    print('[TIGER] Step 4: Scoring val & test candidates (100% warm+cold coverage)...', flush=True)
    va_out = score_split_tiger(model, comp, 'val', codes_maps['val'], device)
    te_out = score_split_tiger(model, comp, 'test', codes_maps['test'], device)
    va_out.write_parquet(out_dir / 'tiger_rq4_feats_val.parquet')
    te_out.write_parquet(out_dir / 'tiger_rq4_feats_test.parquet')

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
    (out_dir / 'tiger_rq4_meta.json').write_text(json.dumps(meta, indent=2))
    print(f'[TIGER] ALL DONE in {time.time() - t0:.1f}s! {json.dumps(meta)}', flush=True)


if __name__ == '__main__':
    main()
