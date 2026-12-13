"""Feed ranker: candidate set + user + encoded history, explicit similarity features, train-only position bias.

python train_nn.py --run NAME [--d 128 --blocks 2 --hist-layers 1 --batch 128 --epochs 1 --lr 1e-3]
Writes ~/avito_claude/runs/NAME/{config.json,curve.jsonl,model.pt,val_scores.npy,test_scores.npy,test_submission.parquet}
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

PACK = "work/tmp/avito_claude/packed"
MLM_GROUP = False  # mask all occurrences of a picked history item (train_nn_v9g copy)
POSLEN = (
    os.environ.get("AV_POSLEN", "0") == "1"
)  # fable_train_nn_v9l: train-only position bias gets a second term by relative position pos / n_cand (101 bins, zero-initialised)
TOP3_UNIQ = False  # top-3 history similarity over distinct items (first occurrence of each item_id)
ITEM_STATE = False  # add to each history token a zero-initialised projection of the mean event-type/source/recency embedding over the other visible occurrences of its item_id, plus their log-count (TGA-style item state)
ID_BIAS = False  # learned per-layer, per-head attention bias between history events of the same non-zero item_id
ITEM_ID = False  # learned item_id embeddings (vocab from idvocab.py) for candidates and history, zero-initialised projection
ID_CAND = (
    os.environ.get("AV_ID_CAND", "1") == "1"
)  # with ITEM_ID: candidates get their id embedding too (False: history only)
ID_DROP = float(
    os.environ.get("AV_ID_DROP", "0")
)  # with ITEM_ID: share of candidate ids replaced by the unknown id in training
ID_DIM = 64
ID_MAP_PATH = os.path.expanduser("~/avito_claude/idvocab/id_map.npy")
_ID_MAP = None


def id_map():
    global _ID_MAP
    if _ID_MAP is None:
        _ID_MAP = np.load(ID_MAP_PATH)
    return _ID_MAP


DATA = "work/avito_jupyter_bundle/work/data/competition"
RUNS = os.path.expanduser("~/avito_claude/runs")
N_ET, N_SRC_MAX = 10, 12
CODEX_TUNE = (1790106752, 1790237824)


class Split:
    def __init__(self, name, stats=False):
        d = f"{PACK}/{name}"
        meta = json.load(open(f"{d}/meta.json"))
        self.name = name
        self.st = np.load(f"{d}/c_stats.npy", mmap_mode="r") if stats else None
        self.vs = np.load(f"{d}/c_vstats.npy", mmap_mode="r") if VSTATS else None
        self.a = {
            k: np.load(f"{d}/{k}.npy", mmap_mode="r") for k in meta if k != "feeds"
        }
        self.n_cand = np.asarray(self.a["n_cand"])
        self.n_hist = np.asarray(self.a["n_hist"])
        self.c_off = np.concatenate([[0], np.cumsum(self.n_cand, dtype=np.int64)])
        self.h_off = np.concatenate([[0], np.cumsum(self.n_hist, dtype=np.int64)])
        em = json.load(open(f"{DATA}/{name}/item_embeddings/data.meta"))
        self.emb = np.memmap(
            f"{DATA}/{name}/item_embeddings/data.memmap",
            mode="r",
            dtype=em["dtype"],
            shape=tuple(em["shape"]),
            order=em["order"],
        )
        self.has_y = "c_y" in self.a
        self.has_pos = "c_pos" in self.a

    def __len__(self):
        return len(self.n_cand)


def make_batch(sp, idx, maxc, rng):
    """Pad a list of feeds into numpy arrays. Long train feeds are subsampled to maxc keeping positives."""
    B = len(idx)
    rows = []
    for i in idx:
        r = np.arange(sp.c_off[i], sp.c_off[i + 1])
        if maxc and len(r) > maxc:
            y = np.asarray(sp.a["c_y"][r[0] : r[-1] + 1])
            pos_r, neg_r = r[y > 0][:maxc], r[y == 0]
            keep = rng.choice(len(neg_r), max(0, maxc - len(pos_r)), replace=False)
            r = np.sort(np.concatenate([pos_r, neg_r[keep]]))
        rows.append(r)
    N = max(len(r) for r in rows)
    H = max(1, int(sp.n_hist[idx].max()))
    out = {
        "c_emb": np.zeros((B, N, 128), np.int8),
        "c_miss": np.ones((B, N), np.bool_),
        "c_cat": np.zeros((B, N), np.int64),
        "c_f": np.zeros((B, N, 5), np.float32),
        "c_mask": np.zeros((B, N), np.bool_),
        "c_pos": np.zeros((B, N), np.int64),
        "c_y": np.zeros((B, N), np.float32),
        "h_emb": np.zeros((B, H, 128), np.int8),
        "h_miss": np.ones((B, H), np.bool_),
        "h_cat": np.zeros((B, H), np.int64),
        "h_et": np.zeros((B, H), np.int64),
        "h_src": np.zeros((B, H), np.int64),
        "h_mask": np.zeros((B, H), np.bool_),
        "h_item": np.zeros((B, H), np.int64),
        "u_emb": np.asarray(sp.a["user_emb"][idx]).astype(np.int8),
        "uid0": (np.asarray(sp.a["user_id"][idx]) == 0).astype(np.float32),
        "feed": np.asarray(idx, np.int64),
        "n_cand": np.asarray(sp.n_cand[idx], np.int64),
    }
    ci = np.concatenate(rows)
    ce = np.asarray(sp.a["c_emb"][ci])
    cvec = sp.emb[np.maximum(ce, 0)]
    hs = [(int(sp.h_off[i]), int(sp.h_off[i + 1])) for i in idx]
    hi = (
        np.concatenate([np.arange(a, b) for a, b in hs])
        if sum(b - a for a, b in hs)
        else np.zeros(0, np.int64)
    )
    he = np.asarray(sp.a["h_emb"][hi]) if len(hi) else np.zeros(0, np.int32)
    hvec = sp.emb[np.maximum(he, 0)] if len(hi) else np.zeros((0, 128), np.int8)
    c_cat = np.asarray(sp.a["c_cat"][ci])
    c_f = np.asarray(sp.a["c_f"][ci])
    c_st = np.asarray(sp.st[ci]) if sp.st is not None else None
    if c_st is not None:
        out["c_st"] = np.zeros((B, N, c_st.shape[1]), np.float32)
    c_vs = np.asarray(sp.vs[ci]) if sp.vs is not None else None
    if c_vs is not None:
        out["c_vs"] = np.zeros((B, N, 2), np.float32)
    c_pos = np.asarray(sp.a["c_pos"][ci]) if sp.has_pos else None
    c_y = np.asarray(sp.a["c_y"][ci]) if sp.has_y else None
    h_cat = np.asarray(sp.a["h_cat"][hi])
    h_et = np.asarray(sp.a["h_et"][hi])
    h_src = np.asarray(sp.a["h_src"][hi])
    h_it = np.asarray(sp.a["h_item"][hi])
    if ITEM_ID:
        c_iid = id_map()[np.asarray(sp.a["c_item"][ci])]
        h_iid = id_map()[h_it]
        out["c_iid"] = np.zeros((B, N), np.int64)
        out["h_iid"] = np.zeros((B, H), np.int64)
    p = q = 0
    for b, (r, (ha, hb)) in enumerate(zip(rows, hs)):
        n, h = len(r), hb - ha
        out["c_emb"][b, :n] = cvec[p : p + n]
        out["c_miss"][b, :n] = ce[p : p + n] < 0
        out["c_cat"][b, :n] = c_cat[p : p + n]
        out["c_f"][b, :n] = c_f[p : p + n]
        out["c_mask"][b, :n] = True
        if c_pos is not None:
            out["c_pos"][b, :n] = c_pos[p : p + n]
        if c_st is not None:
            out["c_st"][b, :n] = c_st[p : p + n]
        if c_vs is not None:
            out["c_vs"][b, :n] = c_vs[p : p + n]
        if c_y is not None:
            out["c_y"][b, :n] = c_y[p : p + n]
        if h:
            out["h_emb"][b, :h] = hvec[q : q + h]
            out["h_miss"][b, :h] = he[q : q + h] < 0
            out["h_cat"][b, :h] = h_cat[q : q + h]
            out["h_et"][b, :h] = h_et[q : q + h]
            out["h_src"][b, :h] = h_src[q : q + h]
            out["h_item"][b, :h] = h_it[q : q + h]
            out["h_mask"][b, :h] = True
            if ITEM_ID:
                out["h_iid"][b, :h] = h_iid[q : q + h]
        if ITEM_ID:
            out["c_iid"][b, :n] = c_iid[p : p + n]
        p += n
        q += h
    out["c_emb"][out["c_miss"]] = 0
    out["h_emb"][out["h_miss"]] = 0
    return out


class Batches(IterableDataset):
    """Bucketed batches: shuffle feeds, sort chunks by candidate count, shuffle batches; shard over workers."""

    def __init__(self, sp, batch, maxc, seed, shuffle, epoch=0):
        self.sp, self.batch, self.maxc, self.seed, self.shuffle, self.epoch = (
            sp,
            batch,
            maxc,
            seed,
            shuffle,
            epoch,
        )

    def plan(self):
        n = len(self.sp)
        rng = np.random.default_rng(self.seed + self.epoch)
        order = (
            rng.permutation(n)
            if self.shuffle
            else np.argsort(self.sp.n_cand, kind="stable")
        )
        if self.shuffle:
            chunk = self.batch * 64
            parts = []
            for s in range(0, n, chunk):
                c = order[s : s + chunk]
                parts.append(c[np.argsort(self.sp.n_cand[c], kind="stable")])
            order = np.concatenate(parts)
        if self.shuffle:
            batches = [order[s : s + self.batch] for s in range(0, n, self.batch)]
        else:
            batches, cur, budget = [], [], 24576
            for i in order:
                if (
                    cur
                    and (len(cur) + 1) * int(self.sp.n_cand[i]) > budget
                    or len(cur) >= self.batch
                ):
                    batches.append(np.array(cur))
                    cur = []
                cur.append(i)
            if cur:
                batches.append(np.array(cur))
        if self.shuffle:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        return batches

    def __iter__(self):
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = np.random.default_rng(self.seed * 1000 + wid + 7 * self.epoch)
        for k, b in enumerate(self.plan()):
            if k % nw == wid:
                yield {
                    k2: torch.from_numpy(v)
                    for k2, v in make_batch(self.sp, b, self.maxc, rng).items()
                }


def loader(sp, batch, maxc, seed, shuffle, workers, epoch=0):
    return DataLoader(
        Batches(sp, batch, maxc, seed, shuffle, epoch),
        batch_size=None,
        num_workers=workers,
        pin_memory=True,
        prefetch_factor=4 if workers else None,
        persistent_workers=False,
    )


def masked_rank_pct(x, mask):
    big = torch.where(mask, x, torch.full_like(x, float("inf")))
    r = big.argsort(1).argsort(1).float()
    n = mask.sum(1, keepdim=True).clamp(min=2).float()
    return (r / (n - 1)).clamp(max=1.0)


def masked_center(x, mask):
    m = mask.float()
    n = m.sum(1, keepdim=True).clamp(min=1)
    mu = (x * m).sum(1, keepdim=True) / n
    sd = (((x - mu) ** 2) * m).sum(1, keepdim=True).div(n).sqrt()
    return (x - mu) / (sd + 1e-3)


def numeric_features(bt):
    """Explicit candidate x history / user / feed features (float32, B x N x F)."""
    cm, hm = bt["c_mask"], bt["h_mask"]
    cv = bt["c_emb"].float()
    hv = bt["h_emb"].float()
    uv = bt["u_emb"].float()
    cn, hn, un = (
        F.normalize(cv, dim=-1),
        F.normalize(hv, dim=-1),
        F.normalize(uv, dim=-1),
    )
    hvalid = hm & ~bt["h_miss"]
    S = torch.einsum("bnd,bhd->bnh", cn, hn)
    NEG = -2.0
    Sv = S.masked_fill(~hvalid[:, None, :], NEG)
    H = S.shape[-1]
    feats = []

    def mx(t):
        v = t.max(-1).values
        return torch.where(v <= NEG + 1e-3, torch.zeros_like(v), v)

    feats += [mx(Sv), mx(Sv[:, :, :8]), mx(Sv[:, :, :32])]
    k = min(3, H)
    Sk = Sv
    if TOP3_UNIQ:
        hit = bt["h_item"]
        same = (hit[:, :, None] == hit[:, None, :]) & (hit > 0)[:, :, None]
        first = (same.int().argmax(-1) == torch.arange(H, device=hit.device)[None]) | (
            hit == 0
        )
        Sk = Sv.masked_fill(~first[:, None, :], NEG)
    top = Sk.topk(k, -1).values.clamp(min=0)
    feats.append(top.mean(-1))
    feats.append(
        torch.where(hvalid[:, None, 0], S[:, :, 0], torch.zeros_like(S[:, :, 0]))
    )
    hvf = hvalid.float()
    nvalid = hvf.sum(-1).clamp(min=1)[:, None]
    feats.append((S * hvf[:, None, :]).sum(-1) / nvalid)
    att = torch.softmax(Sv / 0.1, -1)
    feats.append(
        torch.where(
            hvalid.any(-1)[:, None], (att * S).sum(-1), torch.zeros_like(S[:, :, 0])
        )
    )
    et, src = bt["h_et"], bt["h_src"]
    for t in range(1, N_ET + 1):
        feats.append(mx(Sv.masked_fill((et != t)[:, None, :], NEG)))
    for s in range(1, N_SRC_MAX + 1):
        feats.append(mx(Sv.masked_fill((src != s)[:, None, :], NEG)))
    CM = (
        (bt["c_cat"][:, :, None] == bt["h_cat"][:, None, :])
        & hm[:, None, :]
        & (bt["c_cat"] > 0)[:, :, None]
    )
    CMf = CM.float()
    hlen = hm.float().sum(-1).clamp(min=1)[:, None]
    feats.append(CMf.sum(-1) / hlen)
    feats.append(CMf[:, :, :32].sum(-1) / hlen.clamp(max=32))
    first = torch.where(
        CM.any(-1), CM.float().argmax(-1).float(), torch.full_like(CMf[:, :, 0], 256.0)
    )
    feats.append(torch.log1p(first) / math.log(257))
    for t in range(1, N_ET + 1):
        et_m = et == t
        cnt = et_m.float().sum(-1).clamp(min=1)[:, None]
        feats.append((CMf * et_m[:, None, :].float()).sum(-1) / cnt)
    B, N = cm.shape
    et_frac = (
        torch.stack([(et == t).float().sum(-1) for t in range(1, N_ET + 1)], -1) / hlen
    )
    feats += list(et_frac[:, None, :].expand(B, N, N_ET).unbind(-1))
    ucos = (cn * un[:, None, :]).sum(-1)
    feats += [
        ucos,
        (cv * uv[:, None, :]).sum(-1) / 16384.0,
        cv.norm(dim=-1) / 128.0,
        (uv.norm(dim=-1) / 128.0)[:, None].expand(B, N),
        bt["c_miss"].float(),
    ]
    feats.append(torch.log1p(cm.float().sum(-1, keepdim=True)).expand(B, N) / 6)
    feats.append(torch.log1p(hm.float().sum(-1, keepdim=True)).expand(B, N) / 6)
    f = bt["c_f"]
    for j in range(5):
        feats += [
            f[:, :, j],
            masked_center(f[:, :, j], cm),
            masked_rank_pct(f[:, :, j], cm),
        ]
    for x in (feats[0], ucos, feats[3]):
        feats += [masked_center(x, cm), masked_rank_pct(x, cm)]
    if "c_st" in bt:
        st = bt["c_st"]
        cnt = torch.log1p(st[:, :, 0] + st[:, :, 1] + st[:, :, 2]) / 5
        rate = torch.log(st[:, :, 5].clamp(1e-2, 1e2)) / 2
        hist_users = torch.log1p(st[:, :, 16]) / 5
        feats += [
            cnt,
            torch.log1p(st[:, :, 3]) / 5,
            torch.log1p(st[:, :, 4]) / 5,
            rate,
            hist_users,
        ]
        feats += [torch.log1p(st[:, :, k]) / 5 for k in range(6, 16)]
        for x in (rate, hist_users):
            feats += [masked_center(x, cm), masked_rank_pct(x, cm)]
        feats.append(masked_center(cnt, cm))
        if "c_vs" in bt:
            imp, pos = bt["c_vs"][:, :, 0], bt["c_vs"][:, :, 1]
            vrate = torch.log((pos + 2 * 0.0158) / (imp + 2) / 0.0158)
            feats += [
                torch.log1p(imp) / 3,
                torch.log1p(pos) / 2,
                vrate,
                (imp > 0).float(),
            ]
        if FEEDTYPE:
            mf = cm.float()
            n = mf.sum(1, keepdim=True).clamp(min=1)
            seen = ((st[:, :, 0] > 0).float() * mf).sum(1, keepdim=True) / n
            hseen = ((st[:, :, 16] > 0).float() * mf).sum(1, keepdim=True) / n
            feats += [
                bt["uid0"][:, None].expand(B, N),
                seen.expand(B, N),
                hseen.expand(B, N),
                (cm.float().sum(1, keepdim=True) <= 15).float().expand(B, N),
            ]
    out = torch.stack([x.float() for x in feats], -1)
    return out.masked_fill(~cm[:, :, None], 0.0)


N_BASE = 3 + 1 + 1 + 1 + 1 + N_ET + N_SRC_MAX + 3 + N_ET + N_ET + 5 + 2 + 15 + 6
N_STATS = 5 + 10 + 4 + 1
FEEDTYPE = False
VSTATS = False


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sa = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, xpad, hctx, hpad):
        y = self.n1(x)
        x = x + self.drop(
            self.sa(y, y, y, key_padding_mask=xpad, need_weights=False)[0]
        )
        y = self.n2(x)
        x = x + self.drop(
            self.ca(y, hctx, hctx, key_padding_mask=hpad, need_weights=False)[0]
        )
        return x + self.drop(self.ff(self.n3(x)))


class Net(nn.Module):
    def __init__(
        self,
        d=128,
        heads=4,
        blocks=2,
        hist_layers=1,
        dropout=0.1,
        n_pos=512,
        stats=False,
    ):
        super().__init__()
        N_FEAT = N_BASE + (
            N_STATS + (4 if FEEDTYPE else 0) + (4 if VSTATS else 0) if stats else 0
        )
        self.item = nn.Linear(128, d)
        self.cat = nn.Embedding(64, d)
        self.et = nn.Embedding(16, d)
        self.src = nn.Embedding(32, d)
        self.rec = nn.Embedding(257, d)
        self.user = nn.Linear(128, d)
        self.hnull = nn.Parameter(torch.zeros(1, 1, d))
        self.fnorm = nn.LayerNorm(N_FEAT)
        self.fproj = nn.Sequential(
            nn.Linear(N_FEAT, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )
        enc = nn.TransformerEncoderLayer(
            d,
            heads,
            4 * d,
            dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.henc = nn.TransformerEncoder(enc, hist_layers, enable_nested_tensor=False)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(blocks)])
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d + N_FEAT, 2 * d), nn.GELU(), nn.Linear(2 * d, 1)
        )
        self.pos_bias = nn.Embedding(n_pos, 1)
        nn.init.zeros_(self.pos_bias.weight)
        self.n_pos = n_pos

    def forward(self, bt):
        with torch.autocast("cuda", enabled=False):
            feats = numeric_features(bt)
        feats = self.fnorm(feats)
        cm, hm = bt["c_mask"], bt["h_mask"]
        B, N = cm.shape
        H = hm.shape[1]
        c = (
            self.item(bt["c_emb"].float() / 64)
            + self.cat(bt["c_cat"].clamp(0, 63))
            + self.fproj(feats)
        )
        rec = torch.arange(H, device=cm.device).clamp(max=256)
        h = (
            self.item(bt["h_emb"].float() / 64)
            + self.cat(bt["h_cat"].clamp(0, 63))
            + self.et(bt["h_et"].clamp(0, 15))
            + self.src(bt["h_src"].clamp(0, 31))
            + self.rec(rec)[None]
        )
        h = torch.cat([self.hnull.expand(B, 1, -1), h], 1)
        hpad = torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool, device=cm.device), ~hm], 1
        )
        h = self.henc(h, src_key_padding_mask=hpad)
        u = self.user(bt["u_emb"].float() / 64)[:, None, :]
        x = torch.cat([u, c], 1)
        xpad = torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool, device=cm.device), ~cm], 1
        )
        for blk in self.blocks:
            x = blk(x, xpad, h, hpad)
        z = self.out_norm(x[:, 1:])
        return self.head(torch.cat([z, feats], -1)).squeeze(-1).float()

    def bias(self, pos):
        return self.pos_bias(pos.clamp(0, self.n_pos - 1)).squeeze(-1).float()


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return (
            x
            * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(
                x.dtype
            )
            * self.w
        )


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(a) * b)


class ULayer(nn.Module):
    """Pre-norm transformer layer: RMSNorm, SDPA self-attention over valid tokens, SwiGLU."""

    def __init__(self, d, heads, dropout, attn_dropout=0.0):
        super().__init__()
        self.h = heads
        self.pa = attn_dropout
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.ff = SwiGLU(d, int(8 * d / 3) // 64 * 64)
        self.p = dropout
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, same=None, bias=None):
        B, L, D = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .view(B, L, 3, self.h, D // self.h)
            .permute(2, 0, 3, 1, 4)
        )
        if same is not None:
            mask = (
                torch.zeros(mask.shape, dtype=q.dtype, device=x.device).masked_fill(
                    ~mask, -1e4
                )
                + bias.to(q.dtype)[None, :, None, None] * same[:, None]
            )
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.pa if self.training else 0.0
        )
        x = x + self.drop(self.o(y.transpose(1, 2).reshape(B, L, D)))
        return x + self.drop(self.ff(self.n2(x)))


class CrossNetV2(nn.Module):
    """DCN-v2 low-rank cross layers: x_{l+1} = x0 * (V U x_l + b) + x_l."""

    def __init__(self, dim, layers=3, rank=64):
        super().__init__()
        self.U = nn.ModuleList(
            [nn.Linear(dim, rank, bias=False) for _ in range(layers)]
        )
        self.V = nn.ModuleList([nn.Linear(rank, dim) for _ in range(layers)])

    def forward(self, x0):
        x = x0
        for U, V in zip(self.U, self.V):
            x = x0 * V(U(x)) + x
        return x


class DCNHead(nn.Module):
    """Cross part and deep part over the same input, concatenated into one score."""

    def __init__(self, dim, hidden, layers=3, rank=64):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.cross = CrossNetV2(dim, layers, rank)
        self.deep = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU()
        )
        self.out = nn.Linear(dim + hidden, 1)

    def forward(self, h):
        h = self.norm(h)
        return self.out(torch.cat([self.cross(h), self.deep(h)], -1))


class UNet(nn.Module):
    """Unified sequence [user | history | candidates] through one deep transformer (HSTU / LONGER style),
    candidates see history and each other (listwise context, PRM); explicit similarity features feed both
    candidate tokens and the wide part of the head."""

    def __init__(
        self,
        d=384,
        heads=8,
        layers=6,
        dropout=0.1,
        n_pos=512,
        stats=False,
        attn_dropout=0.0,
        mlm=0.0,
        head="mlp",
    ):
        super().__init__()
        self.mlm = mlm
        self.last_mlm = None
        if mlm > 0:
            self.hmask = nn.Parameter(torch.zeros(d))
            self.mlm_cat = nn.Linear(d, 64)
            self.mlm_et = nn.Linear(d, 16)
            self.mlm_emb = nn.Linear(d, 128)
        N_FEAT = N_BASE + (
            N_STATS + (4 if FEEDTYPE else 0) + (4 if VSTATS else 0) if stats else 0
        )
        self.item = nn.Linear(128, d)
        self.cat = nn.Embedding(64, d)
        self.et = nn.Embedding(16, d)
        self.src = nn.Embedding(32, d)
        self.rec = nn.Embedding(257, d)
        self.typ = nn.Embedding(3, d)
        self.user = nn.Linear(128, d)
        self.fnorm = nn.LayerNorm(N_FEAT)
        self.fproj = nn.Sequential(
            nn.Linear(N_FEAT, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )
        self.layers = nn.ModuleList(
            [ULayer(d, heads, dropout, attn_dropout) for _ in range(layers)]
        )
        if ID_BIAS:
            self.id_bias = nn.Parameter(torch.zeros(layers, heads))
        if ITEM_STATE:
            self.state_proj = nn.Linear(d + 1, d)
            nn.init.zeros_(self.state_proj.weight)
            nn.init.zeros_(self.state_proj.bias)
        if ITEM_ID:
            self.iid = nn.Embedding(int(id_map().max()) + 1, ID_DIM, padding_idx=0)
            nn.init.normal_(self.iid.weight, std=0.1)
            with torch.no_grad():
                self.iid.weight[0].zero_()
            self.iid_proj = nn.Linear(ID_DIM, d)
            nn.init.zeros_(self.iid_proj.weight)
            nn.init.zeros_(self.iid_proj.bias)
        self.out_norm = RMSNorm(d)
        if head == "dcn":
            self.head = DCNHead(d + N_FEAT, 2 * d)
        else:
            self.head = nn.Sequential(
                nn.Linear(d + N_FEAT, 2 * d), nn.GELU(), nn.Linear(2 * d, 1)
            )
        self.aux_head = nn.Sequential(
            nn.Linear(d + N_FEAT, d), nn.GELU(), nn.Linear(d, 1)
        )
        self.last_aux = None
        self.pos_bias = nn.Embedding(n_pos, 1)
        nn.init.zeros_(self.pos_bias.weight)
        self.n_pos = n_pos
        if POSLEN:
            self.pos_bias2 = nn.Embedding(101, 1)
            nn.init.zeros_(self.pos_bias2.weight)
        for l in self.layers:
            nn.init.normal_(l.o.weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.normal_(l.ff.w3.weight, std=0.02 / math.sqrt(2 * layers))

    def forward(self, bt):
        with torch.autocast("cuda", enabled=False):
            feats = numeric_features(bt)
        feats = self.fnorm(feats)
        cm, hm = bt["c_mask"], bt["h_mask"]
        B, N = cm.shape
        H = hm.shape[1]
        dev = cm.device
        c = (
            self.item(bt["c_emb"].float() / 64)
            + self.cat(bt["c_cat"].clamp(0, 63))
            + self.fproj(feats)
            + self.typ.weight[2]
        )
        rec = torch.arange(H, device=dev).clamp(max=256)
        h_content = (
            self.item(bt["h_emb"].float() / 64)
            + self.cat(bt["h_cat"].clamp(0, 63))
            + self.et(bt["h_et"].clamp(0, 15))
            + self.src(bt["h_src"].clamp(0, 31))
        )
        if ITEM_ID:
            h_content = h_content + self.iid_proj(self.iid(bt["h_iid"]))
            if ID_CAND:
                ci = bt["c_iid"]
                if self.training and ID_DROP > 0:
                    ci = ci.masked_fill(torch.rand(ci.shape, device=dev) < ID_DROP, 0)
                c = c + self.iid_proj(self.iid(ci))
        mpos = None
        if self.training and self.mlm > 0:
            r = torch.rand(hm.shape, device=dev)
            if MLM_GROUP:
                # one draw per distinct item (taken at its first occurrence): every item is picked with p = 0.15 whatever its
                # number of repeats, and all its occurrences are hidden together
                hit = bt["h_item"]
                same = (hit[:, :, None] == hit[:, None, :]) & (hit > 0)[:, :, None]
                r = torch.where(hit > 0, r.gather(1, same.int().argmax(-1)), r)
            mpos = (r < 0.15) & hm
            h_content = torch.where(
                mpos[:, :, None],
                self.hmask.to(h_content.dtype).expand_as(h_content),
                h_content,
            )
        h = h_content + self.rec(rec)[None] + self.typ.weight[1]
        if ITEM_STATE:
            # other occurrences of the same item, minus masked ones (their event type is an MLM target)
            hit = bt["h_item"]
            so = (
                (hit[:, :, None] == hit[:, None, :])
                & (hit > 0)[:, :, None]
                & hm[:, None, :]
            )
            so = so & ~torch.eye(H, dtype=torch.bool, device=dev)[None]
            if mpos is not None:
                so = so & ~mpos[:, None, :]
            ev = (
                self.et(bt["h_et"].clamp(0, 15))
                + self.src(bt["h_src"].clamp(0, 31))
                + self.rec(rec)[None]
            )
            n_o = so.float().sum(-1, keepdim=True)
            st = torch.bmm(so.to(ev.dtype), ev) / n_o.clamp(min=1).to(ev.dtype)
            h = h + self.state_proj(
                torch.cat([st, torch.log1p(n_o).to(st.dtype) / 3], -1)
            )
        u = self.user(bt["u_emb"].float() / 64)[:, None, :] + self.typ.weight[0]
        x = torch.cat([u, h, c], 1)
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev), hm, cm], 1)
        mask = valid[:, None, None, :]
        same = None
        if ID_BIAS:
            hit = bt["h_item"]
            sh = (
                (hit[:, :, None] == hit[:, None, :])
                & (hit > 0)[:, :, None]
                & ~torch.eye(H, dtype=torch.bool, device=dev)[None]
            )
            same = torch.zeros(B, x.shape[1], x.shape[1], dtype=x.dtype, device=dev)
            same[:, 1 : 1 + H, 1 : 1 + H] = sh.to(x.dtype)
        for li, layer in enumerate(self.layers):
            x = layer(x, mask, same, self.id_bias[li] if same is not None else None)
        z = self.out_norm(x[:, 1 + H :])
        if mpos is not None:
            xh = self.out_norm(x[:, 1 : 1 + H]).float()
            w = mpos.float()
            n = w.sum().clamp(min=1.0)
            ce_cat = F.cross_entropy(
                self.mlm_cat(xh).flatten(0, 1),
                bt["h_cat"].clamp(0, 63).flatten(),
                reduction="none",
            )
            ce_et = F.cross_entropy(
                self.mlm_et(xh).flatten(0, 1),
                bt["h_et"].clamp(0, 15).flatten(),
                reduction="none",
            )
            tgt = F.normalize(bt["h_emb"].float(), dim=-1)
            cos = (F.normalize(self.mlm_emb(xh), dim=-1) * tgt).sum(-1)
            we = w * (~bt["h_miss"]).float()
            self.last_mlm = ((ce_cat + ce_et).view_as(w) * w).sum() / n + (
                (1 - cos) * we
            ).sum() / we.sum().clamp(min=1.0)
        hz = torch.cat([z, feats.to(z.dtype)], -1)
        self.last_aux = self.aux_head(hz).squeeze(-1).float()
        return self.head(hz).squeeze(-1).float()

    def bias(self, pos, n_cand=None):
        """Train-only position bias; with POSLEN a second term indexed by round(100 * pos / n_cand) (feed length from the
        batch, or max position + 1 when n_cand is None)."""
        b = self.pos_bias(pos.clamp(0, self.n_pos - 1)).squeeze(-1).float()
        if POSLEN:
            n = (
                (pos.max(1, keepdim=True).values + 1)
                if n_cand is None
                else n_cand.view(-1, 1)
            )
            rel = (
                torch.round(100.0 * pos.float() / n.float().clamp(min=1.0))
                .long()
                .clamp(0, 100)
            )
            b = b + self.pos_bias2(rel).squeeze(-1).float()
        return b


def build_model(a):
    if a.get("arch", "dual") == "unified":
        return UNet(
            a["d"],
            a["heads"],
            a["layers"],
            a["dropout"],
            stats=a.get("stats", False),
            attn_dropout=a.get("attn_dropout", 0.0),
            mlm=a.get("mlm", 0.0),
            head=a.get("head", "mlp"),
        )
    return Net(
        a["d"],
        a["heads"],
        a["blocks"],
        a["hist_layers"],
        a["dropout"],
        stats=a.get("stats", False),
    )


def pos_order_loss(logits, pos, mask):
    """ListNet against the production order: target weight 1/log2(rank + 2) of the candidate's pos rank in the feed."""
    p = pos.float().masked_fill(~mask, 1e9)
    rank = p.argsort(1).argsort(1).float()
    w = (1.0 / torch.log2(rank + 2.0)).masked_fill(~mask, 0.0)
    w = w / w.sum(1, keepdim=True).clamp(min=1e-9)
    logp = torch.log_softmax(logits.masked_fill(~mask, -1e4), 1)
    return -(w * logp).sum(1).mean()


def listwise_loss(logits, y, mask):
    """Softmax cross-entropy over the feed against uniform weight on positives; no host synchronisation."""
    lg = logits.masked_fill(~mask, -1e4)
    logp = torch.log_softmax(lg, 1)
    npos = y.sum(1)
    w = (npos > 0).float()
    l = -(y * logp).sum(1) / npos.clamp(min=1.0)
    return (l * w).sum() / w.sum().clamp(min=1.0)


def masked_bce(logits, y, mask):
    m = mask.float()
    return (
        F.binary_cross_entropy_with_logits(logits, y, reduction="none") * m
    ).sum() / m.sum().clamp(min=1.0)


def ndcg_feed(scores, y):
    order = np.lexsort((y, -scores))  # ties: negatives first
    ys = y[order]
    disc = 1.0 / np.log2(np.arange(2, len(ys) + 2))
    dcg = (ys * disc).sum()
    npos = int(y.sum())
    if npos == 0:
        return 1.0
    return dcg / disc[:npos].sum()


def to_dev(bt, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in bt.items()}


@torch.no_grad()
def predict(model, sp, dev, batch=64, workers=6, which="main"):
    model.eval()
    out = np.zeros(int(sp.c_off[-1]), np.float32)
    for bt in loader(sp, batch, 0, 0, False, workers):
        feeds = bt["feed"].numpy()
        mask = bt["c_mask"].numpy()
        with torch.autocast("cuda", dtype=torch.float16):
            s = model(to_dev(bt, dev))
            if which == "aux":
                s = model.last_aux
            s = s.cpu().numpy()
        for b, f in enumerate(feeds):
            n = int(mask[b].sum())
            out[sp.c_off[f] : sp.c_off[f] + n] = s[b, :n]
    model.train()
    return out


def evaluate(sp, scores):
    y = np.asarray(sp.a["c_y"]).astype(np.float64)
    ts = np.asarray(sp.a["timestamp"])
    nd = np.array(
        [
            ndcg_feed(
                scores[sp.c_off[i] : sp.c_off[i + 1]], y[sp.c_off[i] : sp.c_off[i + 1]]
            )
            for i in range(len(sp))
        ]
    )
    tune = (ts >= CODEX_TUNE[0]) & (ts < CODEX_TUNE[1])
    half = ts < np.median(ts)
    return {
        "val_all": float(nd.mean()),
        "val_codex_tune": float(nd[tune].mean()),
        "n_tune": int(tune.sum()),
        "val_early": float(nd[half].mean()),
        "val_late": float(nd[~half].mean()),
    }, nd


def write_submission(sp, scores, path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    fid = np.repeat(np.asarray(sp.a["feed_id"]), sp.n_cand)
    t = pa.table(
        {
            "feed_id": pa.array(fid, pa.int32()),
            "item_id": pa.array(np.asarray(sp.a["c_item"]), pa.int32()),
            "score": pa.array(scores.astype(np.float32), pa.float32()),
        }
    )
    pq.write_table(t, path, compression="zstd")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--hist-layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--maxc", type=int, default=384)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bce", type=float, default=0.1)
    ap.add_argument("--no-pos-bias", action="store_true")
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--arch", default="dual", choices=["dual", "unified"])
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--beta2", type=float, default=0.98)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument(
        "--pos-aux",
        type=float,
        default=0.0,
        help="weight of the production-order imitation loss",
    )
    ap.add_argument(
        "--pos-drop",
        type=float,
        default=0.0,
        help="observation dropout: share of candidates without position bias",
    )
    ap.add_argument("--attn-dropout", type=float, default=0.0)
    ap.add_argument(
        "--mlm",
        type=float,
        default=0.0,
        help="weight of masked history-event reconstruction",
    )
    ap.add_argument("--head", default="mlp", choices=["mlp", "dcn"])
    ap.add_argument(
        "--feedtype",
        action="store_true",
        help="feed-type features: unknown user, share of known candidates, short feed",
    )
    ap.add_argument(
        "--vstats",
        action="store_true",
        help="item impressions and contacts in randomized val feeds",
    )
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    run = f"{RUNS}/{args.run}"
    os.makedirs(run, exist_ok=False)
    json.dump(vars(args), open(f"{run}/config.json", "w"), indent=1)
    torch.manual_seed(args.seed)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16
    global FEEDTYPE, VSTATS
    FEEDTYPE = args.feedtype
    VSTATS = args.vstats
    tr, va, te = (
        Split("train", args.stats),
        Split("val", args.stats),
        Split("test", args.stats),
    )
    model = build_model(vars(args)).to(dev)
    fwd = torch.compile(model, dynamic=True) if args.compile else model
    nparam = sum(p.numel() for p in model.parameters())
    decay = [
        p for n, p in model.named_parameters() if p.ndim >= 2 and "pos_bias" not in n
    ]
    nodecay = [
        p
        for n, p in model.named_parameters()
        if not (p.ndim >= 2 and "pos_bias" not in n)
    ]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.wd},
            {"params": nodecay, "weight_decay": 0},
        ],
        lr=args.lr,
        betas=(0.9, args.beta2),
        fused=True,
    )
    steps_per_epoch = math.ceil(len(tr) / args.batch)
    total = int(steps_per_epoch * args.epochs)
    if args.max_steps:
        total = min(total, args.max_steps)
    warm = min(args.warmup, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / warm)
            * (0.5 * (1 + math.cos(math.pi * min(1.0, s / total))) * 0.95 + 0.05)
        ),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=not args.bf16)
    ema = (
        torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema)
        )
        if args.ema
        else None
    )
    curve = open(f"{run}/curve.jsonl", "a")
    print(
        json.dumps(
            {
                "params": nparam,
                "steps": total,
                "n_feat": N_BASE + (N_STATS if args.stats else 0),
            }
        ),
        flush=True,
    )
    step, t0, best = 0, time.time(), -1.0
    run_loss = run_n = 0.0
    epoch = 0
    done = False
    while not done:
        for bt in loader(
            tr, args.batch, args.maxc, args.seed, True, args.workers, epoch
        ):
            bt = to_dev(bt, dev)
            with torch.autocast("cuda", dtype=amp_dtype):
                s = fwd(bt)
            if args.no_pos_bias:
                logits = s
            else:
                pb = model.bias(bt["c_pos"])
                if args.pos_drop:
                    pb = pb * (torch.rand_like(pb) >= args.pos_drop)
                logits = s + pb
            loss = listwise_loss(logits, bt["c_y"], bt["c_mask"])
            if args.pos_aux:
                loss = loss + args.pos_aux * pos_order_loss(
                    model.last_aux, bt["c_pos"], bt["c_mask"]
                )
            if args.mlm:
                loss = loss + args.mlm * model.last_mlm
            if args.bce:
                m = bt["c_mask"]
                loss = loss + args.bce * masked_bce(logits, bt["c_y"], m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            step += 1
            run_loss = run_loss + loss.detach()
            run_n += 1
            if step % 200 == 0:
                print(
                    json.dumps(
                        {
                            "step": step,
                            "loss": round(float(run_loss) / run_n, 5),
                            "lr": sched.get_last_lr()[0],
                            "sec": round(time.time() - t0),
                        }
                    ),
                    flush=True,
                )
                run_loss = run_n = 0.0
            if step % args.eval_every == 0 or step >= total:
                evm = ema.module if ema is not None else model
                vs = predict(evm, va, dev)
                m, _ = evaluate(va, vs)
                m.update(
                    {
                        "step": step,
                        "sec": round(time.time() - t0),
                        "ema": ema is not None,
                    }
                )
                curve.write(json.dumps(m) + "\n")
                curve.flush()
                print("EVAL", json.dumps(m), flush=True)
                torch.save(
                    {"state_dict": evm.state_dict(), "args": vars(args), "step": step},
                    f"{run}/model_last.pt",
                )
                if m["val_all"] > best:
                    best = m["val_all"]
                    torch.save(
                        {
                            "state_dict": evm.state_dict(),
                            "args": vars(args),
                            "step": step,
                        },
                        f"{run}/model.pt",
                    )
                    np.save(f"{run}/val_scores.npy", vs)
            if step >= total:
                done = True
                break
        epoch += 1
    ck = torch.load(f"{run}/model.pt", map_location=dev)
    model.load_state_dict(ck["state_dict"])
    ts = predict(model, te, dev)
    np.save(f"{run}/test_scores.npy", ts)
    write_submission(te, ts, f"{run}/test_submission.parquet")
    if args.pos_aux:
        np.save(f"{run}/val_aux_scores.npy", predict(model, va, dev, which="aux"))
        np.save(f"{run}/test_aux_scores.npy", predict(model, te, dev, which="aux"))
    print(
        "DONE",
        json.dumps(
            {
                "best_val_all": best,
                "best_step": ck["step"],
                "sec": round(time.time() - t0),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
