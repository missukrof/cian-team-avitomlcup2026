"""research_claude/cfv_train_nn.py (11.11 claude): copy of research_fable2/k3_train_nn.py + own item vectors (switch CFV, batch keys c_cfv, h_cfv,
UNet.cfv): the vector of the item (rows of <AV_CFVDIR>/item_factors.npy, ids in item_ids.npy; zeros when the item has no vector) goes through one
zero-initialised linear layer into the candidate token and into the history-event token, next to the content embedding. CFV off: the source module.
Source docstring: research_fable2/k3_train_nn.py (make_k3.py): cl_train_nn_v11m_cmlm2.py + candidate inputs K3 (switch K3, batch key c_k3) and history-event inputs
f4 / f5 / train popularity / presence flag (switch HFX, batch key h_fx, UNet.hfx). Both off: the source module.
research_claude/cl_train_nn_v11m_cmlm2.py: content-only candidate mask. In SSL-only batches 15% of candidates that have an embedding get c_emb = 0, c_miss = 1 before numeric_features (derived features are recomputed as for a candidate without embedding; category, f1-f5 and stats stay visible, so masked candidates stay distinct); the net reconstructs the original c_emb (cosine). Based on cl_train_nn_v11m_cmlm.py.
research_claude copy with set-MLM over candidates (cmlm: in SSL-only val/test batches 15% of candidate tokens are replaced by a learned mask, the net reconstructs their category and content embedding from history and the other candidates).
claude copy of fable_train_nn_v11.py: env MLM_MIN_LEN restricts MLM/NCE targets and hidden events to histories with >= MLM_MIN_LEN events."""

"""fable copy of train_nn_v10.py: next-k self-supervision from a random cut depth (UNet(cut=share, cut_ssl_only)).
For a share `cut` of sequences (every batch, or only SSL-only batches when cut_ssl_only) a depth d ~ U{0..64} and k ~ U{1..16}
are drawn; every history event with index < d + k is hidden (index 0 = most recent) and the InfoNCE / MLM targets are the
events in [d, d + k): what the user did next, given the history up to depth d + k. With cut = 0 the module is train_nn_v10.py.
cut_types (string "5,6,8" or list of event types): in a cut sequence the targets are only the hidden events whose type (h_et) is
in the list, and k counts such events: the k next events of a listed type at depth >= d are the targets, everything fresher than
the k-th of them is hidden (searched within CUT_TYPES_WINDOW events after d; fewer than k found - all of them are the targets and
the whole window is hidden; none found - the sequence keeps the v10 masking). Empty list - the behaviour above.
cut_set: in cut sequences the InfoNCE positives of a query are all target events of its window (any of the k next events is a
hit, multi-positive InfoNCE: -log(sum_pos exp / sum_all exp)); other sequences and MLM unchanged. Off - the own event only.
nce_excl W: in every InfoNCE (masking, span, cut, pretraining) the keys of the same sequence within W positions of the query
(own event excluded) are removed from the denominator - the loss no longer asks "which of my own neighbouring events was
masked" (logs/fable_mask_probe.json: 76% of the softmax mass sits on the user's own other events, 28% of top-1 picks are the
neighbour at distance 1). nce_win W: the same keys are counted as positives instead (window loss). 0 - off (train_nn_v10).

Feed ranker: candidate set + user + encoded history, explicit similarity features, train-only position bias.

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

MLM_MIN_LEN = int(__import__("os").environ.get("MLM_MIN_LEN", "0"))
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

PACK = os.environ.get("AV_PACK", "work/tmp/avito_claude/packed")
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
        self.k3 = (
            np.load(f"{K3DIR}/{name}_c_k3.npy", mmap_mode="r") if K3 else None
        )  # rows x 4: n_all, cos_all, n_s, cos_s
        self.hfi = (
            np.load(f"{K3DIR}/{name}_h_fidx.npy", mmap_mode="r") if HFX else None
        )  # item index per history row, -1 = no values
        self.hft = (
            np.load(f"{K3DIR}/hf_table.npy", mmap_mode="r") if HFX else None
        )  # (items + 1) x 4, the last row is zeros
        self.a = {
            k: np.load(f"{d}/{k}.npy", mmap_mode="r") for k in meta if k != "feeds"
        }
        self.cfcol, self.cftab = (
            cfv_tables() if CFV else (None, None)
        )  # item id -> row of the vector table (-1 = none); V x 64 vectors
        self.n_cand = np.asarray(self.a["n_cand"])
        self.n_hist = np.asarray(self.a["n_hist"])
        self.c_off = np.concatenate([[0], np.cumsum(self.n_cand, dtype=np.int64)])
        self.h_off = np.concatenate([[0], np.cumsum(self.n_hist, dtype=np.int64)])
        assert self.k3 is None or self.k3.shape == (int(self.c_off[-1]), 4), (
            name,
            self.k3.shape,
        )
        assert self.hfi is None or self.hfi.shape == (int(self.h_off[-1]),), (
            name,
            self.hfi.shape,
        )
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


_CFV = {}


def cfv_tables():
    """Built once in the main process (before the loader workers fork)."""
    if not _CFV:
        ids = np.load(f"{CFVDIR}/item_ids.npy")
        col = np.full(int(ids[-1]) + 2, -1, np.int32)
        col[ids] = np.arange(len(ids), dtype=np.int32)
        _CFV["col"], _CFV["tab"] = (
            col,
            np.load(f"{CFVDIR}/item_factors.npy", mmap_mode="r"),
        )
        assert _CFV["tab"].shape == (len(ids), N_CFV), _CFV["tab"].shape
    return _CFV["col"], _CFV["tab"]


def cfv_lookup(sp, items):
    it = np.asarray(items).astype(np.int64)
    ok = (it > 0) & (it < len(sp.cfcol))
    ix = np.where(ok, sp.cfcol[np.where(ok, it, 0)], -1)
    v = np.asarray(sp.cftab[np.maximum(ix, 0)], dtype=np.float32) * CFV_SCALE
    v[ix < 0] = 0
    return v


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
        "u_emb": np.asarray(sp.a["user_emb"][idx]).astype(np.int8),
        "uid0": (np.asarray(sp.a["user_id"][idx]) == 0).astype(np.float32),
        "feed": np.asarray(idx, np.int64),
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
    c_k3 = np.asarray(sp.k3[ci]) if sp.k3 is not None else None
    if c_k3 is not None:
        out["c_k3"] = np.zeros((B, N, 4), np.float32)
    h_fx = None
    if sp.hfi is not None:
        out["h_fx"] = np.zeros((B, H, 4), np.float32)
        h_fx = (
            np.asarray(sp.hft[np.asarray(sp.hfi[hi])])
            if len(hi)
            else np.zeros((0, 4), np.float32)
        )
    c_cf = h_cf = None
    if sp.cftab is not None:
        out["c_cfv"] = np.zeros((B, N, N_CFV), np.float32)
        out["h_cfv"] = np.zeros((B, H, N_CFV), np.float32)
        c_cf = cfv_lookup(sp, sp.a["c_item"][ci])
        h_cf = (
            cfv_lookup(sp, sp.a["h_item"][hi])
            if len(hi)
            else np.zeros((0, N_CFV), np.float32)
        )
    c_pos = np.asarray(sp.a["c_pos"][ci]) if sp.has_pos else None
    c_y = np.asarray(sp.a["c_y"][ci]) if sp.has_y else None
    h_cat = np.asarray(sp.a["h_cat"][hi])
    h_et = np.asarray(sp.a["h_et"][hi])
    h_src = np.asarray(sp.a["h_src"][hi])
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
        if c_k3 is not None:
            out["c_k3"][b, :n] = c_k3[p : p + n]
        if c_cf is not None:
            out["c_cfv"][b, :n] = c_cf[p : p + n]
        if c_y is not None:
            out["c_y"][b, :n] = c_y[p : p + n]
        if h:
            out["h_emb"][b, :h] = hvec[q : q + h]
            out["h_miss"][b, :h] = he[q : q + h] < 0
            out["h_cat"][b, :h] = h_cat[q : q + h]
            out["h_et"][b, :h] = h_et[q : q + h]
            out["h_src"][b, :h] = h_src[q : q + h]
            out["h_mask"][b, :h] = True
            if h_fx is not None:
                out["h_fx"][b, :h] = h_fx[q : q + h]
            if h_cf is not None:
                out["h_cfv"][b, :h] = h_cf[q : q + h]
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
    top = Sv.topk(k, -1).values.clamp(min=0)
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
    if (
        "c_k3" in bt
    ):  # K3: other users with the item in history, seen through the user embedding (any event type; types other than 1)
        k3 = bt["c_k3"]
        for a in (0, 2):
            kc = k3[:, :, a + 1]
            feats += [
                torch.log1p(k3[:, :, a]) / 5,
                kc,
                masked_center(kc, cm),
                masked_rank_pct(kc, cm),
            ]
    out = torch.stack([x.float() for x in feats], -1)
    return out.masked_fill(~cm[:, :, None], 0.0)


N_BASE = 3 + 1 + 1 + 1 + 1 + N_ET + N_SRC_MAX + 3 + N_ET + N_ET + 5 + 2 + 15 + 6
N_STATS = 5 + 10 + 4 + 1
FEEDTYPE = False
VSTATS = False
K3 = False  # candidate inputs K3; set by the trainer before the splits are built and by build_model from the snapshot args
HFX = False  # history-event inputs (f4, f5, train popularity of the item, presence flag); set the same way
N_K3 = 8
K3DIR = os.environ.get(
    "AV_K3DIR", os.path.expanduser("~/avito_claude/research_fable2/k3")
)
CFV = False  # own item vectors in the candidate and history-event tokens; set like K3
N_CFV = 64
CFV_SCALE = 8.0  # the rows of the table have unit norm: after the scale an entry is about 1, as in the content embedding / 64
CFVDIR = os.environ.get(
    "AV_CFVDIR", os.path.expanduser("~/avito_claude/research_claude/cf1111")
)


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

    def forward(self, x, mask):
        B, L, D = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .view(B, L, 3, self.h, D // self.h)
            .permute(2, 0, 3, 1, 4)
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


CUT_TYPES_WINDOW = 64  # cut_types: how many events after the cut depth d are searched for the k targets of a listed type


def parse_cut_types(v):
    """ "5,6,8" / [5, 6, 8] / () -> sorted list of distinct event types ([] = off)."""
    if v is None:
        return []
    if isinstance(v, str):
        v = [x for x in v.replace(";", ",").split(",") if x.strip()]
    return sorted({int(x) for x in v})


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
        nce=0.0,
        span=0.0,
        cut=0.0,
        cut_ssl_only=False,
        cut_types=(),
        cut_set=False,
        nce_excl=0,
        nce_win=0,
        cmlm=0.0,
        k3=False,
        hfx=False,
        cfv=False,
    ):
        super().__init__()
        self.cmlm = cmlm
        self.last_cmlm = None
        self.mlm = mlm
        self.nce, self.span = nce, span
        self.nce_excl, self.nce_win = (
            int(nce_excl),
            int(nce_win),
        )  # same-sequence keys within W positions: dropped / positives
        self.cut, self.cut_ssl_only = (
            cut,
            cut_ssl_only,
        )  # next-k targets from a random cut depth (share of sequences)
        self.cut_set = (
            cut_set  # InfoNCE positives of a cut query = every target of its window
        )
        self.cut_types = parse_cut_types(
            cut_types
        )  # event types of the cut targets ([] = every hidden event in [d, d + k))
        self._cut_types_t = None
        self.ssl_only = (
            False  # set by the trainer around SSL-only batches (val/test histories)
        )
        self.last_targets = self.last_hidden = (
            None  # B x H masks of the last training forward (for checks)
        )
        self.last_nce = None
        if nce > 0:
            self.nce_q = nn.Linear(d, 128)
            self.nce_k = nn.Linear(d, 128)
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
        N_FEAT = N_FEAT + (N_K3 if k3 else 0)
        self.user = nn.Linear(128, d)
        self.fnorm = nn.LayerNorm(N_FEAT)
        self.fproj = nn.Sequential(
            nn.Linear(N_FEAT, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )
        self.layers = nn.ModuleList(
            [ULayer(d, heads, dropout, attn_dropout) for _ in range(layers)]
        )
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
        for l in self.layers:
            nn.init.normal_(l.o.weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.normal_(l.ff.w3.weight, std=0.02 / math.sqrt(2 * layers))
        if cmlm > 0:
            self.cmlm_emb = nn.Linear(d, 128)
        self.hfx = None
        if (
            hfx
        ):  # created last, zero init: every other parameter starts as without the flag
            self.hfx = nn.Linear(4, d, bias=False)
            nn.init.zeros_(self.hfx.weight)
        self.cfv = None
        if cfv:  # created last, zero init: the net starts exactly as without the flag
            self.cfv = nn.Linear(N_CFV, d, bias=False)
            nn.init.zeros_(self.cfv.weight)

    def forward(self, bt):
        self.last_cmlm = None
        cpos = None
        if self.training and self.cmlm > 0 and self.ssl_only:
            cpos = (
                (torch.rand(bt["c_mask"].shape, device=bt["c_mask"].device) < 0.15)
                & bt["c_mask"]
                & ~bt["c_miss"]
            )
            c_tgt = bt["c_emb"]
            bt = dict(bt)
            bt["c_emb"] = c_tgt.masked_fill(cpos[:, :, None], 0)
            bt["c_miss"] = bt["c_miss"] | cpos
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
        if (
            self.cfv is not None
        ):  # a candidate masked by set-MLM hides its own vector too
            c_cf = bt["c_cfv"].float()
            c = c + self.cfv(
                c_cf if cpos is None else c_cf.masked_fill(cpos[:, :, None], 0)
            )
        rec = torch.arange(H, device=dev).clamp(max=256)
        item_h = self.item(bt["h_emb"].float() / 64)
        h_content = (
            item_h
            + self.cat(bt["h_cat"].clamp(0, 63))
            + self.et(bt["h_et"].clamp(0, 15))
            + self.src(bt["h_src"].clamp(0, 31))
        )
        if (
            self.hfx is not None
        ):  # before the masking below: a masked event hides these inputs too
            h_content = h_content + self.hfx(bt["h_fx"].float())
        if self.cfv is not None:  # before the masking below, as hfx
            h_content = h_content + self.cfv(bt["h_cfv"].float())
        mpos = None
        mhide = None
        setpos = None  # B x H: targets of cut sequences (multi-positive InfoNCE when cut_set)
        if self.training and (self.mlm > 0 or self.nce > 0):
            mpos = (torch.rand(hm.shape, device=dev) < 0.15) & hm
            if (
                self.span > 0
            ):  # mask the most recent 1-8 events: forecasting what the user did next
                span_len = torch.randint(1, 9, (B, 1), device=dev)
                on = torch.rand(B, 1, device=dev) < self.span
                mpos = mpos | ((torch.arange(H, device=dev)[None] < span_len) & on & hm)
            if self.cut > 0 and (self.ssl_only or not self.cut_ssl_only):
                # next-k objective from a random cut depth: in a share `cut` of sequences the history is visible only from
                # depth d + k on, the hidden events in [d, d + k) are the targets, the d fresher events are hidden too
                ar = torch.arange(H, device=dev)[None]
                con = torch.rand(B, 1, device=dev) < self.cut
                cd = torch.randint(0, 65, (B, 1), device=dev)
                ck = torch.randint(1, 17, (B, 1), device=dev)
                if self.cut_types:
                    # targets: the first k events of a listed type at depth >= d (within CUT_TYPES_WINDOW events after d);
                    # hidden: everything fresher than the k-th target (the whole window when fewer than k are found)
                    if self._cut_types_t is None or self._cut_types_t.device != dev:
                        self._cut_types_t = torch.tensor(self.cut_types, device=dev)
                    typed = (
                        hm
                        & torch.isin(bt["h_et"], self._cut_types_t)
                        & (ar >= cd)
                        & (ar < cd + CUT_TYPES_WINDOW)
                    )
                    cum = typed.long().cumsum(1)
                    tgt = typed & (cum <= ck)
                    kth = (
                        torch.where(
                            tgt & (cum == ck),
                            ar.expand(B, H),
                            torch.full((B, H), H, device=dev),
                        )
                        .min(1, keepdim=True)
                        .values
                    )
                    bound = torch.where(kth < H, kth + 1, cd + CUT_TYPES_WINDOW)
                    con = con & tgt.any(1, keepdim=True)
                    mpos = torch.where(con, tgt, mpos)
                    mhide = mpos | ((ar < bound) & hm & con)
                else:
                    tgt = (ar >= cd) & (ar < cd + ck) & hm
                    mpos = torch.where(con, tgt, mpos)
                    mhide = mpos | ((ar < cd + ck) & hm & con)
                if self.cut_set:
                    setpos = mpos & con
            if (
                MLM_MIN_LEN > 0
            ):  # SSL targets and hidden events only in histories with >= MLM_MIN_LEN events
                lng = hm.sum(1, keepdim=True) >= MLM_MIN_LEN
                mpos = mpos & lng
                mhide = None if mhide is None else mhide & lng
                setpos = None if setpos is None else setpos & lng
            mh = mpos if mhide is None else mhide
            h_content = torch.where(
                mh[:, :, None],
                self.hmask.to(h_content.dtype).expand_as(h_content),
                h_content,
            )
            self.last_targets, self.last_hidden = mpos, mh
        h = h_content + self.rec(rec)[None] + self.typ.weight[1]
        u = self.user(bt["u_emb"].float() / 64)[:, None, :] + self.typ.weight[0]
        x = torch.cat([u, h, c], 1)
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev), hm, cm], 1)
        mask = valid[:, None, None, :]
        for layer in self.layers:
            x = layer(x, mask)
        z = self.out_norm(x[:, 1 + H :])
        if mpos is not None and self.nce > 0:
            self.last_nce = self.nce_loss(
                self.out_norm(x[:, 1 : 1 + H]), item_h, mpos, bt, setpos
            )
        if mpos is not None and self.mlm > 0:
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
        if cpos is not None:
            xc = z.float()
            wc = cpos.float()
            cos_c = (
                F.normalize(self.cmlm_emb(xc), dim=-1)
                * F.normalize(c_tgt.float(), dim=-1)
            ).sum(-1)
            self.last_cmlm = ((1 - cos_c) * wc).sum() / wc.sum().clamp(min=1.0)
        hz = torch.cat([z, feats.to(z.dtype)], -1)
        self.last_aux = self.aux_head(hz).squeeze(-1).float()
        return self.head(hz).squeeze(-1).float()

    def bias(self, pos):
        return self.pos_bias(pos.clamp(0, self.n_pos - 1)).squeeze(-1).float()

    def nce_loss(self, xh, item_h, mpos, bt, setpos=None):
        """In-batch InfoNCE: a masked history position must pick its own event among all history events of the batch;
        events with the same content embedding are not counted as negatives. With setpos (B x H, cut_set) a query of a cut
        sequence has every target of its window as a positive: -log(sum over positives / sum over all keys)."""
        has = ~bt["h_miss"]
        sel, keysel = mpos & has, bt["h_mask"] & has
        if not bool(sel.any()):
            return xh.sum() * 0.0
        q = F.normalize(self.nce_q(xh[sel]).float(), dim=-1)
        k = F.normalize(self.nce_k(item_h[keysel]).float(), dim=-1)
        raw = F.normalize(bt["h_emb"].float(), dim=-1)
        own = (torch.cumsum(keysel.flatten().long(), 0) - 1)[sel.flatten()]
        dup = (raw[sel] @ raw[keysel].T) > 0.999
        dup[torch.arange(len(own), device=own.device), own] = False
        if setpos is None and self.nce_excl <= 0 and self.nce_win <= 0:
            logits = (q @ k.T / 0.07).masked_fill(dup, -1e4)
            return F.cross_entropy(logits, own)
        B, H = bt["h_mask"].shape
        bidx = torch.arange(B, device=own.device)[:, None].expand(B, H)
        same = bidx[sel][:, None] == bidx[keysel][None, :]
        pos = torch.zeros_like(same)
        if setpos is not None:
            pos = same & setpos[keysel][None, :] & setpos[sel][:, None]
        drop = dup
        if self.nce_excl > 0 or self.nce_win > 0:
            ar = torch.arange(H, device=own.device)[None].expand(B, H)
            near = same & (
                (ar[keysel][None, :] - ar[sel][:, None]).abs()
                <= max(self.nce_excl, self.nce_win)
            )
            if self.nce_win > 0:
                pos = pos | (near & ~dup)
            else:
                drop = drop | near
        pos[torch.arange(len(own), device=own.device), own] = True
        logits = (q @ k.T / 0.07).masked_fill(drop & ~pos, -1e4)
        return (
            torch.logsumexp(logits, 1)
            - torch.logsumexp(logits.masked_fill(~pos, -1e4), 1)
        ).mean()


def build_model(a):
    global K3, HFX, CFV
    CFV = bool(a.get("cfv", False))
    K3, HFX = (
        bool(a.get("k3", False)),
        bool(a.get("hfx", False)),
    )  # splits built after this call read the matching arrays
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
            nce=a.get("nce", 0.0),
            span=a.get("span", 0.0),
            cut=a.get("cut", 0.0),
            cut_ssl_only=a.get("cut_ssl_only", False),
            cut_types=a.get("cut_types", ()),
            cut_set=a.get("cut_set", False),
            nce_excl=a.get("nce_excl", 0),
            nce_win=a.get("nce_win", 0),
            cmlm=a.get("cmlm", 0.0),
            k3=K3,
            hfx=HFX,
            cfv=CFV,
        )
    assert not (K3 or HFX or CFV), "k3 / hfx / cfv exist only in the unified net"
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
