# fresh7 copy of fresh6/src/nn6.py: runs -> fresh7_1120 (data still read from fresh5_1118/data)
# fresh5 copy of fresh4/src/nn4.py: runs -> fresh5_1118; new flags --kp --pbias --noM --noabs --hpop (see fresh5/journal.md)
# Listwise neural ranker: candidates x history cross-attention. Clean-sheet implementation.
import sys, os, json, time, math, argparse, threading, queue
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from distill.loss import distillation_loss
from variants.round5 import pretrain_profile, revealed_clicks
from variants.round4 import SignTokens, semantic_position_target
from variants.mechanisms import PairwiseClick, pool_history_series

D = os.environ.get("AVITO_FRESH_ROOT", "work/fresh_1113/data")
D2 = os.environ.get("AVITO_FRESH2_ROOT", "work/fresh2_1117/data")
D3 = os.environ.get("AVITO_FRESH3_ROOT", "work/fresh3_1117/data")
D4 = os.environ.get("AVITO_FRESH4_ROOT", "work/fresh4_1118/data")
W2 = os.environ.get("AVITO_C46A_ROOT", "work/fresh12_1126/c46a")
D5 = os.environ.get("AVITO_FRESH5_ROOT", "work/fresh5_1118/data")
OPT = {}
RAW = os.environ.get(
    "AVITO_RAW_ROOT", "work/avito_jupyter_bundle/work/data/competition"
)
FMAP = dict(
    kv.split("=") for kv in os.environ.get("FMAP", "").split("+") if kv
)  # fresh4: e.g. FMAP="train_f5w=train_f5wt" -> fresh4/data/feat/train_f5wt.npy


def fpath(name, x):
    if f"{name}_{x}" in FMAP:
        p = f"{D4}/feat/{FMAP[f'{name}_{x}']}.npy"
        print("FMAP", name, x, "->", p, flush=True)
        return p
    for dd in (W2, D5, D3, D2):
        p = f"{dd}/feat/{name}_{x}.npy"
        if os.path.exists(p):
            return p
    p = f"{D}/feat/{name}_{x}.npy"
    if x == "ist2c" and name != "train" and not os.path.exists(p):
        return f"{D}/feat/{name}_ist2.npy"
    return p


class Split:
    def __init__(
        s, name, dev, hmax=128, emb_gpu=True, E2=None, cf=False, xf="", xfr=""
    ):
        big = (
            name == "train"
        )  # memory-map the large split so several processes share one page cache
        L = (
            (lambda n: np.load(f"{D}/{name}/{n}.npy", mmap_mode="r"))
            if big
            else (lambda n: np.load(f"{D}/{name}/{n}.npy"))
        )
        s.name = name
        s.M = np.array(L("M")).astype(np.int64)
        s.H = np.array(L("H")).astype(np.int64)
        s.N = len(s.M)
        s.coff = np.r_[0, np.cumsum(s.M)]
        s.hoff = np.r_[0, np.cumsum(s.H)]
        s.cfs = [L("c_f1"), L("c_f2"), L("c_f3"), L("c_f4"), L("c_f5")]
        s.cemb = L("c_emb")
        s.ccat = L("c_cat")
        s.tg = L("c_target") if os.path.exists(f"{D}/{name}/c_target.npy") else None
        s.pos = L("c_pos") if os.path.exists(f"{D}/{name}/c_pos.npy") else None
        s.hemb = L("h_emb")
        s.hcat = L("h_cat")
        s.het = L("h_etype")
        s.hes = L("h_esrc")
        s.ue = L("user_emb")
        s.feed_id = np.array(L("feed_id"))
        s.ts = np.array(L("ts"))
        meta = json.load(open(f"{RAW}/{name}/item_embeddings/data.meta"))
        E = np.memmap(
            f"{RAW}/{name}/item_embeddings/data.memmap",
            dtype=np.int8,
            mode="r",
            shape=tuple(meta["shape"]),
        )
        s.E = (
            torch.from_numpy(np.ascontiguousarray(E)).to(dev)
            if (emb_gpu and not big)
            else (torch.from_numpy(E).to(dev) if emb_gpu else torch.from_numpy(E))
        )
        s.hmax = hmax
        s.dev = dev
        s.E2 = E2
        s.cfx = np.load(f"{D}/feat/{name}_cf.npy", mmap_mode="r") if cf else None
        s.xfs = (
            [np.load(fpath(name, x), mmap_mode="r") for x in xf.split(",")]
            if xf
            else []
        )
        s.xfn = xf.split(",") if xf else []
        s.colddrop = 0.0
        s.teacher = None
        s.xrs = (
            [np.load(fpath(name, x), mmap_mode="r") for x in xfr.split(",")]
            if xfr
            else []
        )
        s.hpop = (
            np.load(f"{D5}/feat/{name}_hpop.npy", mmap_mode="r")
            if OPT.get("hpop")
            else None
        )
        if E2 is not None:
            s.ctok = np.load(f"{D}/i2v/{name}_ctok.npy", mmap_mode="r")
            s.htok = np.load(f"{D}/i2v/{name}_tok.npy", mmap_mode="r")

    def batch(s, ids):
        B = len(ids)
        Mb = s.M[ids]
        Hb = np.minimum(s.H[ids], s.hmax)
        Mm = int(Mb.max())
        Hm = max(int(Hb.max()), 1)
        rc = np.repeat(np.arange(B), Mb)
        cc = np.arange(Mb.sum()) - np.repeat(np.cumsum(Mb) - Mb, Mb)
        src = np.repeat(s.coff[ids], Mb) + cc
        if getattr(s, "sub", 0) > 0 and s.tg is not None:
            rg = np.random.default_rng()
            q = np.repeat(rg.uniform(s.sub, 1.0, B), Mb)
            keep = (s.tg[src] > 0) | (rg.random(len(src)) < q)
            src = src[keep]
            rc = rc[keep]
            Mb = np.bincount(rc, minlength=B)
            cc = np.arange(len(src)) - np.repeat(np.cumsum(Mb) - Mb, Mb)
            Mm = int(Mb.max())
        if (
            getattr(s, "droplast", 0) > 0 and s.tg is not None and s.pos is not None
        ):  # H6: remove the deepest (always clicked) candidate in multi-click feeds
            rg = np.random.default_rng()
            tgv = np.asarray(s.tg[src])
            psv = np.asarray(s.pos[src]).astype(np.int64)
            npf = np.bincount(rc, tgv, minlength=B)
            mxp = np.full(B, -1, np.int64)
            np.maximum.at(mxp, rc, psv)
            sel = (npf >= 2) & (rg.random(B) < s.droplast)
            keep = ~(sel[rc] & (psv == mxp[rc]))
            src = src[keep]
            rc = rc[keep]
            Mb = np.bincount(rc, minlength=B)
            cc = np.arange(len(src)) - np.repeat(np.cumsum(Mb) - Mb, Mb)
            Mm = int(Mb.max())
        rh = np.repeat(np.arange(B), Hb)
        ch = np.arange(Hb.sum()) - np.repeat(np.cumsum(Hb) - Hb, Hb)
        srh = np.repeat(s.hoff[ids], Hb) + ch
        hscale = np.ones(B)
        if (
            getattr(s, "histdrop", 0) > 0 and len(srh)
        ):  # H14: random thinning of the history (per-feed rate ~U(0,histdrop), applied to 70% of feeds)
            rg = np.random.default_rng()
            rate = rg.uniform(0, s.histdrop, B) * (rg.random(B) < 0.7)
            keep = rg.random(len(srh)) >= rate[rh]
            srh = srh[keep]
            rh = rh[keep]
            Hk = np.bincount(rh, minlength=B)
            ch = np.arange(len(srh)) - np.repeat(np.cumsum(Hk) - Hk, Hk)
            Hm = max(int(Hk.max()), 1)
            hscale = Hk / np.maximum(Hb, 1)
        o = {}
        cf = np.zeros((B, Mm, 5), np.float32)
        cf[rc, cc] = np.stack([a_[src] for a_ in s.cfs], 1)
        o["cf"] = torch.from_numpy(cf)
        ce = np.full((B, Mm), -1, np.int64)
        ce[rc, cc] = s.cemb[src]
        o["ce"] = torch.from_numpy(ce)
        cat = np.zeros((B, Mm), np.int64)
        cat[rc, cc] = s.ccat[src]
        o["cat"] = torch.from_numpy(cat)
        cm = np.zeros((B, Mm), bool)
        cm[rc, cc] = True
        o["cm"] = torch.from_numpy(cm)
        if s.tg is not None:
            y = np.zeros((B, Mm), np.float32)
            y[rc, cc] = s.tg[src]
            o["y"] = torch.from_numpy(y)
        if s.pos is not None:
            p = np.zeros((B, Mm), np.float32)
            p[rc, cc] = s.pos[src]
            o["pos"] = torch.from_numpy(p)
        he = np.full((B, Hm), -1, np.int64)
        hx = np.zeros((B, Hm), np.int64)
        hm = np.zeros((B, Hm), bool)
        if len(srh):
            he[rh, ch] = s.hemb[srh]
            hx[rh, ch] = (
                s.hcat[srh].astype(np.int64)
                | (s.het[srh].astype(np.int64) << 8)
                | (s.hes[srh].astype(np.int64) << 16)
            )
            hm[rh, ch] = True
        o["he"] = torch.from_numpy(he)
        o["hx"] = torch.from_numpy(hx)
        o["hm"] = torch.from_numpy(hm)
        if s.hpop is not None:
            hp = np.zeros((B, Hm), np.int64)
            if len(srh):
                hp[rh, ch] = s.hpop[srh]
            o["hp"] = torch.from_numpy(hp)
        for k_, xa in enumerate(s.xrs):
            xx = np.zeros((B, Mm, xa.shape[1]), np.float32)
            xx[rc, cc] = np.asarray(xa[src]).astype(np.float32)
            o[f"xr{k_}"] = torch.from_numpy(xx)
        for k_, xa in enumerate(s.xfs):
            xx = np.zeros((B, Mm, xa.shape[1]), np.float32)
            xx[rc, cc] = np.asarray(xa[src]).astype(np.float32)
            o[f"xf{k_}"] = torch.from_numpy(xx)
        if s.cfx is not None:
            cx = np.zeros((B, Mm, 16), np.float32)
            cx[rc, cc] = np.asarray(s.cfx[src])[:, :16].astype(np.float32)
            o["cfx"] = torch.from_numpy(cx)
        if s.colddrop > 0:
            cd = np.zeros((B, Mm), bool)
            cd[rc, cc] = np.random.default_rng().random(len(src)) < s.colddrop
            cdt = torch.from_numpy(cd)
            parts = getattr(s, "cd_parts", "covis,ist2,cf").split(",")
            for k_, nm_ in enumerate(s.xfn):
                xx = o[f"xf{k_}"]
                if nm_.startswith("covis") and "covis" in parts:
                    xx[cdt] = 0.0
                elif nm_.startswith("ist2") and "ist2" in parts:
                    xx[cdt] = (
                        torch.tensor([0.0, 0.0, 1.0, 0.4, 0.0, 0.0])[: xx.shape[-1]]
                        * 1.0
                        + xx[cdt] * torch.tensor([0, 0, 0, 0, 0, 1.0])[: xx.shape[-1]]
                    )
            if "cfx" in o and "cf" in parts:
                o["cfx"][cdt] = o["cfx"][cdt] * torch.tensor([0.0] * 14 + [1.0, 0.0])
        if getattr(s, "distill_targets", None) is not None:
            soft = np.zeros((B, Mm, 2), np.float32)
            soft[rc, cc] = s.distill_targets[src]
            o["distill_targets"] = torch.from_numpy(soft)
        if s.teacher is not None:
            yt = np.full((B, Mm), np.nan, np.float32)
            yt[rc, cc] = s.teacher[src]
            o["yt"] = torch.from_numpy(yt)
        if s.E2 is not None:
            c2 = np.full((B, Mm), -1, np.int64)
            c2[rc, cc] = s.ctok[src]
            h2 = np.full((B, Hm), -1, np.int64)
            if len(srh):
                h2[rh, ch] = s.htok[srh]
            o["ce2"] = torch.from_numpy(c2)
            o["he2"] = torch.from_numpy(h2)
        o["ue"] = torch.from_numpy(s.ue[ids].astype(np.float32))
        o["Mb"] = torch.from_numpy(Mb.astype(np.float32))
        o["Hb"] = torch.from_numpy((s.H[ids] * hscale).astype(np.float32))
        o["src"] = src
        o["ids"] = ids
        o["dom"] = 0 if s.name == "train" else 1
        return o

    def to_dev(s, o):
        d = {
            k: (v.to(s.dev, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in o.items()
        }
        E = s.E

        def emb(idx):
            v = E[idx.clamp(min=0).to(E.device)].to(s.dev).float()
            v = F.normalize(v, dim=-1)
            return v * (idx >= 0).unsqueeze(-1)

        d["Ec"] = emb(d["ce"])
        d["Eh"] = emb(d["he"])
        if s.E2 is not None:

            def emb2(idx):
                return s.E2[idx.clamp(min=0)].float() * (idx >= 0).unsqueeze(-1)

            d["Ec2"] = emb2(d["ce2"])
            d["Eh2"] = emb2(d["he2"])
        return d


def make_batches(M, H, hmax, budget, bmax, shuffle, rng, chunk=65536, ids=None):
    ids = np.arange(len(M)) if ids is None else ids
    if shuffle:
        ids = rng.permutation(ids)
    out = []
    for i in range(0, len(ids), chunk):
        c = ids[i : i + chunk]
        c = c[np.argsort(M[c], kind="stable")]
        j = 0
        while j < len(c):
            # grow batch while tokens fit
            b = min(bmax, len(c) - j)
            while b > 1 and b * (M[c[j + b - 1]] + hmax + 1) > budget:
                b = max(
                    1,
                    int(budget // (M[c[j + b - 1]] + hmax + 1))
                    if int(budget // (M[c[j + b - 1]] + hmax + 1)) < b
                    else b - 1,
                )
            out.append(c[j : j + b])
            j += b
    if shuffle:
        out = [out[k] for k in rng.permutation(len(out))]
    return out


class Prefetch:
    def __init__(s, split, batches, workers=4, depth=12, ordered=False):
        s.ordered = ordered
        s.q = queue.Queue(depth)
        s.split = split
        s.batches = batches
        s.n = len(batches)
        s.lock = threading.Lock()
        s.i = 0
        s.buf = {}
        s.next = 0
        s.th = [threading.Thread(target=s.work, daemon=True) for _ in range(workers)]
        for t in s.th:
            t.start()

    def work(s):
        while True:
            with s.lock:
                i = s.i
                s.i += 1
            if i >= s.n:
                s.q.put((i, None))
                return
            s.q.put((i, s.split.batch(s.batches[i])))

    def __iter__(s):
        done = 0
        while done < len(s.th):
            i, b = s.q.get()
            if b is None:
                done += 1
                continue
            if not s.ordered:
                yield b
                continue
            s.buf[i] = b
            while s.next in s.buf:
                batch = s.buf.pop(s.next)
                s.next += 1
                yield batch


class Attn(nn.Module):
    def __init__(s, d, h, drop=0.0):
        super().__init__()
        s.h = h
        s.q = nn.Linear(d, d)
        s.kv = nn.Linear(d, 2 * d)
        s.o = nn.Linear(d, d)
        s.drop = drop

    def forward(s, x, mem, mask):
        B, Lq, _ = x.shape
        Lk = mem.shape[1]
        q = s.q(x).view(B, Lq, s.h, -1).transpose(1, 2)
        k, v = s.kv(mem).chunk(2, -1)
        k = k.view(B, Lk, s.h, -1).transpose(1, 2)
        v = v.view(B, Lk, s.h, -1).transpose(1, 2)
        q = F.rms_norm(q, (q.shape[-1],), eps=1e-6)
        k = F.rms_norm(k, (k.shape[-1],), eps=1e-6)
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=s.drop if s.training else 0.0
        )
        return s.o(o.transpose(1, 2).reshape(B, Lq, -1))


class FFN(nn.Module):
    def __init__(s, d, mult=4, drop=0.0):
        super().__init__()
        s.a = nn.Linear(d, mult * d)
        s.b = nn.Linear(mult * d, d)
        s.drop = nn.Dropout(drop)

    def forward(s, x):
        return s.b(s.drop(F.gelu(s.a(x))))


class HistLayer(nn.Module):
    def __init__(s, d, h, drop):
        super().__init__()
        s.n1 = nn.LayerNorm(d)
        s.at = Attn(d, h, drop)
        s.n2 = nn.LayerNorm(d)
        s.ff = FFN(d, 4, drop)

    def forward(s, x, mask):
        x = x + s.at(s.n1(x), s.n1(x), mask)
        return x + s.ff(s.n2(x))


class CandLayer(nn.Module):
    def __init__(s, d, h, drop, selfattn=True):
        super().__init__()
        s.sa = selfattn
        if selfattn:
            s.n1 = nn.LayerNorm(d)
            s.at = Attn(d, h, drop)
        s.n2 = nn.LayerNorm(d)
        s.ca = Attn(d, h, drop)
        s.n3 = nn.LayerNorm(d)
        s.ff = FFN(d, 4, drop)

    def forward(s, x, cmask, mem, xmask):
        if s.sa:
            z = s.n1(x)
            x = x + s.at(z, z, cmask)
        x = x + s.ca(s.n2(x), mem, xmask)
        return x + s.ff(s.n3(x))


def feed_z(x, cm):
    nv = cm.sum(1, keepdim=True).float()
    m = (x * cm).sum(1, keepdim=True) / nv
    v = (((x - m) ** 2) * cm).sum(1, keepdim=True) / nv
    return ((x - m) / (v.sqrt() + 1e-4)).clamp(-6, 6) * cm


def feed_rank(x, cm):
    xx = x.masked_fill(~cm, -1e9)
    r = xx.argsort(1).argsort(1).float()
    nv = cm.sum(1, keepdim=True).float()
    r = r - (x.shape[1] - nv)
    return (r / (nv - 1).clamp(min=1)).masked_fill(~cm, 0)


class Ranker(nn.Module):
    def __init__(
        s,
        d=256,
        heads=8,
        nh=2,
        nc=3,
        drop=0.1,
        hmax=128,
        selfattn=True,
        simbias=True,
        feedctx=True,
        i2v=0,
        cf=False,
        xf=(),
        xr=(),
        opt=None,
    ):
        super().__init__()
        s.d = d
        s.heads = heads
        s.simbias = simbias
        s.feedctx = feedctx
        s.i2v = i2v
        s.cf = cf
        s.xf = tuple(xf)
        s.xr = tuple(xr)
        s.item = nn.Linear(128, d)
        s.cat = nn.Embedding(64, d)
        s.et = nn.Embedding(16, d)
        s.es = nn.Embedding(32, d)
        s.rec = nn.Embedding(hmax + 1, d)
        s.user = nn.Sequential(nn.Linear(128, d), nn.GELU(), nn.Linear(d, d))
        opt = opt or {}
        s.kp = bool(opt.get("kp"))
        s.pbias = bool(opt.get("pbias"))
        s.noM = bool(opt.get("noM"))
        s.noabs = bool(opt.get("noabs"))
        s.hpop = bool(opt.get("hpop"))
        s.nc = nc
        s.h2c = bool(opt.get("h2c"))
        if opt.get("itemmlp"):
            s.item = nn.Sequential(nn.Linear(128, d), nn.GELU(), nn.Linear(d, d))
        s.sign_tokens = bool(opt.get("sign_tokens"))
        if s.sign_tokens:
            s.item = SignTokens(d)
        if s.h2c:
            s.h2c_n = nn.LayerNorm(d)
            s.h2c_at = Attn(d, heads, drop)
        s.uprod = bool(opt.get("uprod"))
        if s.uprod:
            s.up = nn.Sequential(nn.Linear(256, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(s.up[2].weight)
            nn.init.zeros_(s.up[2].bias)
        s.NF = (
            46
            + (14 if i2v else 0)
            + (22 if cf else 0)
            + sum(n_ + (4 if n_ == 8 else 2) for n_ in s.xf)
            + sum(s.xr)
            + (46 if s.kp else 0)
        )
        if s.pbias:
            s.pb_w = nn.Parameter(torch.zeros(nc, heads, 3))
            s.pb_et = nn.Embedding(16, nc * heads)
            s.pb_es = nn.Embedding(32, nc * heads)
            s.pb_rc = nn.Embedding(8, nc * heads)
            for e_ in (s.pb_et, s.pb_es, s.pb_rc):
                nn.init.zeros_(e_.weight)
        if s.hpop:
            s.hp = nn.Embedding(20, d)
            nn.init.zeros_(s.hp.weight)
        if i2v:
            s.item2 = nn.Linear(i2v, d)
            s.alpha2 = nn.Parameter(torch.zeros(nc, heads) + 2.0)
        s.num = nn.Sequential(nn.Linear(s.NF, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        s.cin = nn.LayerNorm(d)
        s.hin = nn.LayerNorm(d)
        s.hl = nn.ModuleList([HistLayer(d, heads, drop) for _ in range(nh)])
        s.cl = nn.ModuleList([CandLayer(d, heads, drop, selfattn) for _ in range(nc)])
        s.alpha = nn.Parameter(torch.zeros(nc, heads) + 2.0)
        s.out = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2)
        )
        s.lam = nn.Parameter(torch.tensor(1.0))
        s.revtab = nn.Parameter(torch.zeros(8, 6))
        s.dom = nn.Embedding(2, d)
        nn.init.zeros_(s.dom.weight)
        s.pairwise_click = PairwiseClick(d) if opt.get("pairwise_click") else None
        s.history_series = bool(opt.get("history_series"))
        s.revealed_token = (
            nn.Parameter(torch.randn(d)) if opt.get("set_completion") else None
        )

    def history_tokens(
        self, content: torch.Tensor, packed: torch.Tensor
    ) -> torch.Tensor:
        steps = torch.arange(packed.shape[1], device=packed.device)[None, :].expand_as(
            packed
        )
        return (
            self.item(content)
            + self.cat(packed & 255)
            + self.et((packed >> 8) & 255)
            + self.es((packed >> 16) & 255)
            + self.rec(steps)
        )

    def history_parts(self) -> tuple[nn.Module, ...]:
        return self.item, self.cat, self.et, self.es, self.rec, self.hin, self.hl

    def numfeat(s, b, S):
        cm = b["cm"]
        hm = b["hm"]
        hv = hm & (b["he"] >= 0)
        B, Mm = cm.shape
        Hm = hm.shape[1]
        cf = b["cf"]
        f1, f2, f3, f4, f5 = [cf[..., i] for i in range(5)]
        u = F.normalize(b["ue"], dim=-1)
        ucos = torch.bmm(b["Ec"], u[:, :, None]).squeeze(2)
        Sm = S.masked_fill(~hv[:, None, :], -2.0)
        hasH = hv.any(1, keepdim=True)
        mx, am = Sm.max(2)
        smax = torch.where(hasH, mx, torch.zeros_like(mx))
        sarg = torch.where(
            hasH, am.float() / b["Hb"][:, None].clamp(min=1), torch.ones_like(mx)
        )
        nhv = hv.sum(1).float()[:, None].clamp(min=1)
        smean = (S * hv[:, None, :]).sum(2) / nhv
        stop3 = Sm.topk(min(3, Hm), dim=2).values.clamp(min=-1).mean(2)

        def lmax(k):
            return Sm[:, :, : min(k, Hm)].max(2).values.clamp(min=-1)

        w = (0.95 ** torch.arange(Hm, device=S.device).float())[None, None, :] * hv[
            :, None, :
        ]
        sdec = (S * w).sum(2) / w.sum(2).clamp(min=1e-6)
        k_ = min(10, Hm)
        mh = F.normalize((b["Eh"][:, :k_] * hv[:, :k_, None]).sum(1), dim=-1)
        cm10 = torch.bmm(b["Ec"], mh[:, :, None]).squeeze(2)
        hc = b["hx"] & 255
        same = (b["cat"][:, :, None] == hc[:, None, :]) & hm[:, None, :]
        Hn = hm.sum(1).float()[:, None].clamp(min=1)
        catsh = same.sum(2).float() / Hn
        c5 = same[:, :, : min(5, Hm)].sum(2).float() / 5
        c20 = same[:, :, : min(20, Hm)].sum(2).float() / 20
        cfirst = (
            torch.where(
                same.any(2),
                same.float().argmax(2).float(),
                torch.full_like(catsh, float(Hm)),
            )
            / 128.0
        )
        Mt = b["Mb"][:, None]
        fcat = ((b["cat"][:, :, None] == b["cat"][:, None, :]) & cm[:, None, :]).sum(
            2
        ).float() / Mt
        ff1 = (((f1[:, :, None] - f1[:, None, :]).abs() < 1e-7) & cm[:, None, :]).sum(
            2
        ).float() / Mt
        ff2 = (((f2[:, :, None] - f2[:, None, :]).abs() < 1e-7) & cm[:, None, :]).sum(
            2
        ).float() / Mt
        CC = torch.bmm(b["Ec"], b["Ec"].transpose(1, 2)).masked_fill(~cm[:, None, :], 0)
        cms = (CC.sum(2) - 1) / (Mt - 1).clamp(min=1)
        base = [
            f1,
            f2,
            f3,
            f4,
            f5,
            (f1 < 0.02).float(),
            (f2 <= 0).float(),
            (f5 < 0.02).float(),
            ucos,
            smax,
            stop3,
            smean,
            sdec,
            lmax(1),
            lmax(3),
            lmax(10),
            sarg,
            cm10,
            catsh,
            c5,
            c20,
            cfirst,
            fcat,
            ff1,
            ff2,
            cms,
            (Mt.log() / 5.7).expand(B, Mm),
            ((b["Hb"][:, None] + 1).log() / 5.5).expand(B, Mm),
        ]
        zs = [feed_z(x, cm) for x in [f1, f3, f5, f2, f4, ucos, smax, sdec, cm10]]
        rk = [feed_rank(x, cm) for x in [f1, f3, f5, f2, f4, ucos, smax, sdec, cm10]]
        X = torch.stack(base + zs + rk, 2)
        if s.noM:
            X = torch.cat(
                [X[..., :26], torch.zeros_like(X[..., 26:27]), X[..., 27:]], 2
            )
        if s.noabs:
            keep = torch.ones(X.shape[-1], device=X.device)
            keep[[0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 17]] = 0
            X = X * keep
        for k_, n_ in enumerate(s.xr):
            X = torch.cat(
                [
                    X,
                    torch.nan_to_num(
                        b[f"xr{k_}"], nan=0.0, posinf=15.0, neginf=-15.0
                    ).clamp(-15, 15)
                    * cm[..., None],
                ],
                2,
            )
        for k_, n_ in enumerate(s.xf):
            xx = torch.log1p(b[f"xf{k_}"].clamp(min=0, max=60000.0))
            keys = [2, 6] if n_ == 8 else [2]
            X = torch.cat(
                [
                    X,
                    xx,
                    torch.stack(
                        [
                            f_(xx[..., j_], cm)
                            for j_ in keys
                            for f_ in (feed_z, feed_rank)
                        ],
                        2,
                    ),
                ],
                2,
            )
        if s.cf:
            cx = b["cfx"].clamp(min=0, max=60000.0)
            cx = torch.cat(
                [
                    torch.log1p(cx[..., :3]),
                    cx[..., 3:13].clamp(max=20),
                    cx[..., 13:14] / 10.0,
                    cx[..., 14:16],
                ],
                2,
            )
            ex = [
                feed_z(cx[..., 3], cm),
                feed_rank(cx[..., 3], cm),
                feed_z(cx[..., 8], cm),
                feed_rank(cx[..., 8], cm),
                feed_z(cx[..., 0], cm),
                feed_rank(cx[..., 4], cm),
            ]
            X = torch.cat([X, cx, torch.stack(ex, 2)], 2)
        if s.i2v:
            S2 = b["S2"]
            hv2 = hm & (b["he2"] >= 0)
            cv2 = b["ce2"] >= 0
            ok2 = hv2.any(1, keepdim=True) & cv2
            S2m = S2.masked_fill(~hv2[:, None, :], -2.0)
            mx2, am2 = S2m.max(2)
            z0 = torch.zeros_like(mx2)
            smax2 = torch.where(ok2, mx2, z0)
            n2 = hv2.sum(1).float()[:, None].clamp(min=1)
            smean2 = torch.where(ok2, (S2 * hv2[:, None, :]).sum(2) / n2, z0)
            top32 = torch.where(
                ok2, S2m.topk(min(3, Hm), dim=2).values.clamp(min=-1).mean(2), z0
            )
            w2 = (0.95 ** torch.arange(Hm, device=S2.device).float())[
                None, None, :
            ] * hv2[:, None, :]
            sdec2 = torch.where(ok2, (S2 * w2).sum(2) / w2.sum(2).clamp(min=1e-6), z0)

            def l2(k):
                return torch.where(
                    ok2, S2m[:, :, : min(k, Hm)].max(2).values.clamp(min=-1), z0
                )

            hc2 = (hv2.sum(1).float() / hm.sum(1).float().clamp(min=1))[:, None].expand(
                B, Mm
            )
            cnt5 = ((S2m > 0.5).sum(2)).float() / 10.0
            ex = [
                smax2,
                smean2,
                top32,
                sdec2,
                l2(1),
                l2(3),
                l2(10),
                torch.where(ok2, am2.float() / 128.0, z0 + 1),
                cv2.float(),
                hc2,
                cnt5,
                feed_z(smax2, cm),
                feed_z(sdec2, cm),
                feed_rank(smax2, cm),
            ]
            X = torch.cat([X, torch.stack(ex, 2)], 2)
        if s.kp:
            et = (b["hx"] >> 8) & 255
            es = (b["hx"] >> 16) & 255
            ar = torch.arange(Hm, device=S.device)[None, :].expand(B, Hm)
            grp = (
                torch.stack(
                    [
                        (et == 1) & (es == 1),
                        (et == 1) & (es != 1),
                        (et == 2) | (et == 3),
                        (et >= 4),
                        ar < 10,
                        (ar >= 10) & (ar < 50),
                        ar >= 50,
                    ],
                    1,
                )
                & hv[:, None, :]
            )  # [B,7,H]
            G = grp.float()
            ks = []
            for mu in (0.55, 0.65, 0.75, 0.85, 0.95):
                ks.append(
                    torch.log1p(
                        torch.einsum(
                            "bmh,bgh->bmg",
                            torch.exp(-((S - mu) ** 2) / (2 * 0.05**2)),
                            G,
                        )
                    )
                )
            ks.append(torch.log1p(torch.einsum("bmh,bgh->bmg", (S > 0.98).float(), G)))
            for g_ in range(4):
                gm = grp[:, g_]
                mxg = S.masked_fill(~gm[:, None, :], -2.0).max(2).values
                ks.append(
                    torch.where(gm.any(1, keepdim=True), mxg, torch.zeros_like(mxg))[
                        ..., None
                    ]
                )
            X = torch.cat([X, torch.cat(ks, 2) * cm[..., None]], 2)
        if not s.feedctx:
            X = torch.cat([X[..., :22], torch.zeros_like(X[..., 22:])], 2)
        return X

    def forward(s, b):
        cm = b["cm"]
        hm = b["hm"]
        B, Mm = cm.shape
        Hm = hm.shape[1]
        S = torch.bmm(b["Ec"], b["Eh"].transpose(1, 2))  # raw cosine sims [B,M,H]
        if s.i2v:
            b["S2"] = torch.bmm(b["Ec2"], b["Eh2"].transpose(1, 2)).float()
        with torch.autocast("cuda", enabled=False):
            X = s.numfeat(b, S.float())
        hx = b["hx"]
        ar = torch.arange(Hm, device=cm.device)[None, :].expand(B, Hm)
        h = s.history_tokens(b["Eh"], hx)
        if s.i2v:
            h = h + s.item2(b["Eh2"])
        if s.hpop:
            h = h + s.hp(b["hp"])
        ut = s.user(b["ue"] / 128.0)[:, None, :]
        mem = s.hin(torch.cat([ut, h], 1))
        mm = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=cm.device), hm], 1)
        hmask = mm[:, None, None, :]
        if (
            s.h2c
        ):  # H10: history tokens look at the candidate set before the history encoder
            c0 = s.cin(s.item(b["Ec"]) + s.cat(b["cat"]) + s.num(X.to(mem.dtype)) + ut)
            mem = mem + s.h2c_at(s.h2c_n(mem), c0, cm[:, None, None, :])
        for l in s.hl:
            mem = l(mem, hmask)
        upx = 0
        if s.uprod:  # per-dimension match of the candidate with the user vector and with the mean of the 10 newest history items
            hv_ = hm & (b["he"] >= 0)
            k_ = min(10, Hm)
            mh_ = F.normalize((b["Eh"][:, :k_] * hv_[:, :k_, None]).sum(1), dim=-1)
            un_ = F.normalize(b["ue"], dim=-1)
            upx = s.up(
                (
                    torch.cat([b["Ec"] * un_[:, None, :], b["Ec"] * mh_[:, None, :]], 2)
                    * 11.3
                ).to(mem.dtype)
            )
        c = s.cin(
            upx
            + s.item(b["Ec"])
            + s.cat(b["cat"])
            + s.num(X.to(mem.dtype))
            + ut
            + s.dom.weight[int(b.get("dom", 1))][None, None, :]
            + (s.item2(b["Ec2"]) if s.i2v else 0)
        )
        if s.revealed_token is not None and "revealed_clicks" in b:
            c = c + b["revealed_clicks"].unsqueeze(-1) * s.revealed_token
        if s.history_series:
            mem, mm = pool_history_series(mem, hm, hx & 255)
        cmask = cm[:, None, None, :]
        if s.sign_tokens:
            signed_candidates = F.normalize(b["Ec"].sign(), dim=-1)
            signed_history = F.normalize(b["Eh"].sign(), dim=-1)
            S = torch.bmm(signed_candidates, signed_history.transpose(1, 2))
        Sb = torch.cat(
            [torch.zeros(B, Mm, 1, device=S.device, dtype=S.dtype), S], 2
        )  # [B,M,1+H]
        neg = torch.zeros(
            B, 1, 1, 1 + Hm, device=S.device, dtype=mem.dtype
        ).masked_fill(~mm[:, None, None, :], float("-inf"))
        if s.pbias:
            et_ = (hx >> 8) & 255
            es_ = (hx >> 16) & 255
            rb_ = torch.bucketize(
                ar, torch.tensor([1, 3, 10, 30, 60, 100, 180], device=ar.device)
            )
            gate = (
                s.pb_et(et_.clamp(max=15)) + s.pb_es(es_.clamp(max=31)) + s.pb_rc(rb_)
            ).view(B, Hm, s.nc, s.heads)  # multiplies S per (layer, head)
            same = (
                (b["cat"][:, :, None] == (hx & 255)[:, None, :]) & hm[:, None, :]
            ).float()
            Sf = S.float()
            z1 = torch.zeros(B, 1, Mm, 1, device=S.device)
        for i, l in enumerate(s.cl):
            xmask = (
                (
                    s.alpha[i].to(mem.dtype)[None, :, None, None]
                    * Sb[:, None].to(mem.dtype)
                    + neg
                )
                if s.simbias
                else neg.expand(B, 1, Mm, 1 + Hm)
            )
            if s.pbias:
                w_ = s.pb_w[i].float()
                g_ = (
                    gate[:, :, i, :].permute(0, 2, 1)[:, :, None, :].float()
                )  # [B,heads,1,H]
                pb = (
                    w_[None, :, None, None, 0] * (Sf * Sf)[:, None]
                    + w_[None, :, None, None, 1] * same[:, None]
                    + w_[None, :, None, None, 2] * (Sf * same)[:, None]
                    + g_ * Sf[:, None]
                )
                xmask = xmask + torch.cat([z1.expand(B, s.heads, Mm, 1), pb], 3).to(
                    mem.dtype
                )
            if s.i2v:
                xmask = (
                    xmask
                    + s.alpha2[i].to(mem.dtype)[None, :, None, None]
                    * torch.cat(
                        [
                            torch.zeros(B, Mm, 1, device=S.device, dtype=mem.dtype),
                            b["S2"].to(mem.dtype),
                        ],
                        2,
                    )[:, None]
                )
            c = l(c, cmask, mem, xmask)
        scores = s.out(c).float()
        if s.pairwise_click is not None:
            return s.pairwise_click(c, scores, cm)
        return scores


def list_loss(score, y, cm, bias=None):
    z = score if bias is None else score + bias
    z = z.masked_fill(~cm, -1e4)
    ls = F.log_softmax(z, dim=1)
    npos = y.sum(1).clamp(min=1e-6)
    return (-(ls * y).sum(1) / npos).mean()


_CD = None


def lambda_loss(sc, y, cm, bias=None):
    # LambdaRank-style pairwise logistic loss weighted by |delta NDCG| of swapping a positive with a negative
    global _CD
    if _CD is None or _CD.device != sc.device:
        _CD = torch.cat(
            [
                torch.ones(1, device=sc.device),
                torch.cumsum(
                    1 / torch.log2(torch.arange(1, 400, device=sc.device).float() + 1),
                    0,
                ),
            ]
        )
    z = sc if bias is None else sc + bias
    zm = z.masked_fill(~cm, -1e4)
    rank = zm.detach().argsort(1, descending=True).argsort(1).float() + 1
    disc = 1 / torch.log2(1 + rank)
    yb = y > 0
    idcg = _CD[yb.sum(1).clamp(min=1, max=398).long()]
    diff = z[:, :, None] - z[:, None, :]
    dd = (disc[:, :, None] - disc[:, None, :]).abs() / idcg[:, None, None]
    pair = yb[:, :, None] & (~yb[:, None, :]) & cm[:, None, :] & cm[:, :, None]
    return (F.softplus(-diff) * dd * pair).sum((1, 2)).mean()


def rev_bias(model, pos, cm):
    pm = (pos * cm).max(1, keepdim=True).values
    rev = (pm - pos).clamp(min=0, max=5).long()
    Lb = torch.bucketize(
        pm.squeeze(1) + 1,
        torch.tensor([8.0, 16.0, 28.0, 40.0, 80.0, 160.0, 250.0], device=pos.device),
    )  # 0..7
    tab = torch.cat([model.revtab[:, :5], torch.zeros(8, 1, device=pos.device)], 1)
    return tab[Lb[:, None].expand_as(rev), rev]


def pos_loss(sp, pos, cm, kappa):
    q = ((1 + pos) ** (-kappa)) * cm
    q = q / q.sum(1, keepdim=True).clamp(min=1e-9)
    ls = F.log_softmax(sp.masked_fill(~cm, -1e4), dim=1)
    return (-(ls * q).sum(1)).mean()


def pos_mle(sp, pos, cm, topw=0.0):
    # Plackett-Luce likelihood of the whole production order (ListMLE); topw>0 puts more weight on early ranks
    key = pos.masked_fill(~cm, 1e9)
    order = key.argsort(1)
    s_ = sp.gather(1, order)
    m = cm.gather(1, order)
    s_ = s_.masked_fill(~m, -1e4)
    lcse = torch.flip(torch.logcumsumexp(torch.flip(s_, [1]), 1), [1])
    ll = (s_ - lcse) * m
    if topw > 0:
        w = (
            1.0 / torch.log2(2.0 + torch.arange(sp.shape[1], device=sp.device).float())
        ) ** topw
        w = w[None, :] * m
        return -((ll * w).sum(1) / w.sum(1).clamp(min=1e-6)).mean()
    return -(ll.sum(1) / m.sum(1).clamp(min=1)).mean()


def ndcg_np(score, y, fidx):
    order = np.lexsort((y, -score, fidx))
    ys = y[order]
    f = fidx[order]
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    cnt = np.diff(np.r_[start, len(f)])
    rank = np.arange(len(f)) - np.repeat(start, cnt)
    disc = 1 / np.log2(rank + 2)
    uf, inv = np.unique(f, return_inverse=True)
    nf = len(uf)
    dcg = np.bincount(inv, weights=ys * disc, minlength=nf)
    npos = np.bincount(inv, weights=ys, minlength=nf).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)


@torch.no_grad()
def predict(model, split, budget=120000, bmax=1024, ids=None):
    model.eval()
    out = np.zeros((int(split.coff[-1]), 2), np.float32)
    for ids_ in make_batches(
        split.M, split.H, split.hmax, budget, bmax, False, None, ids=ids
    ):
        b = split.to_dev(split.batch(ids_))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sc = model(b)
        out[b["src"]] = sc[b["cm"]].float().cpu().numpy()
    model.train()
    return out


def eval_all(P, split, ids, lam):
    r = {"c": eval_ndcg(P[:, 0], split, ids), "p": eval_ndcg(P[:, 1], split, ids)}
    for l in [0.25, 0.5, 1.0, 2.0]:
        r[f"s{l}"] = eval_ndcg(P[:, 0] + l * P[:, 1], split, ids)
    r["lam"] = eval_ndcg(P[:, 0] + lam * P[:, 1], split, ids)
    return {k: round(float(v), 5) for k, v in r.items()}


def eval_ndcg(pred, split, ids=None):
    fidx = np.repeat(np.arange(split.N), split.M)
    if ids is not None:
        m = np.isin(fidx, ids)
        return ndcg_np(
            pred[m].astype(np.float64), split.tg[m].astype(np.float64), fidx[m]
        ).mean()
    return ndcg_np(pred.astype(np.float64), split.tg.astype(np.float64), fidx).mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--nh", type=int, default=2)
    ap.add_argument("--nc", type=int, default=3)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--hmax", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--budget", type=int, default=60000)
    ap.add_argument("--bmax", type=int, default=512)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--eval_every", type=int, default=1500)
    ap.add_argument("--max_feeds", type=int, default=0)
    ap.add_argument("--noself", action="store_true")
    ap.add_argument("--nosim", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--emb_cpu", action="store_true")
    ap.add_argument("--warm", type=int, default=500)
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--nfolds", type=int, default=5)
    ap.add_argument("--init", default="")
    ap.add_argument("--predict_test", action="store_true")
    ap.add_argument("--save_last_pred", action="store_true")
    ap.add_argument("--nofeedctx", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--prof", action="store_true")
    ap.add_argument("--i2v", default="")
    ap.add_argument("--cf", action="store_true")
    ap.add_argument("--xf", default="")
    ap.add_argument("--xfr", default="")
    ap.add_argument("--train_eval", type=int, default=0)
    ap.add_argument("--mix_every", type=int, default=0)
    ap.add_argument("--val_budget", type=int, default=20000)
    ap.add_argument("--maxM", type=int, default=0)
    ap.add_argument("--subsample", type=float, default=0.0)
    ap.add_argument("--revbias", action="store_true")
    ap.add_argument("--loss", default="list")
    ap.add_argument("--lw", type=float, default=10.0)
    ap.add_argument("--pos_w", type=float, default=0.0)
    ap.add_argument("--pos_loss", default="soft")
    ap.add_argument("--topw", type=float, default=0.0)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--minM", type=int, default=0)
    ap.add_argument("--ipw", type=float, default=0.0)
    ap.add_argument("--histdrop", type=float, default=0.0)
    ap.add_argument("--itemmlp", action="store_true")
    ap.add_argument("--uprod", action="store_true")
    ap.add_argument("--h2c", action="store_true")
    ap.add_argument("--kp", action="store_true")
    ap.add_argument("--pbias", action="store_true")
    ap.add_argument("--noM", action="store_true")
    ap.add_argument("--noabs", action="store_true")
    ap.add_argument("--hpop", action="store_true")
    ap.add_argument("--droplast", type=float, default=0.0)
    ap.add_argument("--colddrop", type=float, default=0.0)
    ap.add_argument("--cd_parts", default="covis,ist2,cf")
    ap.add_argument("--days", default="")
    ap.add_argument("--pl", default="")
    ap.add_argument("--pl_teacher", default="teacher")
    ap.add_argument("--pl_every", type=int, default=0)
    ap.add_argument("--pl_T", type=float, default=1.0)
    ap.add_argument("--pl_w", type=float, default=1.0)
    ap.add_argument("--pl_valday", type=int, default=-1)
    ap.add_argument("--dw", type=float, default=0.0)
    ap.add_argument("--dw_steps", type=int, default=1200)
    ap.add_argument(
        "--dw_clip", type=float, default=3.0
    )  # reweight train candidates towards the val/test (shuffled pool) regime
    ap.add_argument("--set_completion", action="store_true")
    ap.add_argument("--profile_pretrain", action="store_true")
    ap.add_argument("--sign_tokens", action="store_true")
    ap.add_argument("--semantic_position", action="store_true")
    ap.add_argument("--pairwise_click", action="store_true")
    ap.add_argument("--history_series", action="store_true")
    ap.add_argument("--distill-targets", type=Path)
    ap.add_argument("--distill-weight", type=float, default=0.0)
    ap.add_argument("--distill-temperature", type=float, default=2.0)
    ap.add_argument(
        "--distill-heads", choices=("click", "position", "both"), default="both"
    )
    a = ap.parse_args()
    if a.distill_weight < 0 or not math.isfinite(a.distill_weight):
        ap.error("distill-weight must be finite and nonnegative")
    if a.distill_weight and (
        a.train_split != "train"
        or a.distill_targets is None
        or not math.isfinite(a.distill_temperature)
        or a.distill_temperature <= 0
    ):
        ap.error(
            "distillation requires train, distill-targets and a positive finite temperature"
        )
    dev = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = f"{W2}/runs_nn7d/{a.name}"
    os.makedirs(out, exist_ok=True)
    E2 = None
    i2d = 0
    MOPT = dict(
        uprod=a.uprod,
        itemmlp=a.itemmlp,
        h2c=a.h2c,
        kp=a.kp,
        pbias=a.pbias,
        noM=a.noM,
        noabs=a.noabs,
        hpop=a.hpop,
    )
    OPT.update(MOPT)
    MOPT.update(
        pairwise_click=a.pairwise_click,
        history_series=a.history_series,
        sign_tokens=a.sign_tokens,
    )
    MOPT["set_completion"] = a.set_completion
    if a.i2v:
        E2 = torch.from_numpy(np.load(f"{D}/i2v/{a.i2v}.npy")).to(dev)
        i2d = E2.shape[1]
        print("i2v", tuple(E2.shape), flush=True)
    t0 = time.time()
    va = Split("val", dev, a.hmax, E2=E2, cf=a.cf, xf=a.xf, xfr=a.xfr)
    tr = (
        va
        if a.train_split == "val"
        else Split(
            "train",
            dev,
            a.hmax,
            emb_gpu=not a.emb_cpu,
            E2=E2,
            cf=a.cf,
            xf=a.xf,
            xfr=a.xfr,
        )
    )
    print("loaded", round(time.time() - t0), flush=True)
    model = Ranker(
        a.d,
        a.heads,
        a.nh,
        a.nc,
        a.drop,
        a.hmax,
        not a.noself,
        not a.nosim,
        not a.nofeedctx,
        i2d,
        a.cf,
        [x.shape[1] for x in va.xfs],
        [x.shape[1] for x in va.xrs],
        MOPT,
    ).to(dev)
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, flush=True)
    ids = None
    eval_ids = None
    if a.train_split == "val":
        uid = np.load(f"{D}/val/user_id.npy").astype(np.int64)
        fid = np.load(f"{D}/val/feed_id.npy").astype(np.int64)
        key = np.where(uid > 0, uid, 10**9 + fid)
        fold = (
            (key * 2654435761 % 1000003) % a.nfolds
            if a.nfolds > 0
            else (lambda d_: (d_ > d_.min() + 1).astype(np.int64))(
                (np.load(f"{D}/val/ts.npy").astype(np.int64) + 3 * 3600) // 86400
            )
        )
        if a.fold >= 0:
            ids = np.flatnonzero(fold != a.fold)
            eval_ids = np.flatnonzero(fold == a.fold)
        else:
            ids = np.arange(va.N)
    else:
        vmix = None
        if a.mix_every > 0:
            uid = np.load(f"{D}/val/user_id.npy").astype(np.int64)
            fid = np.load(f"{D}/val/feed_id.npy").astype(np.int64)
            key = np.where(uid > 0, uid, 10**9 + fid)
            fold = (
                (key * 2654435761 % 1000003) % a.nfolds
                if a.nfolds > 0
                else (lambda d_: (d_ > d_.min() + 1).astype(np.int64))(
                    (np.load(f"{D}/val/ts.npy").astype(np.int64) + 3 * 3600) // 86400
                )
            )
            if a.fold >= 0:
                vmix = np.flatnonzero(fold != a.fold)
                eval_ids = np.flatnonzero(fold == a.fold)
            else:
                vmix = np.arange(va.N)

            def vgen():
                while True:
                    for ids_ in make_batches(
                        va.M, va.H, a.hmax, a.val_budget, a.bmax, True, rng, ids=vmix
                    ):
                        yield ids_

            vit = vgen()
        base = np.arange(tr.N)
        if a.minM:
            base = base[tr.M[base] >= a.minM]
        if a.maxM:
            base = base[tr.M[base] <= a.maxM]
        if a.days:
            dd_ = (tr.ts.astype(np.int64) + 3 * 3600) // 86400 * 86400
            dom_ = np.array(
                [int(time.strftime("%d", time.gmtime(int(x)))) for x in np.unique(dd_)]
            )
            mp_ = dict(zip(np.unique(dd_).tolist(), dom_.tolist()))
            dset = set(int(x) for x in a.days.split(","))
            keep = np.array([mp_[int(x)] in dset for x in dd_[base]])
            base = base[keep]
            print("days", sorted(dset), "feeds", len(base), flush=True)
        if a.max_feeds and a.max_feeds < len(base):
            base = np.sort(rng.choice(base, a.max_feeds, replace=False))
        ids = base
        if a.subsample > 0:
            tr.sub = a.subsample
        if a.colddrop > 0:
            tr.colddrop = a.colddrop
            tr.cd_parts = a.cd_parts
        if a.droplast > 0:
            tr.droplast = a.droplast
        if a.histdrop > 0:
            tr.histdrop = a.histdrop
    if a.distill_weight:
        tr.distill_targets = np.load(a.distill_targets, mmap_mode="r")
        if (
            tr.distill_targets.shape != (tr.coff[-1], 2)
            or tr.distill_targets.dtype != np.float16
        ):
            raise ValueError("Expected float16 teacher scores in train candidate order")
        feed_index = a.distill_targets.with_name("feed_ids.npy")
        a.distill_targets = str(a.distill_targets)
        if feed_index.exists() and not np.array_equal(np.load(feed_index), ids):
            raise ValueError("Benchmark targets only cover the recorded feed IDs")
    print("train feeds", len(ids), flush=True)
    dom = None
    if a.dw != 0 and a.train_split == "train":
        # Domain model on the 46 base numeric features: P(candidate comes from a train feed) vs a test feed (unlabeled, pool regime).
        # Only the within-feed variation of its logit is used: pool-like candidates get a larger weight in the listwise loss.
        te_d = Split("test", dev, a.hmax, E2=E2, cf=a.cf, xf=a.xf, xfr=a.xfr)
        dom = nn.Sequential(
            nn.Linear(46, 256),
            nn.GELU(),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        ).to(dev)
        dopt = torch.optim.AdamW(dom.parameters(), lr=2e-3, weight_decay=0.01)

        def dfeat(b):
            with torch.no_grad():
                S_ = torch.bmm(b["Ec"], b["Eh"].transpose(1, 2))
                return model.numfeat(b, S_.float())[..., :46]

        def dlogit(b):
            lg = dom(dfeat(b)).squeeze(-1)
            cm = b["cm"]
            mu = (lg * cm).sum(1, keepdim=True) / cm.sum(1, keepdim=True).clamp(min=1)
            return (lg - mu) * cm

        r2 = np.random.default_rng(a.seed + 1)
        tb = make_batches(
            tr.M,
            tr.H,
            a.hmax,
            2 * a.val_budget,
            a.bmax,
            True,
            r2,
            ids=r2.choice(ids, min(len(ids), 200000), replace=False),
        )
        sb = make_batches(te_d.M, te_d.H, a.hmax, 2 * a.val_budget, a.bmax, True, r2)
        t_d = time.time()
        for i_ in range(a.dw_steps):
            b1 = tr.to_dev(tr.batch(tb[i_ % len(tb)]))
            b0 = te_d.to_dev(te_d.batch(sb[i_ % len(sb)]))
            l1 = dom(dfeat(b1)).squeeze(-1)
            l0 = dom(dfeat(b0)).squeeze(-1)
            loss_d = (F.softplus(-l1) * b1["cm"]).sum() / b1["cm"].sum() + (
                F.softplus(l0) * b0["cm"]
            ).sum() / b0["cm"].sum()
            dopt.zero_grad(set_to_none=True)
            loss_d.backward()
            dopt.step()
            if i_ % 200 == 0 or i_ == a.dw_steps - 1:
                print(
                    "dom step",
                    i_,
                    "loss",
                    round(loss_d.item(), 4),
                    "acc train",
                    round(float(((l1 > 0) * b1["cm"]).sum() / b1["cm"].sum()), 3),
                    "acc test",
                    round(float(((l0 < 0) * b0["cm"]).sum() / b0["cm"].sum()), 3),
                    round(time.time() - t_d),
                    flush=True,
                )
        for p_ in dom.parameters():
            p_.requires_grad_(False)
        with torch.no_grad():  # diagnostics: how the within-feed logit relates to clicks on val, and its spread on train / val
            sv_ = []
            for ids_ in make_batches(
                va.M, va.H, a.hmax, 2 * a.val_budget, a.bmax, False, None
            )[:60]:
                vb = va.to_dev(va.batch(ids_))
                lg = dlogit(vb)
                cm = vb["cm"]
                y_ = vb["y"]
                sv_.append(
                    (
                        float((lg * y_).sum() / y_.sum().clamp(min=1)),
                        float(lg[cm].std()),
                    )
                )
            b1 = tr.to_dev(tr.batch(tb[0]))
            lt = dlogit(b1)
            y1 = b1["y"]
            print(
                "dom diag: val mean centred logit of clicked candidates",
                round(float(np.mean([x[0] for x in sv_])), 4),
                "(0 = no relation; negative = clicks are on pool-like items) | within-feed std val",
                round(float(np.mean([x[1] for x in sv_])), 3),
                "train",
                round(float(lt[b1["cm"]].std()), 3),
                "| train clicked mean",
                round(float((lt * y1).sum() / y1.sum()), 4),
                flush=True,
            )
        del te_d
    if a.pl_every > 0:
        plsp = []
        for sn in a.pl.split(","):
            sp_ = (
                va
                if sn == "val"
                else Split(sn, dev, a.hmax, E2=E2, cf=a.cf, xf=a.xf, xfr=a.xfr)
            )
            sp_.teacher = np.load(f"{D2}/feat/{sn}_{a.pl_teacher}.npy").astype(
                np.float32
            )
            pid = np.arange(sp_.N)
            if sn == "val" and a.pl_valday >= 0:
                vday = (sp_.ts.astype(np.int64) + 3 * 3600) // 86400
                pid = np.flatnonzero((vday > vday.min() + 1).astype(int) == a.pl_valday)
            plsp.append((sp_, pid))
            print("pl pool", sn, len(pid), flush=True)

        def plgen():
            while True:
                for sp_, pid in plsp:
                    for ids_ in make_batches(
                        sp_.M, sp_.H, a.hmax, a.val_budget, a.bmax, True, rng, ids=pid
                    )[:50]:
                        yield sp_, ids_

        plit = plgen()
    if a.profile_pretrain:
        import logging

        logging.basicConfig(level=logging.INFO, format="%(message)s")
        train_users = np.load(Path(D) / "train" / "user_id.npy", mmap_mode="r")
        pretrain_profile(model, tr, ids, train_users, a.seed, Path(out))
        for module in model.history_parts():
            module.requires_grad_(False)
    muon_p = [
        p
        for n, p in model.named_parameters()
        if p.ndim == 2
        and min(p.shape) >= 16
        and "revtab" not in n
        and "out." not in n
        and "cat" not in n
        and "pb_" not in n
        and "dom" not in n
        and "et" not in n
        and "es" not in n
        and "rc" not in n
    ]
    muon_ids = {id(p) for p in muon_p}
    dec = [
        p
        for n, p in model.named_parameters()
        if p.ndim >= 2 and id(p) not in muon_ids and n != "revtab"
    ]
    nodec = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt_m = torch.optim.Muon(muon_p, lr=a.lr * 4.0, weight_decay=0.01, momentum=0.95)
    opt = torch.optim.AdamW(
        [
            {"params": dec, "weight_decay": 0.01, "m": 1.0},
            {"params": nodec, "weight_decay": 0, "m": 1.0},
            {"params": [model.revtab], "weight_decay": 0, "m": 30.0},
        ],
        lr=a.lr,
        betas=(0.9, 0.98),
    )
    print(
        "MUON_INIT",
        len(muon_p),
        "matrices lr_m=",
        a.lr * 4.0,
        "adam_lr=",
        a.lr,
        flush=True,
    )
    step = 0
    best = -1
    est_steps = None
    ft = a.train_split == "val"
    ema = None
    best_ema = -1
    if a.ema > 0:
        import copy

        ema = copy.deepcopy(model).eval()
        for p_ in ema.parameters():
            p_.requires_grad_(False)
    if a.init:
        ck = torch.load(a.init, map_location=dev)
        sd_ = ck["model"]
        msd_ = model.state_dict()
        for k_ in list(
            sd_
        ):  # new trailing input features (--kp): pad the first numeric layer with zero columns
            if k_ in msd_ and sd_[k_].shape != msd_[k_].shape:
                w_ = torch.zeros_like(msd_[k_])
                sl_ = tuple(
                    slice(0, min(x_, y_))
                    for x_, y_ in zip(sd_[k_].shape, msd_[k_].shape)
                )
                w_[sl_] = sd_[k_][sl_]
                sd_[k_] = w_
                print("init: padded", k_, tuple(w_.shape), flush=True)
        model.load_state_dict(sd_, strict=False)
        (ema.load_state_dict(model.state_dict()) if ema is not None else None)
        print("init from", a.init, "(+ema synced)", flush=True)
        p = predict(model, va)
        print(json.dumps({"step": 0, **eval_all(p, va, eval_ids, a.lam)}), flush=True)
    ft = a.train_split == "val"
    if ft:
        with torch.no_grad():
            model.lam.fill_(a.lam)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print("resumed", step, flush=True)
        if a.distill_weight:
            best, best_ema = ck["best"], ck["best_ema"]
            if ema is not None:
                ema.load_state_dict(ck["ema"])
            torch.set_rng_state(ck["cpu_rng"].cpu())
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
            print("restored distillation checkpoint", step, best, best_ema, flush=True)
            del ck
    nep = math.ceil(a.epochs)
    log = open(f"{out}/log.jsonl", "a")
    tl = 0
    tn = 0
    t1 = time.time()
    skip = step
    for ep in range(nep):
        batches = make_batches(tr.M, tr.H, a.hmax, a.budget, a.bmax, True, rng, ids=ids)
        if est_steps is None:
            est_steps = int(len(batches) * a.epochs)
            print("batches/epoch", len(batches), "total", est_steps, flush=True)
        if skip >= len(batches):
            skip -= len(batches)
            continue
        if skip:
            batches = batches[skip:]
            skip = 0
        _tw = _tg = _td = 0.0
        _t = time.time()
        for b in Prefetch(
            tr,
            batches,
            workers=a.workers,
            depth=3 * a.workers,
            ordered=bool(a.distill_weight),
        ):
            _t1 = time.time()
            _tw += _t1 - _t
            b = tr.to_dev(b)
            if a.prof:
                torch.cuda.synchronize()
            _t2 = time.time()
            _td += _t2 - _t1
            lr = (
                a.lr
                * min(1.0, (step + 1) / a.warm)
                * (
                    0.5 * (1 + math.cos(math.pi * min(1.0, step / est_steps))) * 0.98
                    + 0.02
                )
            )
            for g in opt.param_groups:
                g["lr"] = lr * g["m"]
            for g in opt_m.param_groups:
                g["lr"] = lr * 4.0
            if a.profile_pretrain and step == (est_steps + 1) // 2:
                for module in model.history_parts():
                    module.requires_grad_(True)
                print("unfroze history encoder at step", step, flush=True)
            if a.set_completion:
                b["revealed_clicks"] = revealed_clicks(
                    b["y"], b["cm"], a.seed + int(b["ids"][0])
                )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(b)
            sc = o[..., 0]
            sp = o[..., 1]
            y = b["y"]
            if ft:
                loss = list_loss(sc + model.lam * sp, y, b["cm"])
            else:
                bias = (-a.eta * torch.log1p(b["pos"])) if a.eta != 0 else None
                if a.revbias:
                    rb = rev_bias(model, b["pos"], b["cm"])
                    bias = rb if bias is None else bias + rb
                if a.ipw != 0:
                    y = y * (1 + b["pos"]) ** a.ipw
                if dom is not None:
                    with torch.no_grad():
                        lw = (-a.dw * dlogit(b)).clamp(-a.dw_clip, a.dw_clip) * b["cm"]
                    bias = lw if bias is None else bias + lw
                    y = y * torch.exp(lw)
                if a.set_completion:
                    available = b["cm"] & ~b["revealed_clicks"]
                    loss = list_loss(sc, y * available, available, bias)
                elif a.loss == "list":
                    loss = list_loss(sc, y, b["cm"], bias)
                elif a.loss == "lambda":
                    loss = lambda_loss(sc, y, b["cm"], bias) * a.lw
                elif a.loss == "listlambda":
                    loss = (
                        list_loss(sc, y, b["cm"], bias)
                        + lambda_loss(sc, y, b["cm"], bias) * a.lw
                    )
                elif a.loss == "bce":
                    z = sc if bias is None else sc + bias
                    loss = (
                        (
                            F.binary_cross_entropy_with_logits(
                                z, (y > 0).float(), reduction="none"
                            )
                            * b["cm"]
                        ).sum()
                        / b["cm"].sum()
                        * 20.0
                    )
                elif a.loss == "both":
                    z = sc if bias is None else sc + bias
                    loss = (
                        list_loss(sc, y, b["cm"], bias)
                        + (
                            F.binary_cross_entropy_with_logits(
                                z, (y > 0).float(), reduction="none"
                            )
                            * b["cm"]
                        ).sum()
                        / b["cm"].sum()
                        * 20.0
                    )
                if a.semantic_position:
                    target = semantic_position_target(b["Ec"], y, b["cm"], b["pos"])
                    loss = loss + a.pos_w * list_loss(sp, target, b["cm"])
                elif a.pos_w > 0:
                    loss = loss + a.pos_w * (
                        pos_loss(sp, b["pos"], b["cm"], a.kappa)
                        if a.pos_loss == "soft"
                        else pos_mle(sp, b["pos"], b["cm"], a.topw)
                    )
                if a.distill_weight:
                    soft_loss = distillation_loss(
                        o,
                        b["distill_targets"],
                        b["cm"],
                        None,
                        a.distill_temperature,
                        a.distill_heads,
                        a.pos_w,
                    )
                    loss = loss + a.distill_weight * soft_loss
            opt.zero_grad(set_to_none=True)
            opt_m.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt_m.step()
            tl += loss.item()
            tn += 1
            step += 1
            if ema is not None:
                d_ = min(a.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.lerp_(pm.detach(), 1 - d_)
            if a.mix_every > 0 and (not ft) and step % a.mix_every == 0:
                vb = va.to_dev(va.batch(next(vit)))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(vb)
                vl = list_loss(o[..., 0] + a.lam * o[..., 1], vb["y"], vb["cm"])
                opt.zero_grad(set_to_none=True)
                vl.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if a.pl_every > 0 and step % a.pl_every == 0:
                sp_, ids_ = next(plit)
                vb = sp_.to_dev(sp_.batch(ids_))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(vb)
                tz = vb["yt"]
                okm = vb["cm"] & ~torch.isnan(tz)
                q = torch.softmax((tz / a.pl_T).masked_fill(~okm, -1e4), 1) * okm
                vl = a.pl_w * list_loss(o[..., 0] + a.lam * o[..., 1], q, vb["cm"])
                opt.zero_grad(set_to_none=True)
                vl.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if a.prof:
                torch.cuda.synchronize()
            _t = time.time()
            _tg += _t - _t2
            if step % 200 == 0:
                print(
                    step,
                    est_steps,
                    "loss",
                    round(tl / tn, 4),
                    "lr",
                    round(lr, 6),
                    "t",
                    round(time.time() - t1),
                    (
                        f"| per-step ms: wait_loader {1000 * _tw / 200:.0f} to_gpu {1000 * _td / 200:.0f} model {1000 * _tg / 200:.0f} feeds/batch {len(b['ids'])}"
                        if a.prof
                        else ""
                    ),
                    flush=True,
                )
                _tw = _tg = _td = 0.0
            if step % a.eval_every == 0 or step >= est_steps:
                p = predict(model, va)
                lam_ = float(model.lam) if ft else a.lam
                ev = eval_all(p, va, eval_ids, lam_)
                nd = ev["lam"]
                rec = {
                    "step": step,
                    "loss": round(tl / tn, 4),
                    "val_ndcg": nd,
                    **ev,
                    "lamv": round(lam_, 3),
                    "t": round(time.time() - t1),
                }
                print(json.dumps(rec), flush=True)
                (
                    print(
                        "revtab",
                        model.revtab.detach().cpu().numpy().round(2).tolist(),
                        flush=True,
                    )
                    if a.revbias
                    else None
                )
                log.write(json.dumps(rec) + "\n")
                log.flush()
                tl = 0
                tn = 0
                if not a.distill_weight:
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "opt": opt.state_dict(),
                            "step": step,
                            "args": vars(a),
                        },
                        f"{out}/last.pt",
                    )
                if a.save_last_pred:
                    np.save(f"{out}/val_pred_last.npy", p)
                if nd > best:
                    best = nd
                    np.save(f"{out}/val_pred_best.npy", p)
                    torch.save(
                        {"model": model.state_dict(), "step": step, "args": vars(a)},
                        f"{out}/best.pt",
                    )
                if ema is not None:
                    pe_ = predict(ema, va)
                    ne = eval_all(pe_, va, eval_ids, lam_)["lam"]
                    print(json.dumps({"step": step, "ema_val_ndcg": ne}), flush=True)
                    if ne > best_ema:
                        best_ema = ne
                        np.save(f"{out}/val_pred_ema.npy", pe_)
                        torch.save(
                            {"model": ema.state_dict(), "step": step, "args": vars(a)},
                            f"{out}/ema.pt",
                        )
                if a.distill_weight:
                    state = {
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "step": step,
                        "args": {**vars(a), "distill_targets": str(a.distill_targets)},
                        "ema": ema.state_dict() if ema is not None else None,
                        "best": best,
                        "best_ema": best_ema,
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(),
                    }
                    torch.save(state, f"{out}/last.tmp.pt")
                    os.replace(f"{out}/last.tmp.pt", f"{out}/last.pt")
            if step >= est_steps:
                break
        if step >= est_steps:
            break
    print("done best", best, flush=True)
    tr.droplast = 0
    tr.colddrop = 0.0
    tr.histdrop = 0
    if a.train_eval and a.train_split == "train":
        used = np.zeros(tr.N, bool)
        used[ids if ids is not None else np.arange(tr.N)] = True
        cand = np.flatnonzero(~used)
        if len(cand) >= a.train_eval:
            hid = np.sort(
                np.random.default_rng(99).choice(cand, a.train_eval, replace=False)
            )
            P_ = predict(model, tr, ids=hid)
            fx = np.repeat(np.arange(tr.N), tr.M)
            mk = np.isin(fx, hid)
            for nm_, sc_ in [
                ("c", P_[mk, 0]),
                ("c+lam*p", P_[mk, 0] + a.lam * P_[mk, 1]),
            ]:
                print(
                    "train-holdout ndcg",
                    nm_,
                    round(
                        float(
                            ndcg_np(
                                sc_.astype(np.float64),
                                np.asarray(tr.tg[np.flatnonzero(mk)]).astype(
                                    np.float64
                                ),
                                fx[mk],
                            ).mean()
                        ),
                        5,
                    ),
                    flush=True,
                )
            nd_ = ndcg_np(
                (P_[mk, 0] + a.lam * P_[mk, 1]).astype(np.float64),
                np.asarray(tr.tg[np.flatnonzero(mk)]).astype(np.float64),
                fx[mk],
            )
            wk_ = ((((tr.ts[hid].astype(np.int64) + 3 * 3600) // 86400) + 3) % 7) >= 5
            np.save(
                f"{out}/train_holdout_ndcg.npy",
                np.stack([hid.astype(np.float64), nd_, wk_.astype(np.float64)], 1),
            )
            print(
                "train-holdout c+lam*p weekend",
                round(float(nd_[wk_].mean()), 5),
                "weekday",
                round(float(nd_[~wk_].mean()), 5),
                "n_weekend",
                int(wk_.sum()),
                flush=True,
            )
    if a.predict_test:
        te = Split("test", dev, a.hmax, E2=E2, cf=a.cf, xf=a.xf, xfr=a.xfr)
        for tag in (
            ["last"]
            if a.train_split == "val"
            else (["best", "last"] + (["ema"] if a.ema > 0 else []))
        ):
            ck = torch.load(f"{out}/{tag}.pt", map_location=dev)
            model.load_state_dict(ck["model"], strict=False)
            np.save(f"{out}/test_pred_{tag}.npy", predict(model, te))
            if tag == "last":
                np.save(f"{out}/val_pred_last.npy", predict(model, va))
        print("test predicted", flush=True)
