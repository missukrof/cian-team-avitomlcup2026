# Self-supervised "next recommendation click" model over histories (SASRec-style, content item features, in-batch negatives).
# Positives: history events with type=1, source=1 (past clicks from this very feed product), ~60 per history, 120M+ in train
# versus ~6M feed targets. Trained only on single-feed users (no label leak through later histories).
# Zero-shot check: score val candidates with the user state after the full history -> NDCG on val.
import sys, os, json, time, math, argparse, threading, queue
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

D = "work/fresh_1113/data"
RAW = "work/avito_jupyter_bundle/work/data/competition"
W = "work/fresh_1113"
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--d", type=int, default=256)
ap.add_argument("--nl", type=int, default=4)
ap.add_argument("--heads", type=int, default=8)
ap.add_argument("--bs", type=int, default=384)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--epochs", type=float, default=3.0)
ap.add_argument("--L", type=int, default=256)
ap.add_argument("--maxpos", type=int, default=8192)
ap.add_argument("--eval_every", type=int, default=1000)
ap.add_argument("--targets", default="rec")
ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--max_feeds", type=int, default=0)
a = ap.parse_args()
dev = "cuda"
torch.manual_seed(0)
rng = np.random.default_rng(0)
out = f"{W}/runs/{a.name}"
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True


def table(split):
    meta = json.load(open(f"{RAW}/{split}/item_embeddings/data.meta"))
    return torch.from_numpy(
        np.ascontiguousarray(
            np.memmap(
                f"{RAW}/{split}/item_embeddings/data.memmap",
                dtype=np.int8,
                mode="r",
                shape=tuple(meta["shape"]),
            )
        )
    ).to(dev)


class Hist:
    def __init__(s, split):
        L_ = lambda n: np.load(f"{D}/{split}/{n}.npy", mmap_mode="r")
        s.H = np.array(L_("H")).astype(np.int64)
        s.hoff = np.r_[0, np.cumsum(s.H)]
        s.he = L_("h_emb")
        s.hc = L_("h_cat")
        s.ht = L_("h_etype")
        s.hs = L_("h_esrc")

    def batch(s, ids, L):
        B = len(ids)
        Hb = np.minimum(s.H[ids], L)
        e = np.full((B, L), -1, np.int64)
        c = np.zeros((B, L), np.int64)
        t = np.zeros((B, L), np.int64)
        r = np.zeros((B, L), np.int64)
        for k, i in enumerate(ids):
            h = Hb[k]
            if h == 0:
                continue
            sl = slice(
                s.hoff[i], s.hoff[i] + h
            )  # stored most-recent-first -> reverse to chronological
            e[k, :h] = np.asarray(s.he[sl])[::-1]
            c[k, :h] = np.asarray(s.hc[sl])[::-1]
            t[k, :h] = np.asarray(s.ht[sl])[::-1]
            r[k, :h] = np.asarray(s.hs[sl])[::-1]
        return {
            k_: torch.from_numpy(v) for k_, v in dict(e=e, c=c, t=t, r=r, h=Hb).items()
        }


class Model(nn.Module):
    def __init__(s, d, nl, heads, L, drop):
        super().__init__()
        s.item = nn.Linear(128, d)
        s.cat = nn.Embedding(64, d)
        s.et = nn.Embedding(16, d)
        s.es = nn.Embedding(32, d)
        s.pos = nn.Embedding(L, d)
        s.inn = nn.LayerNorm(d)
        s.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d,
                heads,
                4 * d,
                drop,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            ),
            nl,
        )
        s.u = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        s.v = nn.Sequential(nn.Linear(128, d), nn.GELU(), nn.Linear(d, d))
        s.vcat = nn.Embedding(64, d)
        s.tau = nn.Parameter(torch.tensor(3.0))

    def users(s, E, b):  # causal states for every position
        e = b["e"]
        m = e >= 0
        x = F.normalize(E[e.clamp(min=0)].float(), dim=-1) * m[..., None]
        Lc = e.shape[1]
        h = s.inn(
            s.item(x)
            + s.cat(b["c"])
            + s.et(b["t"])
            + s.es(b["r"])
            + s.pos(torch.arange(Lc, device=e.device))[None]
        )
        cm = torch.triu(torch.ones(Lc, Lc, device=e.device, dtype=torch.bool), 1)
        h = s.enc(h, mask=cm, src_key_padding_mask=~m)
        return F.normalize(s.u(h), dim=-1)

    def items(s, E, idx, cat):
        return F.normalize(
            s.v(F.normalize(E[idx.clamp(min=0)].float(), dim=-1)) + s.vcat(cat), dim=-1
        )


tr = Hist("train")
Etr = table("train")
uid = np.load(f"{D}/train/user_id.npy").astype(np.int64)
allu = np.concatenate(
    [
        np.load(f"{D}/{s_}/user_id.npy").astype(np.int64)
        for s_ in ["train", "val", "test"]
    ]
)
uu, cn = np.unique(allu[allu > 0], return_counts=True)
ids = np.flatnonzero(np.isin(uid, uu[cn == 1]) & (tr.H >= 8))
if a.max_feeds:
    ids = ids[: a.max_feeds]
print("train histories", len(ids), flush=True)
va = Hist("val")
Eva = table("val")
Mv = np.load(f"{D}/val/M.npy").astype(np.int64)
coff = np.r_[0, np.cumsum(Mv)]
ce = np.load(f"{D}/val/c_emb.npy").astype(np.int64)
cc = np.load(f"{D}/val/c_cat.npy").astype(np.int64)
yv = np.load(f"{D}/val/c_target.npy").astype(np.float64)
fidx = np.repeat(np.arange(len(Mv)), Mv)


def ndcg(score):
    order = np.lexsort((yv, -score, fidx))
    ys = yv[order]
    start = coff[:-1]
    rank = np.arange(len(yv)) - np.repeat(start, Mv)
    disc = 1 / np.log2(rank + 2)
    nf = len(Mv)
    dcg = np.bincount(fidx, weights=ys * disc, minlength=nf)
    npos = np.bincount(fidx, weights=ys, minlength=nf).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    return float(np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0).mean())


model = Model(a.d, a.nl, a.heads, a.L, a.drop).to(dev)
print("params", sum(p.numel() for p in model.parameters()) / 1e6, flush=True)


@torch.no_grad()
def score_split(hist, E, M_, coff_, ce_, cc_, bs=512):
    model.eval()
    out_ = np.zeros(int(coff_[-1]), np.float32)
    for i in range(0, len(M_), bs):
        fi = np.arange(i, min(len(M_), i + bs))
        b = {k: v.to(dev) for k, v in hist.batch(fi, a.L).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            U = model.users(E, b)
        last = (b["h"] - 1).clamp(min=0)
        u = U[torch.arange(len(fi), device=dev), last].float() * (b["h"] > 0)[:, None]
        rows = np.concatenate([np.arange(coff_[j], coff_[j + 1]) for j in fi])
        own = np.repeat(np.arange(len(fi)), M_[fi])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            V = model.items(
                E,
                torch.from_numpy(ce_[rows]).to(dev),
                torch.from_numpy(cc_[rows]).to(dev),
            ).float()
        out_[rows] = (V * u[torch.from_numpy(own).to(dev)]).sum(-1).cpu().numpy()
    model.train()
    return out_


steps_per_epoch = len(ids) // a.bs
total = int(steps_per_epoch * a.epochs)
print("steps", total, flush=True)
opt = torch.optim.AdamW(
    model.parameters(), lr=a.lr, weight_decay=0.05, betas=(0.9, 0.98)
)


def gen():
    while True:
        p = rng.permutation(ids)
        for i in range(0, len(p) - a.bs + 1, a.bs):
            yield np.sort(p[i : i + a.bs])


q = queue.Queue(24)
g = gen()
lock = threading.Lock()


def work():
    while True:
        with lock:
            bi = next(g)
        q.put(tr.batch(bi, a.L))


for _ in range(a.workers):
    threading.Thread(target=work, daemon=True).start()
t0 = time.time()
tl = 0
tn = 0
best = 0
log = open(f"{out}/log.jsonl", "a")
for step in range(1, total + 1):
    b = {k: v.to(dev, non_blocking=True) for k, v in q.get().items()}
    lr = (
        a.lr
        * min(1, step / 500)
        * (0.5 * (1 + math.cos(math.pi * step / total)) * 0.97 + 0.03)
    )
    for gq in opt.param_groups:
        gq["lr"] = lr
    e = b["e"]
    nxt_ok = (
        (e[:, 1:] >= 0)
        & (
            (b["t"][:, 1:] == 1) & (b["r"][:, 1:] == 1)
            if a.targets == "rec"
            else (b["t"][:, 1:] == 1)
        )
        & (e[:, :-1] >= 0)
    )
    pb, pi = torch.nonzero(nxt_ok, as_tuple=True)
    if len(pb) > a.maxpos:
        sel = torch.randperm(len(pb), device=dev)[: a.maxpos]
        pb, pi = pb[sel], pi[sel]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        U = model.users(Etr, b)[pb, pi]
        tgt = e[pb, pi + 1]
        V = model.items(Etr, tgt, b["c"][pb, pi + 1])
        lg = (U.float() @ V.float().T) * model.tau.exp().clamp(max=100)
        same = (tgt[:, None] == tgt[None, :]) & ~torch.eye(
            len(tgt), dtype=torch.bool, device=dev
        )
        lg = lg.masked_fill(same, -1e4)
        loss = F.cross_entropy(lg, torch.arange(len(tgt), device=dev))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    tl += loss.item()
    tn += 1
    if step % 100 == 0:
        print(
            step,
            total,
            "loss",
            round(tl / tn, 4),
            "positions",
            len(pb),
            "tau",
            round(float(model.tau.exp()), 1),
            "t",
            round(time.time() - t0),
            flush=True,
        )
    if step % a.eval_every == 0 or step == total:
        sv = score_split(va, Eva, Mv, coff, ce, cc)
        nd = ndcg(sv.astype(np.float64))
        rec = {
            "step": step,
            "loss": round(tl / tn, 4),
            "val_ndcg_zero_shot": round(nd, 5),
            "t": round(time.time() - t0),
        }
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        tl = 0
        tn = 0
        if nd > best:
            best = nd
            np.save(f"{out}/val_score.npy", sv)
            torch.save(
                {"model": model.state_dict(), "args": vars(a), "step": step},
                f"{out}/best.pt",
            )
print("done best", best, flush=True)
