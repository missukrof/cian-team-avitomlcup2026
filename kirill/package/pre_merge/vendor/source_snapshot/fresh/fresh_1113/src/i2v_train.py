# Skip-gram with negative sampling over de-leaked histories, fully on GPU. Tied input/output table.
import sys, os, time, json, math
import numpy as np, torch

D = "work/fresh_1113/data"
O = f"{D}/i2v"
dev = "cuda"
t0 = time.time()
DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 48
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
B = int(sys.argv[3]) if len(sys.argv) > 3 else 1 << 19
W = int(sys.argv[4]) if len(sys.argv) > 4 else 8
NEG = 8
toks = []
fid = []
base = 0
for s in ["train", "val", "test"]:
    t = np.load(f"{O}/{s}_tok.npy")
    H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
    toks.append(t)
    fid.append(np.repeat(np.arange(len(H), dtype=np.int32) + base, H))
    base += len(H)
tok = torch.from_numpy(np.concatenate(toks)).to(dev)
fid = torch.from_numpy(np.concatenate(fid)).to(dev)
N = len(tok)
V = int(np.load(f"{O}/vocab.npy").shape[0])
del toks
print("events", N, "vocab", V, round(time.time() - t0), flush=True)
E = (torch.rand(V, DIM, device=dev) - 0.5) / DIM
G = torch.full((V,), 1e-3, device=dev)  # Adagrad accumulators per row (scalar)
lr0 = float(os.environ.get("LR", "0.05"))
for step in range(STEPS):
    p = torch.randint(0, N, (B,), device=dev)
    d = torch.randint(1, W + 1, (B,), device=dev) * (
        torch.randint(0, 2, (B,), device=dev) * 2 - 1
    )
    q = (p + d).clamp(0, N - 1)
    ok = (fid[p] == fid[q]) & (tok[p] >= 0) & (tok[q] >= 0) & (tok[p] != tok[q])
    p = p[ok]
    q = q[ok]
    c = tok[p].long()
    o = tok[q].long()
    n = len(c)
    r = tok[torch.randint(0, N, (n, NEG), device=dev)].long()
    rv = r >= 0
    r = r.clamp(min=0)
    u = E[c]
    v = E[o]
    w = E[r]
    sp = (u * v).sum(-1)
    sn = torch.bmm(w, u.unsqueeze(-1)).squeeze(-1)
    gp = torch.sigmoid(sp) - 1.0
    gn = torch.sigmoid(sn) * rv  # dL/ds
    gu = gp[:, None] * v + (gn[:, :, None] * w).sum(1)
    gv = gp[:, None] * u
    gw = gn[:, :, None] * u[:, None, :]
    idx = torch.cat([c, o, r.reshape(-1)])
    g = torch.cat([gu, gv, gw.reshape(-1, DIM)])
    # aggregate per row, Adagrad (row-wise)
    uq, inv = torch.unique(idx, return_inverse=True)
    ga = torch.zeros(len(uq), DIM, device=dev).index_add_(0, inv, g)
    G[uq] += (ga * ga).mean(1)
    lr = lr0 * (1 - 0.9 * step / STEPS)
    E[uq] -= lr * ga / torch.sqrt(G[uq])[:, None]
    if step % 200 == 0:
        loss = (
            torch.nn.functional.softplus(-sp).mean()
            + (torch.nn.functional.softplus(sn) * rv).sum(1).mean()
        ).item()
        print(
            step,
            STEPS,
            "loss",
            round(loss, 4),
            "pairs",
            n,
            round(time.time() - t0),
            flush=True,
        )
del G, tok, fid
torch.cuda.empty_cache()
out = np.lib.format.open_memmap(
    f"{O}/emb{DIM}.npy", mode="w+", dtype=np.float16, shape=(V, DIM)
)
for a in range(0, V, 2_000_000):
    out[a : a + 2_000_000] = (
        torch.nn.functional.normalize(E[a : a + 2_000_000], dim=1).half().cpu().numpy()
    )
out.flush()
print("saved", round(time.time() - t0), flush=True)
