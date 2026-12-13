# Handcrafted features v1 (GPU). usage: python feat.py split out_name [n_feeds_sample] [seed]
import sys, os, json, time
import numpy as np, torch

D = "work/fresh_1113/data"
RAW = "work/avito_jupyter_bundle/work/data/competition"
split = sys.argv[1]
out = sys.argv[2]
nsamp = int(sys.argv[3]) if len(sys.argv) > 3 else 0
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
dev = "cuda"
L = lambda n: np.load(f"{D}/{split}/{n}.npy", mmap_mode="r")
M = np.array(L("M"))
H = np.array(L("H"))
N = len(M)
coff = np.r_[0, np.cumsum(M)]
hoff = np.r_[0, np.cumsum(H)]
meta = json.load(open(f"{RAW}/{split}/item_embeddings/data.meta"))
EMB = np.memmap(
    f"{RAW}/{split}/item_embeddings/data.memmap",
    dtype="int8",
    mode="r",
    shape=tuple(meta["shape"]),
)
if split == "train" and nsamp:
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(N, nsamp, replace=False))
else:
    sel = np.arange(N)
C = {k: L("c_" + k) for k in ["item_id", "emb", "cat", "f1", "f2", "f3", "f4", "f5"]}
Hh = {k: L("h_" + k) for k in ["emb", "cat", "etype", "esrc"]}
UE = L("user_emb")
has_t = os.path.exists(f"{D}/{split}/c_target.npy")
has_p = os.path.exists(f"{D}/{split}/c_pos.npy")
if has_t:
    TG = L("c_target")
if has_p:
    PS = L("c_pos")
names = None
outs = []
keys = []
B = 256
t0 = time.time()


def rank_pct(x, mask):
    # x [B,M], mask bool; returns rank percentile within row among valid (0..1), higher x -> higher
    xx = x.masked_fill(~mask, -1e9)
    r = xx.argsort(1).argsort(1).float()
    nv = mask.sum(1, keepdim=True).float()
    r = r - (x.shape[1] - nv)  # invalid are lowest
    return (r / (nv - 1).clamp(min=1)).masked_fill(~mask, 0)


def zs(x, mask):
    nv = mask.sum(1, keepdim=True).float()
    m = (x * mask).sum(1, keepdim=True) / nv
    v = (((x - m) ** 2) * mask).sum(1, keepdim=True) / nv
    return (x - m) / (v.sqrt() + 1e-6)


for bi in range(0, len(sel), B):
    ids = sel[bi : bi + B]
    b = len(ids)
    Mm = int(M[ids].max())
    Hm = max(int(H[ids].max()), 1)
    cidx = np.concatenate([np.arange(coff[i], coff[i + 1]) for i in ids])
    hidx = (
        np.concatenate([np.arange(hoff[i], hoff[i + 1]) for i in ids])
        if H[ids].sum()
        else np.zeros(0, np.int64)
    )
    rowc = np.repeat(np.arange(b), M[ids])
    colc = np.concatenate([np.arange(m) for m in M[ids]])
    rowh = np.repeat(np.arange(b), H[ids])
    colh = (
        np.concatenate([np.arange(h) for h in H[ids]])
        if len(hidx)
        else np.zeros(0, np.int64)
    )

    def padc(a, dt, fill=0):
        t = torch.full((b, Mm), fill, dtype=dt)
        t[rowc, colc] = torch.from_numpy(
            np.asarray(a[cidx[0] : cidx[-1] + 1])[cidx - cidx[0]].copy()
        ).to(dt)
        return t.to(dev)

    def padh(a, dt, fill=0):
        t = torch.full((b, Hm), fill, dtype=dt)
        if len(hidx):
            t[rowh, colh] = torch.from_numpy(
                np.asarray(a[hidx[0] : hidx[-1] + 1])[hidx - hidx[0]].copy()
            ).to(dt)
        return t.to(dev)

    # NOTE: sel sorted & contiguous slices only valid when ids contiguous; handle general via fancy index
    def gc(a):
        return np.asarray(a)[cidx] if False else a[cidx]

    cm = torch.zeros((b, Mm), dtype=torch.bool)
    cm[rowc, colc] = True
    cm = cm.to(dev)
    hm = torch.zeros((b, Hm), dtype=torch.bool)
    if len(hidx):
        hm[rowh, colh] = True
    hm = hm.to(dev)

    def PC(a, dt, fill=0):
        t = torch.full((b, Mm), fill, dtype=dt)
        t[rowc, colc] = torch.from_numpy(a[cidx]).to(dt)
        return t.to(dev)

    def PH(a, dt, fill=0):
        t = torch.full((b, Hm), fill, dtype=dt)
        if len(hidx):
            t[rowh, colh] = torch.from_numpy(a[hidx]).to(dt)
        return t.to(dev)

    ce = PC(C["emb"], torch.long, -1)
    he = PH(Hh["emb"], torch.long, -1)
    # embeddings gather (unique for speed)
    alle = torch.cat([ce.flatten(), he.flatten()]).cpu().numpy()
    uq, inv = np.unique(alle, return_inverse=True)
    vec = np.zeros((len(uq), 128), np.float32)
    ok = uq >= 0
    vec[ok] = EMB[uq[ok]].astype(np.float32)
    vec = torch.from_numpy(vec).to(dev)
    vec = torch.nn.functional.normalize(vec, dim=1)
    inv = torch.from_numpy(inv).to(dev)
    Ec = vec[inv[: b * Mm]].view(b, Mm, 128)
    Eh = vec[inv[b * Mm :]].view(b, Hm, 128)
    hvalid = hm & (he >= 0)
    S = torch.bmm(Ec, Eh.transpose(1, 2))  # [b,Mm,Hm]
    Sm = S.masked_fill(~hvalid[:, None, :], -2.0)
    f = {}
    for k in ["f1", "f2", "f3", "f4", "f5"]:
        f[k] = PC(C[k], torch.float32)
    cat = PC(C["cat"], torch.long)
    f["cat"] = cat.float()
    Mt = torch.from_numpy(M[ids]).to(dev).float()[:, None].expand(b, Mm)
    Ht = torch.from_numpy(H[ids]).to(dev).float()[:, None].expand(b, Mm)
    f["M"] = Mt
    f["H"] = Ht
    u = torch.from_numpy(UE[ids].astype(np.float32)).to(dev)
    un = u.norm(dim=1, keepdim=True)
    f["ucos"] = torch.bmm(Ec, (u / (un + 1e-6))[:, :, None]).squeeze(2)
    f["unorm"] = un.expand(b, Mm)
    hasH = hvalid.sum(1, keepdim=True) > 0
    mx, am = Sm.max(2)
    f["smax"] = torch.where(hasH, mx, torch.zeros_like(mx))
    f["sargmax"] = torch.where(hasH, am.float() / Ht.clamp(min=1), torch.ones_like(mx))
    nh = hvalid.sum(1).float()[:, None].clamp(min=1)
    f["smean"] = (S * hvalid[:, None, :]).sum(2) / nh
    k3 = min(3, Hm)
    tk = Sm.topk(k3, dim=2).values.clamp(min=-1)
    f["stop3"] = tk.mean(2)
    k10 = min(10, Hm)
    f["stop10"] = Sm.topk(k10, dim=2).values.clamp(min=-1).mean(2)
    for kk in [1, 3, 10, 30]:
        k_ = min(kk, Hm)
        sub = Sm[:, :, :k_]
        f[f"smax_l{kk}"] = sub.max(2).values.clamp(min=-1)
        v = hvalid[:, None, :k_]
        f[f"smean_l{kk}"] = (S[:, :, :k_] * v).sum(2) / v.sum(2).clamp(min=1)
    w = (0.95 ** torch.arange(Hm, device=dev).float())[None, None, :] * hvalid[
        :, None, :
    ]
    f["sdecay"] = (S * w).sum(2) / w.sum(2).clamp(min=1e-6)
    f["cnt_s80"] = ((Sm > 0.8).sum(2)).float()
    f["cnt_s60"] = ((Sm > 0.6).sum(2)).float()
    het = PH(Hh["etype"], torch.long)
    hes = PH(Hh["esrc"], torch.long)
    hc = PH(Hh["cat"], torch.long)
    for t in range(1, 11):
        mt = (het == t) & hvalid
        f[f"smax_t{t}"] = S.masked_fill(~mt[:, None, :], -1.0).max(2).values
        f[f"nt{t}"] = mt.sum(1).float()[:, None].expand(b, Mm)
    for s_ in [1, 2, 3]:
        ms = (hes == s_) & hvalid
        f[f"smax_s{s_}"] = S.masked_fill(~ms[:, None, :], -1.0).max(2).values
        f[f"ns{s_}"] = ms.sum(1).float()[:, None].expand(b, Mm)
    same = (cat[:, :, None] == hc[:, None, :]) & hm[:, None, :]  # [b,Mm,Hm]
    f["catcnt"] = same.sum(2).float()
    f["catshare"] = f["catcnt"] / Ht.clamp(min=1)
    for kk in [5, 20, 60]:
        k_ = min(kk, Hm)
        f[f"catcnt_l{kk}"] = same[:, :, :k_].sum(2).float()
    first = torch.where(
        same.any(2),
        same.float().argmax(2).float(),
        torch.full((b, Mm), 300.0, device=dev),
    )
    f["catfirst"] = first
    for t in [1, 4, 7]:
        f[f"catcnt_t{t}"] = (same & (het == t)[:, None, :]).sum(2).float()
    f["catcnt_oth"] = (
        (same & ((het != 1) & (het != 4) & (het != 7))[:, None, :]).sum(2).float()
    )
    f["smax_samecat"] = S.masked_fill(~(same & hvalid[:, None, :]), -1.0).max(2).values
    # mean hist emb (last 10) cos
    k_ = min(10, Hm)
    mh = (Eh[:, :k_] * hvalid[:, :k_, None]).sum(1)
    mh = torch.nn.functional.normalize(mh, dim=1)
    f["cos_mean10"] = torch.bmm(Ec, mh[:, :, None]).squeeze(2)
    mh = (Eh * hvalid[:, :, None]).sum(1)
    mh = torch.nn.functional.normalize(mh, dim=1)
    f["cos_meanall"] = torch.bmm(Ec, mh[:, :, None]).squeeze(2)
    # candidate-set context
    sc = (cat[:, :, None] == cat[:, None, :]) & cm[:, None, :]
    f["feed_catshare"] = sc.sum(2).float() / Mt
    f1 = f["f1"]
    s1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-7) & cm[:, None, :]
    f["feed_f1share"] = s1.sum(2).float() / Mt
    f2 = f["f2"]
    s2 = ((f2[:, :, None] - f2[:, None, :]).abs() < 1e-7) & cm[:, None, :]
    f["feed_f2share"] = s2.sum(2).float() / Mt
    CC = torch.bmm(Ec, Ec.transpose(1, 2)).masked_fill(~cm[:, None, :], 0)
    f["cand_meansim"] = (CC.sum(2) - 1) / (Mt - 1).clamp(min=1)
    f["cand_maxsim"] = (
        (CC - 2 * torch.eye(Mm, device=dev)[None])
        .masked_fill(~cm[:, None, :], -1)
        .max(2)
        .values
    )
    for k in [
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
        "ucos",
        "smax",
        "stop3",
        "sdecay",
        "smean",
        "cos_mean10",
        "catcnt",
        "smax_l3",
        "cand_meansim",
    ]:
        f["r_" + k] = rank_pct(f[k], cm)
        f["z_" + k] = zs(f[k], cm)
    if names is None:
        names = list(f.keys())
    X = torch.stack([f[k] for k in names], 2)[cm].float().cpu().numpy()
    outs.append(X)
    kk = np.stack(
        [
            np.repeat(ids, M[ids]),
            np.asarray(C["item_id"][cidx]),
            (TG[cidx] if has_t else np.zeros(len(cidx), np.int8)),
            (PS[cidx] if has_p else np.full(len(cidx), -1, np.int16)),
        ],
        1,
    ).astype(np.int32)
    keys.append(kk)
    if (bi // B) % 100 == 0:
        print(bi, len(sel), round(time.time() - t0), flush=True)
X = np.concatenate(outs)
K = np.concatenate(keys)
os.makedirs(f"{D}/feat", exist_ok=True)
np.save(f"{D}/feat/{out}_X.npy", X)
np.save(f"{D}/feat/{out}_K.npy", K)
json.dump(names, open(f"{D}/feat/{out}_names.json", "w"))
print("saved", X.shape, round(time.time() - t0), flush=True)
