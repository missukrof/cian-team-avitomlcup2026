import sys, time, torch, numpy as np

sys.path.insert(0, "work/fresh_1113/src")
sys.argv = ["x"]
from nn import *

dev = "cuda"
va = Split("val", dev, 128, cf=True, xf="covis2,ist2")
m = Ranker(
    256, 8, 2, 3, 0.1, 128, True, True, True, 0, True, [x.shape[1] for x in va.xfs]
).to(dev)
ids = np.flatnonzero((va.M >= 60) & (va.M <= 110))[:300]
b = va.to_dev(va.batch(ids))
print("batch feeds", len(ids), "Mmax", b["cm"].shape[1], "H", b["hm"].shape[1])
opt = torch.optim.AdamW(m.parameters(), 1e-4)


def T(f, n=15):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return 1000 * (time.time() - t) / n


def full():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = m(b)
    l = list_loss(o[..., 0], b["y"], b["cm"]) + pos_loss(
        o[..., 1], b["y"] * 0 + 1, b["cm"], 1.0
    )
    opt.zero_grad()
    l.backward()
    opt.step()


def fwd():
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        m(b)


def nf():
    with torch.no_grad():
        S = torch.bmm(b["Ec"], b["Eh"].transpose(1, 2))
        m.numfeat(b, S.float())


def gather():
    va.to_dev(va.batch(ids))


print(
    "ms: train step %.0f | forward only %.0f | numfeat only %.0f | batch build+to_gpu %.0f"
    % (T(full), T(fwd), T(nf), T(gather))
)
