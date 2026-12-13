# Dump penultimate candidate representations (input of the last linear layer of the output head) for val and test.
# usage: python src/emb_dump.py <run> <tag: best|ema|last>   -> runs/<run>/pen_{val,test}_<tag>.npy (float16, [rows, d])
import sys, json, numpy as np, torch

sys.path.insert(0, "work/fresh_1113/src")
run, tag = sys.argv[1:3]
sys.argv = ["x"]
from nn import *

dev = "cuda"
W = "work/fresh_1113"
ck = torch.load(f"{W}/runs/{run}/{tag}.pt", map_location=dev)
a = ck["args"]


def split(name):
    return Split(
        name,
        dev,
        a["hmax"],
        cf=a.get("cf", False),
        xf=a.get("xf", ""),
        xfr=a.get("xfr", ""),
    )


va = split("val")
m = Ranker(
    a["d"],
    a["heads"],
    a["nh"],
    a["nc"],
    a["drop"],
    a["hmax"],
    not a["noself"],
    not a["nosim"],
    not a.get("nofeedctx", False),
    0,
    a.get("cf", False),
    [x.shape[1] for x in va.xfs],
    [x.shape[1] for x in va.xrs],
).to(dev)
print("load", m.load_state_dict(ck["model"], strict=False), flush=True)
m.eval()
cap = {}
m.out[2].register_forward_hook(lambda mod, inp, out: cap.__setitem__("h", out))


@torch.no_grad()
def dump(sp, name):
    N = int(sp.coff[-1])
    F_ = np.zeros((N, a["d"]), np.float16)
    P = np.zeros((N, 2), np.float32)
    for ids_ in make_batches(sp.M, sp.H, sp.hmax, 100000, 1024, False, None):
        b = sp.to_dev(sp.batch(ids_))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sc = m(b)
        F_[b["src"]] = cap["h"][b["cm"]].float().cpu().numpy().astype(np.float16)
        P[b["src"]] = sc[b["cm"]].float().cpu().numpy()
    np.save(f"{W}/runs/{run}/pen_{name}_{tag}.npy", F_)
    ref = np.load(f"{W}/runs/{run}/{name}_pred_{tag}.npy")
    print(
        name,
        F_.shape,
        "max |pred diff| vs saved",
        float(np.abs(P - ref).max()),
        "corr",
        float(np.corrcoef(P[:, 0], ref[:, 0])[0, 1]),
        flush=True,
    )


dump(va, "val")
del va
dump(split("test"), "test")
print("done", run, tag, flush=True)
