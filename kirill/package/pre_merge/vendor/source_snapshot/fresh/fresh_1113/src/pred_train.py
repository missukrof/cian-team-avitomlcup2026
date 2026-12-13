# NN predictions for a subset of TRAIN feeds (to be used as base score when learning corrections on train). usage: python pred_train.py <run> <feed_idx.npy> <out.npy>
import sys, json, numpy as np, torch

sys.path.insert(0, "work/fresh_1113/src")
run, selp, outp = sys.argv[1:4]
sys.argv = ["x"]
from nn import *

dev = "cuda"
ck = torch.load(f"work/fresh_1113/runs/{run}/best.pt", map_location=dev)
a = ck["args"]
xf = a.get("xf", "")
tr = Split("train", dev, a["hmax"], emb_gpu=False, cf=a.get("cf", False), xf=xf)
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
    [x.shape[1] for x in tr.xfs],
).to(dev)
m.load_state_dict(ck["model"], strict=False)
sel = np.load(selp)
P = predict(m, tr, budget=60000, bmax=512, ids=sel)
rows = np.concatenate([np.arange(tr.coff[i], tr.coff[i + 1]) for i in sel])
np.save(outp, P[rows])
print("saved", P[rows].shape, flush=True)
