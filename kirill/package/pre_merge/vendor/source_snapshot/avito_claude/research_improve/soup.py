"""09.11 (research_improve): weight soup of EMA snapshots of one run (average of state_dicts), scored on val/test like a snapshot.
python research_improve/soup.py --run seed142_d640L10_preM60L64 --cycles c2,c3 --out soup_m42c23
Writes runs/<out>/{model.pt,val_scores.npy,test_scores.npy,result.json} (new folder only). Read-only on the source snapshots."""

import argparse, json, os
import numpy as np
import torch
from train_nn_v10 import RUNS, Split, build_model, evaluate, predict, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--cycles", default="c2,c3")
ap.add_argument("--out", required=True)
ap.add_argument("--no-test", action="store_true")
args = ap.parse_args()
cyc = args.cycles.split(",")
cks = [
    torch.load(
        f"{RUNS}/{args.run}/snapshots/{c}/model.pt",
        map_location="cpu",
        weights_only=False,
    )
    for c in cyc
]
sd = {}
for k, v in cks[0]["state_dict"].items():
    if v.dtype.is_floating_point:
        sd[k] = sum(ck["state_dict"][k].float() for ck in cks) / len(cks)
    else:
        sd[k] = v
a = cks[0]["args"]
out = f"{RUNS}/{args.out}"
os.makedirs(out, exist_ok=False)
torch.save(
    {
        "state_dict": sd,
        "args": a,
        "step": [ck.get("step") for ck in cks],
        "soup_of": [f"{args.run}/snapshots/{c}" for c in cyc],
    },
    f"{out}/model.pt",
)
model = build_model(a).cuda()
model.load_state_dict(sd)
model.eval()
stats = a.get("stats", False)
va = Split("val", stats)
sv = predict(model, va, "cuda")
res = {"soup": evaluate(va, sv)[0], "parts": {}}
for c in cyc:
    p = f"{RUNS}/{args.run}/snapshots/{c}/val_scores.npy"
    if os.path.exists(p):
        res["parts"][c] = evaluate(va, np.load(p))[0]
np.save(f"{out}/val_scores.npy", sv)
if not args.no_test:
    te = Split("test", stats)
    st = predict(model, te, "cuda")
    np.save(f"{out}/test_scores.npy", st)
json.dump(res, open(f"{out}/result.json", "w"), indent=1)
print(json.dumps(res), flush=True)
print("DONE", flush=True)
