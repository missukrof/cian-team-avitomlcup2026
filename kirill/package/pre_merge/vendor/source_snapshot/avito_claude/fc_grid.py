"""Grid of the future-feed correction weights (fh, fc) for a given ensemble on val; early/late halves cross-check.
python fc_grid.py --runs ftval_mainc3_lr3_e1,ftval_mainc3_lr3_e1_s1,ftval_s102c3_lr3_e1
"""

import argparse
import json

import numpy as np

import blend
from blend import combine, evaluate, future_flags
from train_nn import Split

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
args = ap.parse_args()
runs = [
    (x.split(":")[0], float(x.split(":")[1]) if ":" in x else 1.0)
    for x in args.runs.split(",")
]
va = Split("val")
base, _ = combine(va, "val", runs, False)
fh, fc, nf = future_flags(va)
print(
    json.dumps({"fh": int(fh.sum()), "fc": int(fc.sum()), "feeds_with_future": nf}),
    flush=True,
)
out = []
for wh in [10.0]:
    for wc in [-1.0, -0.5, -0.3, -0.2, -0.1, -0.05, 0.0, 0.1]:
        r, nd = evaluate(va, base + wh * fh + wc * fc)
        out.append({"wh": wh, "wc": wc, **r})
        print(json.dumps(out[-1]), flush=True)
