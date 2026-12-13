import json, numpy as np
from blend import combine, evaluate
from train_nn import Split

va = Split("val")
M = [
    "ftval_mainc3_lr3_e1",
    "ftval_mainc3_lr3_e1_s1",
    "ftval_mainc3_lr3_e1_s2",
    "ftval_mainc3_lr3_e1_s3",
]
S102 = "seed102_lag/snapshots/c3"
cfgs = {
    "main s0+s1 + s102c3": [(M[0], 1), (M[1], 1), (S102, 1)],
    "main 4 зерна (0.5) + s102c3": [(m, 0.5) for m in M] + [(S102, 1)],
    "main 4 зерна (0.25) + s102c3": [(m, 0.25) for m in M] + [(S102, 1)],
    "main 4 зерна": [(m, 1) for m in M],
    "main 4 (0.5) + s102c3 + s101c3ft": [(m, 0.5) for m in M]
    + [(S102, 1), ("ftval_s101c3_lr3_e1", 0.5), ("ftval_s101c3_lr3_e1_s1", 0.5)],
    "main 4 (0.5) + s102c3 + s102rec ft": [(m, 0.5) for m in M]
    + [(S102, 1), ("ftval_s102rec_lr3_e1", 0.5), ("ftval_s102rec_lr3_e1_s1", 0.5)],
    "main 4 (0.5) + s102rec ft": [(m, 0.5) for m in M]
    + [("ftval_s102rec_lr3_e1", 0.5), ("ftval_s102rec_lr3_e1_s1", 0.5)],
}
for k, runs in cfgs.items():
    s, _ = combine(va, "val", runs, True)
    r, nd = evaluate(va, s)
    print(k, r["val_all"], r["val_early"], r["val_late"], flush=True)
