"""How to average the nets: within-feed rank (current), z-score, softmax probability, top-heavy rank transforms.
python blend_mode.py > logs/blend_mode.json
"""

import json

import numpy as np

from blend import evaluate, future_flags
from train_nn import RUNS, Split

BASE = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
    ("seed102_lag/snapshots/c3", 2),
]
va = Split("val")
nf = len(va)
S = [(np.load(f"{RUNS}/{r}/val_scores.npy").astype(np.float64), w) for r, w in BASE]
fh, fc, _ = future_flags(va)
ts = np.asarray(va.a["timestamp"])
early = ts < np.median(ts)


def tf(s, kind):
    out = np.empty_like(s)
    for i in range(nf):
        a, b = va.c_off[i], va.c_off[i + 1]
        x = s[a:b]
        r = x.argsort(kind="stable").argsort() / max(b - a - 1, 1)
        z = (x - x.mean()) / (x.std() + 1e-9)
        if kind == "rank":
            v = r
        elif kind == "z":
            v = z
        elif kind.startswith("soft"):
            t = float(kind[4:])
            e = np.exp((x - x.max()) / t)
            v = e / e.sum()
        elif kind.startswith("pow"):
            v = r ** float(kind[3:])
        elif kind == "neglog":
            v = -np.log(1 - r + 1.0 / (b - a + 1))
        elif kind == "recip":
            v = -1.0 / (b - a - r * (b - a - 1))
        elif kind == "raw":
            v = x
        out[a:b] = v + 1e-7 * z
    return out


out = {}
base = None
for kind in [
    "rank",
    "z",
    "raw",
    "soft0.5",
    "soft1",
    "soft2",
    "pow2",
    "pow4",
    "neglog",
    "recip",
]:
    tot = sum(tf(s, kind) * w for s, w in S) / sum(w for _, w in S)
    rng = np.repeat(
        [tot[va.c_off[i] : va.c_off[i + 1]].ptp() for i in range(nf)], va.n_cand
    )
    tot = tot + 1e3 * fh - 0.5 * fc * rng
    r, nd = evaluate(va, tot)
    if base is None:
        base = nd
    d = nd - base
    out[kind] = [
        r["val_all"],
        round(float(d.mean()), 6),
        round(float(d.std() / np.sqrt(nf)), 6),
        round(float(d[early].mean()), 6),
        round(float(d[~early].mean()), 6),
    ]
    print(kind, out[kind], flush=True)
print(json.dumps(out))
