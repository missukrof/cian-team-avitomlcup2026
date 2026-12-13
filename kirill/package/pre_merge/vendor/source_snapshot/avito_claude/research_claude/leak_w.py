"""06.11: сила поправки по поздним лентам (вверх - в истории поздней ленты, вниз - снова кандидат в поздней ленте), val."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.expanduser("~/avito_claude"))
import blend as B

BEST = [
    ("ftval_lagc2_s0", 1),
    ("ftval_lagc2_s1", 1),
    ("ftval_t4c4_s0", 1),
    ("ftval_t4c4_s1", 1),
    ("ftval_n3ac2_lo_s0", 1),
    ("ftval_n3ac2_lo_s1", 1),
    ("ftval_sslc3_lo_s0", 1),
    ("ftval_sslc3_lo_s1", 1),
    ("ftval_s103c4_lo_s0", 1),
    ("ftval_s103c4_lo_s1", 1),
    ("ftval_m17c3_lo_s0", 2),
    ("ftval_m17c3_lo_s1", 2),
]
va = B.Split("val")
tot = sum(
    B.feed_rank(va, np.load(f"{B.RUNS}/{n}/val_scores.npy").astype(np.float64)) * w
    for n, w in BEST
) / sum(w for _, w in BEST)
fh, fc, nf = B.future_flags(va)
y = np.asarray(va.a["c_y"]).astype(float)
print(
    "feeds",
    nf,
    "up",
    int(fh.sum()),
    "P(y|up)",
    y[fh].mean().round(3),
    "down",
    int(fc.sum()),
    "P(y|down)",
    y[fc].mean().round(4),
    "P(y) all",
    y.mean().round(4),
    "down & up",
    int((fh & fc).sum()),
)
for wh, wc in [(0, 0), (10, 0), (10, 0.5), (10, 1), (10, 2), (10, 10)]:
    m, _ = B.evaluate(va, tot + wh * fh - wc * fc)
    print(wh, wc, m)
