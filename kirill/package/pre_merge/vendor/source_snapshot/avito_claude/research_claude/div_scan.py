"""06.11: вклад в лучший бленд каждой готовой дообученной модели вне бленда (разнообразие архитектур и рецептов), val future=True."""

import glob, json, os, re, sys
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
fh, fc, _ = B.future_flags(va)
ranks = {}


def rk(n):
    if n not in ranks:
        ranks[n] = B.feed_rank(
            va, np.load(f"{B.RUNS}/{n}/val_scores.npy").astype(np.float64)
        )
    return ranks[n]


def score(runs):
    tot = sum(rk(n) * w for n, w in runs) / sum(w for _, w in runs)
    m, nd = B.evaluate(va, tot + 10.0 * fh - 0.5 * fc)
    return m, nd


base, nd0 = score(BEST)
print("base", base, flush=True)
inbest = {n for n, _ in BEST}
names = sorted(
    os.path.basename(p)
    for p in glob.glob(f"{B.RUNS}/ftval_*")
    if os.path.exists(f"{p}/val_scores.npy")
)
groups = {}
for n in names:
    if n in inbest:
        continue
    groups.setdefault(re.sub(r"_s\d$", "", n), []).append(n)
rows = []
for g, ms in groups.items():
    for w in (1, 2):
        add = [(n, w * 2 / len(ms)) for n in ms]
        m, nd = score(BEST + add)
        d = nd - nd0
        rows.append(
            (
                g,
                len(ms),
                w,
                m["val_all"] - base["val_all"],
                m["val_late"] - base["val_late"],
                m["val_early"] - base["val_early"],
                d.std() / np.sqrt(len(d)),
            )
        )
        print(
            f"{g:28s} n={len(ms)} w={w} d_all {rows[-1][3]:+.5f} d_late {rows[-1][4]:+.5f} d_early {rows[-1][5]:+.5f} se {rows[-1][6]:.5f}",
            flush=True,
        )
rows.sort(key=lambda r: -r[3])
print("TOP")
for r in rows[:15]:
    print(
        f"{r[0]:28s} n={r[1]} w={r[2]} d_all {r[3]:+.5f} d_late {r[4]:+.5f} d_early {r[5]:+.5f} se {r[6]:.5f}"
    )
json.dump(
    rows, open(os.path.expanduser("~/avito_claude/research_claude/div_scan.json"), "w")
)
print("DONE")
