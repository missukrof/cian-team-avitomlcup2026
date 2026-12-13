# fresh4: compare a candidate submission with every known submitted blend on the hub (rank corr within feed, share of identical ranks) + md5.
# usage: python dedup.py CAND.parquet [more...]
import sys, os, glob, hashlib

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl

SENT = [
    "c_noG_u49",
    "c_noG_alite",
    "c_noG_lite2",
    "c_t46z10_n6x8_noG",
    "c_t46z10_n6x8",
    "c_t46_z10",
    "c_t46",
    "t4_0_f2_eq46s_w35_futfix",
    "t4_0_f2f4as_w35_futfix",
    "t4_0_f2f3s_w35_futfix",
    "t5_2_v17s_w35_futhis",
    "t5_1_v17s_w35_plain",
    "t4_0_v22s_w35_futfix",
    "j1_j1_f5_futfix",
    "t4_2_v17s_w35_futfull",
    "t4_1_v17_lam20_w35_futfix",
    "t3_5_v17s_w40_futfix_ext03",
    "t3_1_v17s_w35_futfix",
    "nb_sub_v15s_w35",
    "nb_sub_v15b_w35",
]
paths = {}
for d in [
    "work/fresh5_1118/subs",
    "work/fresh4_1118/subs",
    "work/fresh_1113/subs",
    "work/fresh2_1117/subs",
    "work/fresh3_1117/subs",
]:
    for n in SENT:
        p = f"{d}/{n}.parquet"
        if os.path.exists(p) and n not in paths:
            paths[n] = p


def ranks(p):
    t = pl.read_parquet(p).sort(["feed_id", "item_id"])
    f = t["feed_id"].to_numpy()
    return f, pd.Series(t["score"].to_numpy()).groupby(f).rank().to_numpy()


for c in sys.argv[1:]:
    f0, r0 = ranks(c)
    print(
        os.path.basename(c),
        "md5",
        hashlib.md5(open(c, "rb").read()).hexdigest(),
        flush=True,
    )
    res = []
    for n, p in paths.items():
        f1, r1 = ranks(p)
        assert (f0 == f1).all()
        res.append((float(np.corrcoef(r0, r1)[0, 1]), float((r0 == r1).mean()), n))
    for rc, sh, n in sorted(res, reverse=True)[:6]:
        print(
            f"   vs {n:32s} rank corr {rc:.6f} same rank {sh:.4f}"
            + ("  <-- DUPLICATE" if rc > 0.9999 else ""),
            flush=True,
        )
print("missing:", [n for n in SENT if n not in paths])
