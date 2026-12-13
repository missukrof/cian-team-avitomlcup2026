"""06.11: ties in the lines' val scores (float32, ~8% of adjacent within-feed pairs equal). blend.feed_rank breaks ties by candidate order
(stable argsort) plus 1e-7 z, which is equal for equal scores. Here: the same blend with average ranks for tied scores, on val:
sub (16 lines), sub + ext, sent (sub + ext + 0.04 avg(v3, v4)); and how much the tie-break by order alone is worth (reverse candidate order inside ties).
research_fable/tie_rank.{log,json}. CPU, read-only."""

import json, os, sys, time

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
from blend import RUNS, feed_rank, future_flags
from train_nn import Split

t0 = time.time()
out = {}


def log(*a):
    print(*a, round(time.time() - t0), flush=True)


va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
fidr = np.repeat(np.arange(nf), va.n_cand)
pos_in = np.arange(len(y)) - va.c_off[fidr]
disc = 1.0 / np.log2(pos_in + 2.0)
npos = np.bincount(fidr, weights=y, minlength=nf)
cd = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)


def ndcg(s):
    o = np.lexsort((y, -s, fidr))
    return np.where(
        npos > 0, np.bincount(fidr, weights=y[o] * disc, minlength=nf) / idcg, 1.0
    )


early_f = ts < np.median(ts)


def rep(s, tag):
    n = ndcg(s)
    r = {
        "all": round(float(n.mean()), 6),
        "early": round(float(n[early_f].mean()), 6),
        "late": round(float(n[~early_f].mean()), 6),
    }
    log(tag, json.dumps(r))
    return r


denom = np.maximum(va.n_cand - 1, 1)[fidr].astype(np.float64)


def feed_rank_avg(s):
    """Rank in [0, 1] within feed; tied scores get the average of their positions (no z term)."""
    o = np.lexsort((s, fidr))
    ss, ff = s[o], fidr[o]
    pos = (np.arange(len(s)) - va.c_off[ff]).astype(np.float64)
    newgrp = np.r_[True, (ss[1:] != ss[:-1]) | (ff[1:] != ff[:-1])]
    gid = np.cumsum(newgrp) - 1
    cnt = np.bincount(gid)
    sm = np.bincount(gid, weights=pos)
    avg = (sm / cnt)[gid]
    r = np.empty(len(s))
    r[o] = avg
    return r / denom


def feed_rank_rev(s):
    """Current rule but ties broken by reversed candidate order (to measure what the order carries)."""
    rev = np.empty(len(s), np.int64)
    for i in range(nf):
        a, b = va.c_off[i], va.c_off[i + 1]
        rev[a:b] = np.arange(b - a)[::-1] + a
    r = feed_rank(va, s[rev])
    outr = np.empty(len(s))
    outr[rev] = r
    return outr


W = {
    "lagc2": 2,
    "t4c4": 2,
    "n3ac2_lo": 2,
    "sslc3_lo": 2,
    "s103c4_lo": 2,
    "m17c3_lo": 4,
    "m24c2_lo": 4,
    "m28c3_lo": 2,
}
S = {
    k: [
        np.load(f"{RUNS}/ftval_{k}_s{i}/val_scores.npy").astype(np.float64)
        for i in (0, 1)
    ]
    for k in W
}


def blend(rk):
    tot = sum(rk(s) * w_ for k, w_ in W.items() for s in S[k]) / (2 * sum(W.values()))
    return tot + corr


ties = {
    k: round(
        float(
            np.mean(
                [
                    (
                        (np.lexsort((s, fidr)) is not None)
                        and (
                            (
                                s[np.lexsort((s, fidr))][1:]
                                == s[np.lexsort((s, fidr))][:-1]
                            )
                            & (
                                fidr[np.lexsort((s, fidr))][1:]
                                == fidr[np.lexsort((s, fidr))][:-1]
                            )
                        ).mean()
                    )
                    for s in S[k]
                ]
            )
        ),
        4,
    )
    for k in W
}
out["tied_adjacent_share_by_line"] = ties
log("ties", ties)
s_cur, s_avg, s_rev = (
    blend(lambda s: feed_rank(va, s)),
    blend(feed_rank_avg),
    blend(feed_rank_rev),
)
out["tied_pairs_in_blend_cur"] = int(
    (np.sort(s_cur + fidr * 10)[1:] == np.sort(s_cur + fidr * 10)[:-1]).sum()
)


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


a34 = 0.5 * (load_adj("leak3") + load_adj("leak4"))
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = y.mean()
ext = np.zeros(len(y))
G = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
for g, ks in G.items():
    for b in ks:
        m = bE == b
        if m.sum() > 50:
            ext[m] = KG[g] * (y[m].mean() / base_ctr - 1)
res = {}
for nm, s in [("current", s_cur), ("avg_ties", s_avg), ("reversed_ties", s_rev)]:
    res[nm] = {
        "sub": rep(s, f"{nm} sub"),
        "sub+ext": rep(s + ext, f"{nm} sub+ext"),
        "sent": rep(s + ext + 0.04 * a34, f"{nm} sent"),
    }
# single line m17c3_s0: current vs avg ties
s1 = S["m17c3_lo"][0]
res["m17c3_s0"] = {
    "current": rep(feed_rank(va, s1) + corr, "m17c3_s0 current"),
    "avg_ties": rep(feed_rank_avg(s1) + corr, "m17c3_s0 avg ties"),
    "reversed": rep(feed_rank_rev(s1) + corr, "m17c3_s0 reversed ties"),
}
# does candidate order carry label signal? CTR by relative position in feed, deciles
rel = pos_in / denom
dec = np.minimum((rel * 10).astype(int), 9)
out["ctr_by_position_decile"] = [round(float(y[dec == d].mean()), 5) for d in range(10)]
log("ctr by position decile", out["ctr_by_position_decile"])
out["res"] = res
json.dump(out, open("research_fable/tie_rank.json", "w"), indent=1, ensure_ascii=False)
log("done")
