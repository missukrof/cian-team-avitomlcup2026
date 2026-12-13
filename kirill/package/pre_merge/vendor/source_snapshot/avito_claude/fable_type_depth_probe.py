"""Train feed pairs of one user (early feed a, next feed b): every event of b's history is labelled by whether its item is a
positive / a negative / neither of feed a, and counted by event type (1..10) and depth bucket (index in the history, 0 = most
recent: < 8 fresh, 8-23, >= 24 deep). Answers whether next-k SSL targets should be weighted by event type: enrichment of a type
among realised positives relative to all events, fresh vs deep. 40 000 pairs, seed 0 (as fable_train_probe.py).
Writes logs/fable_type_depth_probe.json."""

import json
import time

import numpy as np

PACK = "work/tmp/avito_claude/packed"


def load(s):
    d = f"{PACK}/{s}"
    meta = json.load(open(f"{d}/meta.json"))
    return {k: np.load(f"{d}/{k}.npy", mmap_mode="r") for k in meta if k != "feeds"}


t0 = time.time()
tr = load("train")
nc, nh = np.asarray(tr["n_cand"]), np.asarray(tr["n_hist"])
co = np.concatenate([[0], np.cumsum(nc, dtype=np.int64)])
ho = np.concatenate([[0], np.cumsum(nh, dtype=np.int64)])
y, u, ts = np.asarray(tr["c_y"]), np.asarray(tr["user_id"]), np.asarray(tr["timestamp"])
order = np.lexsort((ts, u))
us = u[order]
same = (us[1:] == us[:-1]) & (us[1:] != 0)
i1, i2 = order[:-1][same], order[1:][same]
rng = np.random.default_rng(0)
sel = rng.choice(len(i1), min(40000, len(i1)), replace=False)
h_item, h_et, c_item = tr["h_item"], tr["h_et"], tr["c_item"]
EDGES = [0, 8, 24, 10**6]
NB = len(EDGES) - 1
cnt_all = np.zeros((NB, 16), np.int64)  # events of b's history by bucket x type
cnt_pos = np.zeros((NB, 16), np.int64)  # of them: item is a positive of feed a
cnt_neg = np.zeros((NB, 16), np.int64)  # of them: item is a negative of feed a
first_pos = np.zeros(
    (NB, 16), np.int64
)  # first occurrence of a positive item in b's history, by bucket x type
n_pairs = 0
for k in sel:
    a, b = i1[k], i2[k]
    hi = np.asarray(h_item[ho[b] : ho[b + 1]])
    if len(hi) == 0:
        continue
    n_pairs += 1
    he = np.asarray(h_et[ho[b] : ho[b + 1]]).clip(0, 15)
    ci = np.asarray(c_item[co[a] : co[a + 1]])
    cy = np.asarray(y[co[a] : co[a + 1]])
    depth = np.arange(len(hi))
    bucket = np.searchsorted(EDGES, depth, side="right") - 1
    is_pos = np.isin(hi, ci[cy > 0])
    is_neg = np.isin(hi, ci[cy == 0]) & ~is_pos
    np.add.at(cnt_all, (bucket, he), 1)
    np.add.at(cnt_pos, (bucket[is_pos], he[is_pos]), 1)
    np.add.at(cnt_neg, (bucket[is_neg], he[is_neg]), 1)
    for it in ci[cy > 0]:
        m = np.flatnonzero(hi == it)
        if len(m):
            first_pos[bucket[m[0]], he[m[0]]] += 1
names = ["fresh_lt8", "mid_8_23", "deep_ge24"]
out = {"pairs": int(n_pairs), "buckets": names, "types": list(range(1, 11))}
with np.errstate(divide="ignore", invalid="ignore"):
    for i, nm in enumerate(names):
        tot = cnt_all[i, 1:11].sum()
        tp = cnt_pos[i, 1:11].sum()
        tn = cnt_neg[i, 1:11].sum()
        out[nm] = {
            "events": int(tot),
            "from_pos": int(tp),
            "from_neg": int(tn),
            "share_from_pos": round(tp / max(tot, 1), 4),
            "share_from_neg": round(tn / max(tot, 1), 4),
            "type_share_all": (cnt_all[i, 1:11] / max(tot, 1)).round(4).tolist(),
            "type_share_from_pos": (cnt_pos[i, 1:11] / max(tp, 1)).round(4).tolist(),
            "type_share_from_neg": (cnt_neg[i, 1:11] / max(tn, 1)).round(4).tolist(),
            "enrichment_pos_over_all": (
                cnt_pos[i, 1:11]
                / max(tp, 1)
                / np.maximum(cnt_all[i, 1:11] / max(tot, 1), 1e-9)
            )
            .round(3)
            .tolist(),
            "p_pos_given_type": (cnt_pos[i, 1:11] / np.maximum(cnt_all[i, 1:11], 1))
            .round(4)
            .tolist(),
            "pos_over_neg_by_type": (cnt_pos[i, 1:11] / np.maximum(cnt_neg[i, 1:11], 1))
            .round(3)
            .tolist(),
            "first_pos_by_type": first_pos[i, 1:11].tolist(),
        }
    out["first_pos_total_by_bucket"] = first_pos[:, 1:11].sum(1).tolist()
    out["first_pos_type_share_by_bucket"] = [
        (first_pos[i, 1:11] / max(first_pos[i, 1:11].sum(), 1)).round(4).tolist()
        for i in range(NB)
    ]
out["sec"] = round(time.time() - t0, 1)
json.dump(
    out, open("work/avito_claude/logs/fable_type_depth_probe.json", "w"), indent=1
)
print(json.dumps(out, indent=1))
