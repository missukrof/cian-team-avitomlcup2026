"""How the new submission reorders test against the previous best public one, and the fine-tune effect on test.
Rank-percentile shift inside feeds by candidate buckets, for all test and for the public part (first 30% of feeds by time).
python sub_diff.py > logs/sub_diff.json
"""

import json

import numpy as np
import pandas as pd

from train_nn import RUNS, Split

SUB = "work/avito_claude/submissions"
OLD, NEW = "ens3_c2_lag_s102c1_nn05_v11_05", "t4_ftc4x2_s102c3_nn075_v11_025"
te = Split("test", stats=True)
st = np.asarray(te.st).astype(np.float64)
nf = len(te)
ts = np.asarray(te.a["timestamp"])
pub_feed = ts <= np.quantile(ts, 0.3)
pub = np.repeat(pub_feed, te.n_cand)
items = np.asarray(te.a["c_item"])


def rank_pct(s):
    r = np.empty(len(s))
    for i in range(nf):
        a, b = te.c_off[i], te.c_off[i + 1]
        r[a:b] = s[a:b].argsort(kind="stable").argsort() / max(b - a - 1, 1)
    return r


def load_sub(name):
    d = pd.read_parquet(f"{SUB}/{name}.parquet")
    assert len(d) == len(items) and (d["item_id"].to_numpy() == items).all(), name
    return d["score"].to_numpy().astype(np.float64)


c0, c1, c2, c3, c16 = st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 16]
B = {
    "train_cand=0": c0 == 0,
    "train_cand 1-5": (c0 >= 1) & (c0 <= 5),
    "train_cand 6-50": (c0 > 5) & (c0 <= 50),
    "train_cand>50": c0 > 50,
    "train_pos=0 & cand>0": (c3 == 0) & (c0 > 0),
    "train_pos>=1": c3 >= 1,
    "val_cand=0": c1 == 0,
    "val_cand>0": c1 > 0,
    "test_cand=1": c2 <= 1,
    "test_cand 2-5": (c2 >= 2) & (c2 <= 5),
    "test_cand>5": c2 > 5,
    "hist_users=0": c16 == 0,
    "hist_users 1-10": (c16 >= 1) & (c16 <= 10),
    "hist_users>10": c16 > 10,
}


def shift(ra, rb):
    d = rb - ra
    return {
        k: {
            "share": round(float(m.mean()), 4),
            "all": round(float(d[m].mean()), 4),
            "public": round(float(d[m & pub].mean()), 4),
        }
        for k, m in B.items()
    }


out = {"test_rows": int(len(items)), "public_rows": int(pub.sum())}
r_old, r_new = rank_pct(load_sub(OLD)), rank_pct(load_sub(NEW))
out["corr_old_new"] = round(float(np.corrcoef(r_old, r_new)[0, 1]), 4)
out["sub_new_minus_old"] = shift(r_old, r_new)
for base, ft in [
    ("night_dcn_mlm/snapshots/c3", "ftval_mainc3_lr3_e1"),
    ("main_t4c4/snapshots/c1", "ftval_t4c4_s0"),
]:
    rb = rank_pct(np.load(f"{RUNS}/{base}/test_scores.npy").astype(np.float64))
    rf = rank_pct(np.load(f"{RUNS}/{ft}/test_scores.npy").astype(np.float64))
    out[f"test {base} -> {ft}"] = {
        "corr": round(float(np.corrcoef(rb, rf)[0, 1]), 4),
        "shift": shift(rb, rf),
    }
print(json.dumps(out, ensure_ascii=False, indent=1))
