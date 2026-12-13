import sys, json, numpy as np

sys.path.insert(0, "work/avito_claude")
import os

os.chdir("work/avito_claude")
from train_nn_v9 import Split
from scipy.stats import spearmanr

out = {}


def rk(x):
    return np.argsort(np.argsort(x, kind="stable"), kind="stable")


for name in ("train", "val", "test"):
    sp = Split(name)
    a = sp.a
    rng = np.random.default_rng(0)
    feeds = rng.choice(len(sp), 3000, replace=False)
    r = {}
    for col in ("c_emb", "c_item"):
        x = np.asarray(a[col])
        sp_pos, auc, sp_row = [], [], []
        for f in feeds:
            s, e = sp.c_off[f], sp.c_off[f + 1]
            if e - s < 5:
                continue
            v = x[s:e].astype(np.int64)
            sp_row.append(spearmanr(v, np.arange(e - s)).correlation)
            if "c_pos" in a:
                sp_pos.append(spearmanr(v, np.asarray(a["c_pos"][s:e])).correlation)
            if "c_y" in a:
                y = np.asarray(a["c_y"][s:e])
                if 0 < y.sum() < len(y):
                    rr = rk(v)
                    auc.append(
                        (rr[y > 0].mean() - (y > 0).sum() / 2 + 0.5) / (y == 0).sum()
                        if False
                        else np.mean(rr[y > 0][:, None] < rr[y == 0][None, :])
                        + 0.5 * np.mean(rr[y > 0][:, None] == rr[y == 0][None, :])
                    )
        r[col] = {
            "spearman_vs_row": float(np.nanmean(sp_row)),
            "spearman_vs_pos": float(np.nanmean(sp_pos)) if sp_pos else None,
            "auc_low_first": float(np.mean(auc)) if auc else None,
            "n_auc": len(auc),
        }
    # global: is c_emb increasing over rows (first-appearance order)?
    x = np.asarray(a["c_emb"][:2_000_000]).astype(np.int64)
    m = x >= 0
    first = np.maximum.accumulate(np.where(m, x, -1))
    r["frac_new_max_rows"] = float(np.mean(x[m] == first[m]))
    r["emb_first_rows"] = x[:12].tolist()
    out[name] = r
    print(name, json.dumps(r), flush=True)
