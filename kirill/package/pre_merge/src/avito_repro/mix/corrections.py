"""Future corrections added to the mix score.

Two parts:
1. Model part. Tree models (versions leak3, leak4, leak5) predict from what happened to an
   item after the feed how much more or less likely it was contacted. Their outputs are
   centered on the val rows that have any future data and set to zero elsewhere, averaged
   over versions, clipped and multiplied by k.
2. Bucket part ("ext"). Rows are bucketed by the age feature f5; each bucket gets the
   relative lift of the contact rate measured on val, scaled by a group coefficient.
"""

import numpy as np

EXT_GROUPS = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
EXT_K_DEFAULT = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
N_BUCKETS = 19


def versions_of(cfg):
    avg = cfg.get("avg_with") or []
    avg = [avg] if isinstance(avg, str) else list(avg)
    return [cfg.get("ver", "leak3"), *avg]


def load_adjustment(adj_dir, version, with_test=True):
    """Centered adjustment of one model version for val (and test) plus coverage masks."""
    val = np.load(adj_dir / f"{version}_adj_val.npy").astype(np.float64)
    x_val = np.load(adj_dir / f"{version}_X_val.npy")
    covered_val = np.isfinite(x_val[:, 5]) | (x_val[:, 21] > 0) | (x_val[:, 22] > 0)
    center = val[covered_val].mean()
    out = {
        "val": np.where(covered_val, val - center, 0.0),
        "covered_val": covered_val,
        "center": float(center),
    }
    if with_test:
        test = np.load(adj_dir / f"{version}_adj_test.npy").astype(np.float64)
        covered_test = np.load(adj_dir / f"{version}_hasfut_test.npy")
        out["test"] = np.where(covered_test, test - center, 0.0)
        out["covered_test"] = covered_test
    return out


def _squash(cfg, a):
    if cfg.get("tanh"):
        t = cfg["tanh"]
        return cfg["k"] * t * np.tanh(a / t)
    c = cfg.get("clip", 99.0)
    return cfg["k"] * np.clip(a, -c, c)


def build(cfg, layout, val_labels, with_test=True):
    """Correction vectors for val (and test) and the numbers reported next to a mix."""
    if cfg.get("min_h") or cfg.get("f5_6"):
        raise NotImplementedError(
            "Options min_h and f5_6 are not used by the kept mixes and are not ported"
        )
    versions = versions_of(cfg)
    parts = [load_adjustment(layout.adjustments, v, with_test) for v in versions]
    splits = ["val", "test"] if with_test else ["val"]
    total = {s: parts[0][s] for s in splits}
    covered = {s: parts[0][f"covered_{s}"] for s in splits}
    for p in parts[1:]:
        for s in splits:
            total[s] = total[s] + p[s]
            covered[s] = covered[s] | p[f"covered_{s}"]
    total = {s: total[s] / len(versions) for s in splits}
    corr = {s: _squash(cfg, total[s]) for s in splits}

    info = {"adj_center_val": round(parts[0]["center"], 4)}
    for i, p in enumerate(parts[1:]):
        info[f"adj_center_val_{i + 2}"] = round(p["center"], 4)
    info["cover_val"] = round(float(covered["val"].mean()), 4)
    if with_test:
        info["cover_test"] = round(float(covered["test"].mean()), 4)
        info["adj_test_mean_covered"] = round(
            float(total["test"][covered["test"]].mean()), 4
        )

    if cfg.get("ext"):
        y = val_labels
        base = y.mean()
        buckets = {
            s: np.load(layout.f5_buckets / f"f5_bucket_ext_{s}.npy") for s in splits
        }
        k_group = cfg.get("ext_k", EXT_K_DEFAULT)
        lift = np.zeros(N_BUCKETS)
        for group, ks in EXT_GROUPS.items():
            for k in ks:
                m = buckets["val"] == k
                lift[k] = (
                    k_group[group] * (y[m].mean() / base - 1) if m.sum() > 50 else 0.0
                )
        corr = {s: corr[s] + lift[buckets[s]] for s in splits}
    # gamma of the manifest scales both parts together (1.25 in the anchor of c36)
    gamma = cfg.get("gamma", 1.0)
    if gamma != 1.0:
        corr = {s: gamma * corr[s] for s in splits}
        info["gamma"] = gamma
    return corr, info
