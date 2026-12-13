"""Item statistics from randomized val labels -> PACK/<split>/c_vstats.npy (float32, rows x 2): impressions and contacts of
the item in val feeds, own feed excluded for val rows."""

import json

import numpy as np

PACK = "work/tmp/avito_claude/packed"


def col(split, k):
    return np.load(f"{PACK}/{split}/{k}.npy", mmap_mode="r")


def main():
    vi = np.asarray(col("val", "c_item")).astype(np.int64)
    vy = np.asarray(col("val", "c_y")).astype(np.float64)
    u, inv, cnt = np.unique(vi, return_inverse=True, return_counts=True)
    pos = np.bincount(inv, weights=vy)
    for split in ["train", "val", "test"]:
        it = np.asarray(col(split, "c_item")).astype(np.int64)
        idx = np.minimum(np.searchsorted(u, it), len(u) - 1)
        hit = u[idx] == it
        imp = np.where(hit, cnt[idx], 0).astype(np.float64)
        p = np.where(hit, pos[idx], 0.0)
        if split == "val":
            imp -= 1
            p -= vy
        out = np.stack([imp, p], 1).astype(np.float32)
        np.save(f"{PACK}/{split}/c_vstats.npy", out)
        print(
            split,
            out.shape,
            "share with other val impressions",
            round(float((imp > 0).mean()), 4),
            "with other val contacts",
            round(float((p > 0).mean()), 4),
            flush=True,
        )
    print(json.dumps({"val_items": int(len(u)), "val_rate": float(vy.mean())}))


if __name__ == "__main__":
    main()
