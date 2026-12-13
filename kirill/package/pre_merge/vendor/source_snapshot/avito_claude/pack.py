"""Pack competition parquet shards into flat numpy arrays for fast NN training.

Layout per split in OUT/<split>/:
  feeds_*.npy   one row per feed (feed_id, timestamp, user_id, n_cand, n_hist, user_emb[128])
  cand_*.npy    one row per candidate (emb_idx, item_id, cat, f[5], pos, target)
  hist_*.npy    one row per history event (emb_idx, item_id, cat, etype, src)
Feeds keep shard order; candidate and history rows follow feed order.
"""

import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

DATA = "work/avito_jupyter_bundle/work/data/competition"
OUT = "work/tmp/avito_claude/packed"

CAND_COLS = [
    "item_id__embedding_idx",
    "item_id",
    "category_id",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
]
HIST_COLS = [
    "history__item_id__embedding_idx",
    "history__item_id",
    "history__category_id",
    "history__event_type",
    "history__event_source",
]


def flat(t, c, dtype):
    return (
        pc.list_flatten(t[c]).to_numpy(zero_copy_only=False).astype(dtype, copy=False)
    )


def pack_shard(args):
    split, i, path = args
    out = f"{OUT}/{split}/shards/{i:04d}.npz"
    if os.path.exists(out):
        return out
    t = pq.read_table(path)
    names = set(t.column_names)
    n = t.num_rows
    res = {
        "feed_id": t["feed_id"].to_numpy().astype(np.int32),
        "timestamp": t["timestamp"].to_numpy().astype(np.int32),
        "user_id": t["user_id"].to_numpy().astype(np.int32),
        "n_cand": pc.list_value_length(t["item_id"]).to_numpy().astype(np.int32),
        "n_hist": pc.list_value_length(t["history__item_id"])
        .to_numpy()
        .astype(np.int32),
        "user_emb": flat(t, "user_embedding", np.int8).reshape(n, 128),
        "c_emb": flat(t, "item_id__embedding_idx", np.int32),
        "c_item": flat(t, "item_id", np.int32),
        "c_cat": flat(t, "category_id", np.int8),
        "c_f": np.stack([flat(t, f"f{k}", np.float32) for k in range(1, 6)], 1).astype(
            np.float16
        ),
        "c_pos": flat(t, "pos", np.int16) if "pos" in names else None,
        "c_y": flat(t, "target", np.int8) if "target" in names else None,
        "h_emb": flat(t, "history__item_id__embedding_idx", np.int32),
        "h_item": flat(t, "history__item_id", np.int32),
        "h_cat": flat(t, "history__category_id", np.int8),
        "h_et": flat(t, "history__event_type", np.int8),
        "h_src": flat(t, "history__event_source", np.int8),
    }
    res = {k: v for k, v in res.items() if v is not None}
    assert (
        res["c_emb"].shape[0] == res["n_cand"].sum()
        and res["h_emb"].shape[0] == res["n_hist"].sum()
    )
    tmp = out + ".tmp.npz"
    np.savez(tmp, **res)
    os.replace(tmp, out)
    return out


def merge(split, shard_files):
    parts = [dict(np.load(f)) for f in shard_files]
    keys = parts[0].keys()
    meta = {}
    for k in keys:
        arr = np.concatenate([p[k] for p in parts])
        np.save(f"{OUT}/{split}/{k}.npy", arr)
        meta[k] = [list(arr.shape), str(arr.dtype)]
    meta["feeds"] = int(sum(len(p["feed_id"]) for p in parts))
    with open(f"{OUT}/{split}/meta.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def main(splits, workers):
    for split in splits:
        t0 = time.time()
        files = sorted(glob.glob(f"{DATA}/{split}/impressions/*.parquet"))
        os.makedirs(f"{OUT}/{split}/shards", exist_ok=True)
        with Pool(workers) as pool:
            shard_files = pool.map(
                pack_shard, [(split, i, f) for i, f in enumerate(files)], chunksize=1
            )
        meta = merge(split, shard_files)
        for f in shard_files:
            os.remove(f)
        print(
            split,
            "files",
            len(files),
            "feeds",
            meta["feeds"],
            "sec",
            round(time.time() - t0, 1),
            flush=True,
        )
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main(sys.argv[1].split(","), int(sys.argv[2]))
