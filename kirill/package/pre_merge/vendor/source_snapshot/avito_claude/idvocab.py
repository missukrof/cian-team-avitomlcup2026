"""Item_id vocabulary for learned id embeddings -> ~/avito_claude/idvocab/id_map.npy (int32, index = item_id, 0 = unknown).
An item gets its own row if it occurs at least --min times in train (as a candidate or a history event); ids are numbered by
frequency. Prints the vocabulary size and the coverage of val/test candidates and history events.
python idvocab.py --min 5
"""

import argparse
import json
import os

import numpy as np

PACK = "work/tmp/avito_claude/packed"
OUT = os.path.expanduser("~/avito_claude/idvocab")

ap = argparse.ArgumentParser()
ap.add_argument("--min", type=int, default=5)
ap.add_argument("--max-v", type=int, default=4_000_000)
args = ap.parse_args()
arr = {
    f"{s}/{k}": np.load(f"{PACK}/{s}/{k}.npy", mmap_mode="r")
    for s in ("train", "val", "test")
    for k in ("c_item", "h_item")
}
mx = max(int(a.max()) for a in arr.values()) + 1
cnt = np.zeros(mx, np.int64)
for k in ("train/c_item", "train/h_item"):
    a = arr[k]
    for s in range(0, len(a), 200_000_000):
        cnt += np.bincount(np.asarray(a[s : s + 200_000_000]), minlength=mx)
cnt[0] = 0
keep = np.flatnonzero(cnt >= args.min)
keep = keep[np.argsort(-cnt[keep], kind="stable")][: args.max_v]
m = np.zeros(mx, np.int32)
m[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
os.makedirs(OUT, exist_ok=True)
np.save(f"{OUT}/id_map.npy", m)
info = {
    "min": args.min,
    "V": int(len(keep)),
    "max_item": mx - 1,
    "min_count_kept": int(cnt[keep[-1]]),
}
for k, a in arr.items():
    a = np.asarray(a)
    info[f"cover_{k}"] = round(float((m[a] > 0).mean()), 4)
print(json.dumps(info))
json.dump(info, open(f"{OUT}/info.json", "w"))
