# read-only: resolve every head of the final run list to its test_pred file (same RD order as build5.py), print path, shape, md5 as JSON
import os, sys, json, hashlib, numpy as np

W = "work/fresh_1113"
O = "work/fresh4_1118"
O5 = "work/fresh5_1118"
roots = [
    O5 + "/runs",
    O + "/runs",
    "work/fresh3_1117/runs",
    "work/fresh2_1117/runs",
    W + "/runs",
]
runs = open(sys.argv[1]).read().strip().split(",")
out = {}
for r in dict.fromkeys(runs):
    name, tag = (r.split(":") + ["best"])[:2]
    root = next(x for x in roots if os.path.isdir(f"{x}/{name}"))
    f = f"{root}/{name}/test_pred_{tag}.npy"
    a = np.load(f, mmap_mode="r")
    out[r] = {
        "root": root,
        "file": f,
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "md5": hashlib.md5(open(f, "rb").read()).hexdigest(),
    }
extra = {}
for f in [
    W + "/data/f5corr_model.txt",
    "work/fresh2_1117/subs/f2_eq46_test.npy",
    "work/fresh2_1117/subs/f2_eq46_stack_test.npy",
    W + "/data/leak/test_X.npy",
    W + "/data/leak/test_hasf.npy",
    W + "/data/feat/test_v1_K.npy",
    W + "/data/feat/val_v1_names.json",
    W + "/data/test/ts.npy",
    W + "/data/test/feed_id.npy",
    W + "/data/test/c_item_id.npy",
    "work/avito_claude/research_claude/subs/u49_s42_h49w6.parquet",
    "work/avito_jupyter_bundle/work/data/competition/sample_submission.parquet",
    O5 + "/subs/c_noG_u49.parquet",
    O5 + "/subs/c_noG_u49_test.npy",
]:
    extra[f] = hashlib.md5(open(f, "rb").read()).hexdigest()
json.dump(
    {"heads": out, "inputs": extra},
    open(O5 + "/repo_check/heads_md5.json", "w"),
    indent=1,
)
print("ok", len(out))
