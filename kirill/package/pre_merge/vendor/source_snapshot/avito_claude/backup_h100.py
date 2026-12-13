"""Save what the overnight T4 run needs to $SHARED/kirill/avito_claude_h100/ (stats split in <4 GB parts)."""

import glob, os, shutil, subprocess
import numpy as np

D = os.path.join(os.environ.get("SHARED", "shared"), "kirill/avito_claude_h100")
os.makedirs(f"{D}/stats", exist_ok=True)
A = os.path.expanduser("~/avito_claude")
subprocess.run(
    f"mkdir -p {D}/code {D}/logs && cp {A}/*.py {A}/*.sh {A}/*.txt {D}/code/ 2>/dev/null; cp {A}/logs/*.log {D}/logs/",
    shell=True,
)
for run in [
    "u7_d384_l6_stats_dcn",
    "f1_dcn_mlm_s31",
    "f2_dcn_2ep_s32",
    "u2_d384_l6",
    "u2_ft2a_val_lr1e5",
    "scr_s0_dcn",
    "scr_s1_dcn_mlm",
    "scr_s0b_dcn_seed22",
]:
    src = f"{A}/runs/{run}"
    if os.path.isdir(src):
        os.makedirs(f"{D}/runs/{run}", exist_ok=True)
        for f in glob.glob(f"{src}/*"):
            if not f.endswith("model_last.pt"):
                shutil.copy(f, f"{D}/runs/{run}/")
print("code, logs, runs copied", flush=True)
for split in ["val", "test", "train"]:
    for name in ["c_stats", "c_vstats"]:
        a = np.load(f"work/tmp/avito_claude/packed/{split}/{name}.npy", mmap_mode="r")
        step = 50_000_000
        for i, s in enumerate(range(0, len(a), step)):
            np.save(
                f"{D}/stats/{split}_{name}_part{i:02d}.npy", np.asarray(a[s : s + step])
            )
        print(split, name, a.shape, "parts", i + 1, flush=True)
print("BACKUP DONE", flush=True)
