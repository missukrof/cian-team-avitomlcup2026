# fresh4: eq46 vs t46 (heads with f5w replaced by their f5wt re-fine-tunes) on saved val and val-f5x.
# A replacement is used only if both its saved val pred and its val-f5x pred exist (partial campaign -> partial t46).
import sys, os, subprocess, numpy as np

sys.path.insert(0, "work/fresh4_1118/src")
from ev4 import *

E = open("work/fresh2_1117/subs/f2_eq46_runs.txt").read().strip().split(",")
T = (
    subprocess.run(
        [sys.executable, "work/fresh4_1118/src/mk_t46.py"],
        capture_output=True,
        text=True,
    )
    .stdout.strip()
    .split(",")
)
ok = lambda t: (
    os.path.exists(f"{RD(t.split(':')[0]) or '/nonexistent'}/val_pred_best.npy")
    and os.path.exists(f"{P4}/f5x/val_{t.split(':')[0]}_best.npy")
)
T = [t if (t == e or ok(t)) else e for t, e in zip(T, E)]
rep = [(e, t) for e, t in zip(E, T) if e != t]
print(
    "replaced",
    len(rep),
    "of 30:",
    ", ".join(t.split(":")[0].replace("t_", "") for _, t in rep),
    flush=True,
)
open("work/fresh4_1118/src/t46_runs.txt", "w").write(",".join(T))
for v in ["saved", "f5x"]:
    ZE = {r: fz(load(v, r)) for r in E}
    ZT = {r: (ZE[r] if r in ZE else fz(load(v, r))) for r in T}
    _, s = line(fz(sum(ZE.values())))
    print(f"{v:6s} eq46 {s}", flush=True)
    _, s = line(fz(sum(ZT.values())))
    print(f"{v:6s} t46  {s}", flush=True)
    for g, f in [
        ("cd", lambda r: "_cd" in r or "cd0" in r or "_c0." in r),
        ("ic", lambda r: "_ic" in r or "ist2c" in r),
    ]:
        a = [r for r in E if f(r)]
        b = [r for r in T if f(r)]
        _, s1 = line(fz(sum(ZE[r] for r in a)))
        _, s2 = line(fz(sum(ZT[r] for r in b)))
        print(f"{v:6s}   [{g}] e {s1} | t {s2}", flush=True)
print("t46 eval done")
