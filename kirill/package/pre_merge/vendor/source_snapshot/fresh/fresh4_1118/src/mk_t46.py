# fresh4: run list "t46" = eq46 with every head that reads f5w replaced by its re-fine-tune on test-horizon worlds (f5wt). usage: python mk_t46.py > runs.txt
import os

E = open("work/fresh2_1117/subs/f2_eq46_runs.txt").read().strip().split(",")
F5 = {"aa", "w", "u", "s", "p", "y", "z", "t", "x", "l", "h", "q", "r"}
AB = {
    "d_ab_cd03_s2:best": "t_ab_full_ab_best_s2_c0.3_m600000:best",
    "d_ab_cd05:best": "t_ab_full_ab_best_s1_c0.5_m600000:best",
    "d_ab_cd03L:best": "t_ab_full_ab_best_s1_c0.3_m1500000:best",
    "d_ab_ist2c:best": "t_ic_full_ab_best:best",
}
out = []
for r in E:
    if r in AB:
        out.append(AB[r])
        continue
    p = r.split("_")
    if p[0] in ("e", "g") and p[1] in ("cd", "ic") and p[3] in F5:
        out.append("t_" + p[1] + "_" + "_".join(p[2:]))
        continue
    out.append(r)
miss = [
    r
    for r in out
    if r.startswith("t_")
    and not os.path.exists(
        f"work/fresh4_1118/runs/{r.split(':')[0]}/test_pred_best.npy"
    )
]
import sys

print(",".join(out))
print("replaced", sum(a != b for a, b in zip(E, out)), "missing", miss, file=sys.stderr)
