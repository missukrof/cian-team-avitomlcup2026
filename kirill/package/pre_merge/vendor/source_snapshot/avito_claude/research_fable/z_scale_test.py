"""06.11 night: is the z term on test scaled like on val? Spread of the rank blend, of the z blend (lines only) and of V11's z on test vs val;
share of the z05 candidate's test score variance coming from z; ties in test line scores."""

import os, sys, json, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import blend as B
from train_nn import Split

RUNS = "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2,ftval_m24c2_lo_s0:2,ftval_m24c2_lo_s1:2,ftval_m28c3_lo_s0:1,ftval_m28c3_lo_s1:1"
runs = [(x.split(":")[0], float(x.split(":")[1])) for x in RUNS.split(",")]
out = {}
for nm, sp, extras in [
    ("val", Split("val"), ()),
    ("test", Split("test"), [("ext/codex_v11.parquet", 1.5556)]),
]:
    B.MODE = "rank"
    r, _ = B.combine(sp, nm, runs, False, extras)
    B.MODE = "z"
    z, _ = B.combine(sp, nm, runs, False, extras)
    B.MODE = "rank"
    d = {
        "rank_std": round(float(r.std()), 4),
        "z_std": round(float(z.std()), 4),
        "corr_rank_z": round(float(np.corrcoef(r, z)[0, 1]), 4),
        "eps005_share_of_var": round(float((0.05 * z).var() / (r + 0.05 * z).var()), 4),
    }
    if extras:
        B.MODE = "z"
        zl, _ = B.combine(sp, nm, runs, False, ())
        zv = B.feed_rank(sp, B.extra_scores(sp, extras[0][0]))
        B.MODE = "rank"
        d.update(
            {
                "z_lines_only_std": round(float(zl.std()), 4),
                "z_v11_std": round(float(zv.std()), 4),
                "corr_z_lines_v11": round(float(np.corrcoef(zl, zv)[0, 1]), 4),
                "v11_unique_values": int(
                    len(np.unique(B.extra_scores(sp, extras[0][0])))
                ),
            }
        )
    s = np.load(f"{B.RUNS}/ftval_m17c3_lo_s0/{nm}_scores.npy")
    d["m17c3_s0_unique"] = int(len(np.unique(s)))
    d["m17c3_s0_float16_exact"] = round(
        float((s.astype(np.float16).astype(np.float32) == s).mean()), 4
    )
    out[nm] = d
    print(nm, json.dumps(d), flush=True)
json.dump(out, open("research_fable/z_scale_test.json", "w"), indent=1)
print("done", flush=True)
