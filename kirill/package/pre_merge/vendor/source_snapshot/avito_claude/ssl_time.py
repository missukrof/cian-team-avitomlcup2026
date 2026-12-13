"""Does the SSL gain over the base blend grow with time inside val (test is later still)? Per-quarter NDCG of base vs SSL blends,
and by feed cold share.
python ssl_time.py
"""

import numpy as np

from blend import combine, evaluate
from train_nn import Split

L = "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1"
BL = {
    "base": L + ",seed102_lag/snapshots/c3:2",
    "rep102": L + ",seed103_ssl/snapshots/c1:2",
    "rep102ft": L + ",ftval_sslc1_s0:1,ftval_sslc1_s1:1",
    "ssl_ft_only": "ftval_sslc1_s0:1,ftval_sslc1_s1:1",
    "lag_ft_only": "ftval_lagc2_s0:1,ftval_lagc2_s1:1",
}
va = Split("val", stats=True)
ts = np.asarray(va.a["timestamp"])
q = np.digitize(ts, np.quantile(ts, [0.25, 0.5, 0.75]))
fid = np.repeat(np.arange(len(va)), va.n_cand)
cold = (
    np.bincount(fid, weights=(np.asarray(va.st)[:, 0] == 0), minlength=len(va))
    / va.n_cand
)
cq = np.digitize(cold, np.quantile(cold, [0.25, 0.5, 0.75]))
nd = {}
for k, r in BL.items():
    runs = [(x.split(":")[0], float(x.split(":")[1])) for x in r.split(",")]
    tot, _ = combine(va, "val", runs, True)
    nd[k] = evaluate(va, tot)[1]
for k in BL:
    d = nd[k] - nd["base"]
    print(
        k.ljust(12),
        "all %.5f" % nd[k].mean(),
        "| time q:",
        " ".join("%+.5f" % d[q == i].mean() for i in range(4)),
        "| cold q:",
        " ".join("%+.5f" % d[cq == i].mean() for i in range(4)),
        "| se %.5f" % (d.std() / np.sqrt(len(d))),
    )
d = nd["ssl_ft_only"] - nd["lag_ft_only"]
print(
    "ssl-lag ft  time q:",
    " ".join("%+.5f" % d[q == i].mean() for i in range(4)),
    "| cold q:",
    " ".join("%+.5f" % d[cq == i].mean() for i in range(4)),
)
print(
    "cold share by cold q:", " ".join("%.3f" % cold[cq == i].mean() for i in range(4))
)
