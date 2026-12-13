import sys, os, json, numpy as np

os.chdir("work/avito_claude")
sys.path.insert(0, ".")
from train_nn_v9 import Split

for name in ("val", "test", "train"):
    sp = Split(name)
    feeds = (
        np.arange(len(sp))
        if name != "train"
        else np.random.default_rng(0).choice(len(sp), 30000, replace=False)
    )
    nm = rep = feeds_rep = 0
    ncmp = 0
    ambig = 0
    for f in feeds:
        a, b = sp.h_off[f], sp.h_off[f + 1]
        it = np.asarray(sp.a["h_item"][a:b])
        em = np.asarray(sp.a["h_emb"][a:b])
        m = (em < 0) & (it > 0)
        if not m.any():
            continue
        mi = it[m]
        u, inv, c = np.unique(mi, return_inverse=True, return_counts=True)
        r = c[inv] > 1
        nm += m.sum()
        rep += r.sum()
        feeds_rep += r.any()
        # ambiguity: same (cat, et, src) group among missing events holds both repeats and different items
        key = (
            np.asarray(sp.a["h_cat"][a:b])[m].astype(np.int64) * 1000
            + np.asarray(sp.a["h_et"][a:b])[m] * 40
            + np.asarray(sp.a["h_src"][a:b])[m]
        )
        for k in np.unique(key):
            g = mi[key == k]
            if len(g) > 1:
                ncmp += 1
                ambig += (len(np.unique(g)) < len(g)) and (len(np.unique(g)) > 1)
    print(
        name,
        json.dumps(
            {
                "missing_events": int(nm),
                "missing_with_repeat_share": rep / max(nm, 1),
                "feeds_with_missing_repeat_share": feeds_rep / len(feeds),
                "groups_ge2": ncmp,
                "groups_mixed_share": ambig / max(ncmp, 1),
            }
        ),
        flush=True,
    )
