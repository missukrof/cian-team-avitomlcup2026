import sys, os, json, time, numpy as np

os.chdir("work/avito_claude")
sys.path.insert(0, ".")
from train_nn_v9 import Split

t0 = time.time()


def have(sp):
    """sorted unique item ids that have an embedding somewhere in this split (candidates or history)"""
    parts = []
    for it, em in (("c_item", "c_emb"), ("h_item", "h_emb")):
        n = len(sp.a[it])
        for s in range(0, n, 100_000_000):
            i = np.asarray(sp.a[it][s : s + 100_000_000])
            e = np.asarray(sp.a[em][s : s + 100_000_000])
            parts.append(np.unique(i[(e >= 0) & (i > 0)]))
    return np.unique(np.concatenate(parts))


S = {n: Split(n) for n in ("train", "val", "test")}
H = {n: have(S[n]) for n in S}
print("have", {n: len(v) for n, v in H.items()}, round(time.time() - t0), flush=True)
out = {}
for n in ("val", "test", "train"):
    sp = S[n]
    nh = len(sp.a["h_item"])
    rows = (
        np.arange(nh)
        if n != "train"
        else np.sort(np.random.default_rng(0).choice(nh, 20_000_000, replace=False))
    )
    it = np.asarray(sp.a["h_item"][rows])
    em = np.asarray(sp.a["h_emb"][rows])
    miss = (em < 0) & (it > 0)
    r = {
        "events": len(rows),
        "missing": int(miss.sum()),
        "missing_share": float(miss.mean()),
        "item0_share": float((it == 0).mean()),
    }
    mi = it[miss]
    got = np.zeros(len(mi), bool)
    for src in [n] + [m for m in ("val", "train", "test") if m != n]:
        if n == "train" and src != "train":
            continue  # train may use only itself (no future)
        if n == "val" and src == "test":
            continue
        h = H[src]
        f = np.isin(mi, h) & ~got
        r[f"filled_from_{src}"] = int(f.sum())
        got |= f
    r["filled_total"] = int(got.sum())
    r["filled_share_of_missing"] = float(got.mean()) if len(got) else 0.0
    r["filled_share_of_all_events"] = float(got.sum() / len(rows))
    out[n] = r
    print(n, json.dumps(r), round(time.time() - t0), flush=True)
