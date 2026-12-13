"""Inference-only probe: fill history events without an embedding in val from the train table (same item_id), score val with
existing nets with and without the fill, compare NDCG (no correction). No retraining."""

import sys, os, json, time, numpy as np, torch

os.chdir("work/avito_claude")
sys.path.insert(0, ".")
import train_nn_v9 as T
from blend import evaluate

t0 = time.time()
va, tr = T.Split("val", True), T.Split("train")
hi, he = np.asarray(va.a["h_item"]), np.asarray(va.a["h_emb"]).copy()
miss = (he < 0) & (hi > 0)
need = np.unique(hi[miss])
found_item, found_row = [], []
for it, em in (("c_item", "c_emb"), ("h_item", "h_emb")):
    n = len(tr.a[it])
    for s in range(0, n, 100_000_000):
        i = np.asarray(tr.a[it][s : s + 100_000_000])
        e = np.asarray(tr.a[em][s : s + 100_000_000])
        m = (e >= 0) & np.isin(i, need)
        found_item.append(i[m])
        found_row.append(e[m])
fi, fr = np.concatenate(found_item), np.concatenate(found_row)
fi, k = np.unique(fi, return_index=True)
fr = fr[k]
print("need", len(need), "found", len(fi), round(time.time() - t0), flush=True)
extra = np.asarray(tr.emb[np.sort(fr)])
order = np.argsort(fr)
rows_sorted = np.sort(fr)
# position of each found item's row inside extra
pos_in_extra = np.empty(len(fr), np.int64)
pos_in_extra[order] = np.arange(len(fr))
N0 = va.emb.shape[0]
idx = np.searchsorted(fi, hi[miss])
ok = (idx < len(fi)) & (fi[np.minimum(idx, len(fi) - 1)] == hi[miss])
new = he[miss]
new[ok] = N0 + pos_in_extra[idx[ok]]
he[miss] = new
print("filled events", int(ok.sum()), "of missing", int(miss.sum()), flush=True)
emb0 = va.emb
emb1 = np.concatenate([np.asarray(emb0), extra])
res = {}
for net in ("seed102_lag/snapshots/c3", "main_t4c4/snapshots/c1"):
    ck = torch.load(f"{T.RUNS}/{net}/model.pt", map_location="cuda", weights_only=False)
    m = T.build_model(ck["args"]).cuda()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    for tag in ("plain", "filled"):
        if tag == "filled":
            va.emb = emb1
            va.a["h_emb"] = he
        else:
            va.emb = emb0
            va.a["h_emb"] = np.asarray(T.Split("val").a["h_emb"])
        s = T.predict(m, va, "cuda", workers=0)
        s = np.asarray(s[0] if isinstance(s, tuple) else s, np.float64)
        res[f"{net}|{tag}"] = evaluate(va, s)[0]
        print(
            net,
            tag,
            json.dumps(res[f"{net}|{tag}"]),
            round(time.time() - t0),
            flush=True,
        )
