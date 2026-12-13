"""Probe: long-term user memory from the user's own train feeds, beyond the 256-event history. For val feeds whose user has train
feeds (30%): (1) the user's train contacts (label 1) that are not in the val history any more (older than the window) - max cosine
of a candidate to them vs label, stratified by the max cosine to the visible history (a feature the model has); (2) the user's train
"shown but not interacted" candidates (negative feedback the model never sees) - max cosine of a candidate to the 300 most recent of
them vs label; (3) NDCG effect on val of adding w * feature to a snapshot's scores, weight chosen on one time half, applied to the
other. Vectors: train items through the train embedding table, val candidates through the val table (same 128-d space).
Writes logs/fable_umem_probe.json."""

import json
import os
import sys
import time

import numpy as np

os.chdir("work/avito_claude")
sys.path.insert(0, "work/avito_claude")
PACK = "work/tmp/avito_claude/packed"
DATA = "work/avito_jupyter_bundle/work/data/competition"
SNAP = (
    sys.argv[1] if len(sys.argv) > 1 else "runs/seed103_ssl/snapshots/c2/val_scores.npy"
)
log = open("logs/fable_umem_probe.log", "a")


def say(s):
    log.write(time.strftime("%H:%M:%S ") + s + "\n")
    log.flush()


def load(s):
    d = f"{PACK}/{s}"
    a = {
        k: np.load(f"{d}/{k}.npy", mmap_mode="r")
        for k in json.load(open(f"{d}/meta.json"))
        if k != "feeds"
    }
    em = json.load(open(f"{DATA}/{s}/item_embeddings/data.meta"))
    a["emb"] = np.memmap(
        f"{DATA}/{s}/item_embeddings/data.memmap",
        mode="r",
        dtype=em["dtype"],
        shape=tuple(em["shape"]),
        order=em["order"],
    )
    return a


def unit(v):
    v = v.astype(np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


t0 = time.time()
tr, va = load("train"), load("val")
nc = np.asarray(tr["n_cand"]).astype(np.int64)
u = np.asarray(tr["user_id"]).astype(np.int64)
ts = np.asarray(tr["timestamp"]).astype(np.int64)
y = np.asarray(tr["c_y"]).astype(np.int8)
item = np.asarray(tr["c_item"]).astype(np.int64)
emb = np.asarray(tr["c_emb"]).astype(np.int64)
cu = np.repeat(u, nc)
cts = np.repeat(ts, nc)
say(f"train loaded sec {time.time() - t0:.0f}")
vu = np.asarray(va["user_id"]).astype(np.int64)
vnc = np.asarray(va["n_cand"]).astype(np.int64)
vnh = np.asarray(va["n_hist"]).astype(np.int64)
vco = np.concatenate([[0], np.cumsum(vnc)])
vho = np.concatenate([[0], np.cumsum(vnh)])
vy = np.asarray(va["c_y"]).astype(np.float64)
vitem = np.asarray(va["c_item"]).astype(np.int64)
vemb = np.asarray(va["c_emb"]).astype(np.int64)
users = np.unique(vu[vu > 0])
in_tr = np.isin(cu, users)
say(f"train rows of val users {int(in_tr.sum())}")
cu_, y_, it_, em_, ts_ = cu[in_tr], y[in_tr], item[in_tr], emb[in_tr], cts[in_tr]
order = np.lexsort((-ts_, cu_))  # per user, most recent first
cu_, y_, it_, em_, ts_ = cu_[order], y_[order], it_[order], em_[order], ts_[order]
start = np.flatnonzero(np.r_[True, cu_[1:] != cu_[:-1]])
ends = np.r_[start[1:], len(cu_)]
ustart = dict(zip(cu_[start].tolist(), zip(start.tolist(), ends.tolist())))
feat_c = np.zeros(len(vitem), np.float32)  # max cos to train contacts outside history
feat_n = np.zeros(
    len(vitem), np.float32
)  # max cos to train shown-not-contacted (300 most recent)
feat_h = np.zeros(len(vitem), np.float32)  # max cos to visible history (model has it)
has_c = np.zeros(len(vu), bool)
has_n = np.zeros(len(vu), bool)
n_contacts_out = []
n_contacts_all = []
n_neg = []
for f in range(len(vu)):
    if vu[f] <= 0 or vu[f] not in ustart:
        continue
    a, b = ustart[vu[f]]
    hi = np.asarray(va["h_item"][vho[f] : vho[f + 1]]).astype(np.int64)
    he = np.asarray(va["h_emb"][vho[f] : vho[f + 1]]).astype(np.int64)
    hset = set(hi.tolist())
    cv = unit(va["emb"][np.maximum(vemb[vco[f] : vco[f + 1]], 0)])
    cv[vemb[vco[f] : vco[f + 1]] < 0] = 0
    if len(he):
        hv = unit(va["emb"][np.maximum(he[he >= 0], 0)]) if (he >= 0).any() else None
        if hv is not None:
            feat_h[vco[f] : vco[f + 1]] = (cv @ hv.T).max(1)
    seg_y, seg_it, seg_em = y_[a:b], it_[a:b], em_[a:b]
    pos = (seg_y > 0) & (seg_em >= 0)
    n_contacts_all.append(int((seg_y > 0).sum()))
    outm = pos & ~np.isin(seg_it, hi)
    n_contacts_out.append(int(outm.sum()))
    if outm.any():
        pv = unit(tr["emb"][np.sort(seg_em[outm])])
        feat_c[vco[f] : vco[f + 1]] = (cv @ pv.T).max(1)
        has_c[f] = True
    neg = np.flatnonzero((seg_y == 0) & (seg_em >= 0))[:300]
    n_neg.append(int(len(neg)))
    if len(neg):
        nv = unit(tr["emb"][np.sort(seg_em[neg])])
        feat_n[vco[f] : vco[f + 1]] = (cv @ nv.T).max(1)
        has_n[f] = True
    if f % 2000 == 0:
        say(f"feed {f} sec {time.time() - t0:.0f}")
out = {
    "snapshot": SNAP,
    "val_feeds": int(len(vu)),
    "feeds_user_in_train": int(len(n_contacts_all)),
    "feeds_with_train_contacts_outside_history": int(has_c.sum()),
    "feeds_with_train_negatives": int(has_n.sum()),
    "train_contacts_per_user_q": np.quantile(
        n_contacts_all, [0.25, 0.5, 0.75, 0.9]
    ).tolist()
    if n_contacts_all
    else None,
    "train_contacts_outside_history_q": np.quantile(
        n_contacts_out, [0.25, 0.5, 0.75, 0.9]
    ).tolist()
    if n_contacts_out
    else None,
    "train_negatives_used_q": np.quantile(n_neg, [0.25, 0.5, 0.75, 0.9]).tolist()
    if n_neg
    else None,
}
rows_c = np.repeat(has_c, vnc)
rows_n = np.repeat(has_n, vnc)
edges = [-1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def table(feat, rows):
    r = {}
    b = np.searchsorted(edges, feat, side="right") - 1
    for k in range(len(edges) - 1):
        m = rows & (b == k)
        r[f"{edges[k]}..{edges[k + 1]}"] = {
            "rows": int(m.sum()),
            "label_rate": round(float(vy[m].mean()), 5) if m.any() else None,
        }
    return r


out["label_by_cos_train_contacts"] = table(feat_c, rows_c)
out["label_by_cos_train_negatives"] = table(feat_n, rows_n)
out["label_by_cos_history_same_rows"] = table(feat_h, rows_c)
# stratified: cos to train contacts within cos-to-history buckets
strat = {}
bh = np.searchsorted([-1, 0.5, 0.7, 0.8, 1.01], feat_h, side="right") - 1
for k, nm in enumerate(["h<0.5", "h0.5-0.7", "h0.7-0.8", "h>=0.8"]):
    m = rows_c & (bh == k)
    strat[nm] = {
        "rows": int(m.sum()),
        "contacts_cos<0.6": round(float(vy[m & (feat_c < 0.6)].mean()), 5)
        if (m & (feat_c < 0.6)).any()
        else None,
        "contacts_cos>=0.8": round(float(vy[m & (feat_c >= 0.8)].mean()), 5)
        if (m & (feat_c >= 0.8)).any()
        else None,
    }
out["stratified_by_history_cos"] = strat
# NDCG effect on snapshot scores
import train_nn_v10 as T

spl = T.Split("val", False)
vs = np.load(SNAP).astype(np.float64)
base, nd0 = T.evaluate(spl, vs)
tsv = np.asarray(spl.a["timestamp"])
half = tsv < np.median(tsv)
sd = vs.std()
res = {"base_all": base["val_all"]}
for name, feat, rows in (
    ("train_contacts", feat_c, rows_c),
    ("train_negatives", feat_n, rows_n),
):
    fz = np.where(rows, feat - np.where(rows, feat, 0).sum() / max(rows.sum(), 1), 0.0)
    tab = {}
    for w in (-1.0, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 1.0, 2.0):
        _, nd = T.evaluate(spl, vs + w * sd * fz)
        tab[w] = (float(nd[half].mean()), float(nd[~half].mean()), float(nd.mean()))
    be = max(tab, key=lambda w: tab[w][0])
    bl = max(tab, key=lambda w: tab[w][1])
    res[name] = {
        "grid_early_late_all": {str(w): [round(v, 5) for v in tab[w]] for w in tab},
        "w_early": be,
        "late_gain": round(tab[be][1] - tab[0.0][1], 5),
        "w_late": bl,
        "early_gain": round(tab[bl][0] - tab[0.0][0], 5),
    }
out["ndcg"] = res
out["sec"] = round(time.time() - t0)
json.dump(out, open("logs/fable_umem_probe.json", "w"), indent=1)
say("done")
print(json.dumps(out, indent=1))
