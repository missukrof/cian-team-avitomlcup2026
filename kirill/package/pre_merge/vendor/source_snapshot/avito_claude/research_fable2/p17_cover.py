"""10.11 (Fable, section 17 of the branches note): coverage checks for feature candidates. CPU, read-only.
(1) item table of f1-f5: every item that is a candidate in train / val / test, mean of f over its shows; stability of f per item (ICC).
(2) share of history events of val / test feeds whose item has f (was a candidate somewhere), by recency, by event type, per feed.
(3) content duplicates: items with byte-identical content embedding; share of cold val / test candidates with a duplicate among train candidates.
Writes research_fable2/p17_cover.{json,log}."""

import json, os, sys, time

os.environ["OMP_NUM_THREADS"] = "8"
import numpy as np

os.chdir(os.path.expanduser("~/avito_claude"))
OUT = "research_fable2"
PACK = "work/tmp/avito_claude/packed"
DATA = "work/avito_jupyter_bundle/work/data/competition"
assert not os.path.exists(f"{OUT}/p17_cover.json")
t0 = time.time()
LOG = open(f"{OUT}/p17_cover.log", "x")


def log(*a):
    s = f"[{time.time() - t0:7.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def A(split, k):
    return np.load(f"{PACK}/{split}/{k}.npy", mmap_mode="r")


def r4(x):
    return round(float(x), 4)


out = {}
SP = ("train", "val", "test")
pf = np.load(f"{OUT}/l_last2_perfeed.npz")
log("perfeed keys", {k: pf[k].shape for k in pf.files})
# ---------- (1) item table
items = [np.asarray(A(s, "c_item")).astype(np.int64) for s in SP]
nrow = [len(x) for x in items]
log("rows", nrow)
uniq, inv = np.unique(np.concatenate(items), return_inverse=True)
del items
cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
cnt_tr = np.bincount(inv[: nrow[0]], minlength=len(uniq))
log("items with f", len(uniq), "in train", int((cnt_tr > 0).sum()))
out["items_with_f"] = int(len(uniq))
out["items_with_f_train"] = int((cnt_tr > 0).sum())
mean = np.zeros((len(uniq), 5), np.float32)
icc = {}
multi = cnt[inv] >= 2
n2 = int(multi.sum())
g2 = int((cnt >= 2).sum())
for k in range(5):
    x = np.concatenate([np.asarray(A(s, "c_f")[:, k]).astype(np.float64) for s in SP])
    m = np.bincount(inv, weights=x, minlength=len(uniq)) / cnt
    mean[:, k] = m
    d = (x - m[inv])[multi]
    msw = float((d * d).sum() / (n2 - g2))
    tot = float(x[multi].var())
    icc[f"f{k + 1}"] = r4(1 - msw / tot)
    log(
        "f",
        k + 1,
        "icc",
        icc[f"f{k + 1}"],
        "total sd",
        r4(np.sqrt(tot)),
        "within sd",
        r4(np.sqrt(msw)),
    )
    del x, d
out["icc_item"] = icc
out["rows_of_items_with_2plus_shows"] = r4(n2 / len(inv))
del inv, multi
np.save(f"{OUT}/p17_item_ids.npy", uniq)
np.save(f"{OUT}/p17_item_fmean.npy", mean)
np.save(f"{OUT}/p17_item_cnt.npy", cnt.astype(np.int32))
np.save(f"{OUT}/p17_item_cnt_train.npy", cnt_tr.astype(np.int32))


# ---------- (2) history coverage
def hist_cover(s, fmask=None, tag=""):
    hi = np.asarray(A(s, "h_item")).astype(np.int64)
    nh = np.asarray(A(s, "n_hist")).astype(np.int64)
    et = np.asarray(A(s, "h_et"))
    ho = np.r_[0, np.cumsum(nh)]
    fid = np.repeat(np.arange(len(nh)), nh)
    loc = np.arange(len(hi)) - np.repeat(ho[:-1], nh)
    j = np.minimum(np.searchsorted(uniq, hi), len(uniq) - 1)
    valid = hi > 0
    hit = (uniq[j] == hi) & valid
    hit_tr = hit & (cnt_tr[j] > 0)
    sel = np.ones(len(hi), bool) if fmask is None else fmask[fid]
    r = {
        "feeds": int(len(nh) if fmask is None else fmask.sum()),
        "events": int(sel.sum()),
        "events_valid_item": r4(valid[sel].mean()),
        "covered": r4(hit[sel].mean()),
        "covered_by_train_shows": r4(hit_tr[sel].mean()),
        "covered_recent8": r4(hit[sel & (loc < 8)].mean()),
        "covered_recent32": r4(hit[sel & (loc < 32)].mean()),
        "covered_deep64plus": r4(hit[sel & (loc >= 64)].mean()),
        "covered_by_event_type": {
            str(t): [r4(hit[sel & (et == t)].mean()), r4((et[sel] == t).mean())]
            for t in range(1, 11)
        },
    }
    uq = np.unique(hi[sel & valid])
    ju = np.minimum(np.searchsorted(uniq, uq), len(uniq) - 1)
    r["distinct_items_covered"] = r4((uniq[ju] == uq).mean())
    pc = np.bincount(fid, weights=hit, minlength=len(nh))
    pc = pc if fmask is None else pc[fmask]
    r["covered_events_per_feed_q10_25_50_75_90"] = [
        float(x) for x in np.quantile(pc, [0.1, 0.25, 0.5, 0.75, 0.9])
    ]
    r["feeds_with_covered_ge_1_5_20"] = [
        r4((pc >= 1).mean()),
        r4((pc >= 5).mean()),
        r4((pc >= 20).mean()),
    ]
    out[f"hist_cover_{s}{tag}"] = r
    log("hist cover", s, tag, json.dumps(r))


hist_cover("val")
hist_cover("test")
lastk = [k for k in pf.files if "last" in k.lower()]
log("last keys", lastk)
if lastk:
    lm = pf[lastk[0]].astype(bool)
    if len(lm) == len(A("val", "n_hist")):
        hist_cover("val", lm, "_last")
# ---------- (3) content duplicates (byte-identical embedding)
rng = np.random.default_rng(17)
w = rng.integers(1, 2**62, 128, dtype=np.int64) | 1


def emb(split):
    em = json.load(open(f"{DATA}/{split}/item_embeddings/data.meta"))
    return np.memmap(
        f"{DATA}/{split}/item_embeddings/data.memmap",
        mode="r",
        dtype=em["dtype"],
        shape=tuple(em["shape"]),
        order=em["order"],
    )


def hashes(E, step=2_000_000):
    h = np.empty(E.shape[0], np.int64)
    for a in range(0, E.shape[0], step):
        h[a : a + step] = np.asarray(E[a : a + step]).astype(np.int64) @ w
    return h


H = {}
for s in SP:
    E = emb(s)
    H[s] = hashes(E)
    log("hashed", s, E.shape, "distinct vectors", int(len(np.unique(H[s]))))
    out[f"emb_rows_{s}"] = int(E.shape[0])
    out[f"emb_distinct_vectors_{s}"] = int(len(np.unique(H[s])))
ce = np.asarray(A("train", "c_emb")).astype(np.int64)
ci = np.asarray(A("train", "c_item")).astype(np.int64)
ok = ce >= 0
ui, idx = np.unique(ci[ok], return_index=True)
hk = H["train"][ce[ok][idx]]
it = ui
uh, ucount = np.unique(hk, return_counts=True)
log(
    "train candidate items with embedding",
    len(it),
    "distinct vectors",
    len(uh),
    "vectors shared by 2+ items",
    int((ucount >= 2).sum()),
)
out["train_cand_items_with_emb"] = int(len(it))
out["train_cand_distinct_vectors"] = int(len(uh))
out["train_cand_items_in_shared_vectors"] = r4(ucount[ucount >= 2].sum() / len(it))
np.save(f"{OUT}/p17_trvec_hash.npy", uh)
np.save(f"{OUT}/p17_trvec_nitems.npy", ucount.astype(np.int32))
tr_items = uniq[cnt_tr > 0]
for s in ("val", "test"):
    ce = np.asarray(A(s, "c_emb")).astype(np.int64)
    ci = np.asarray(A(s, "c_item")).astype(np.int64)
    has = ce >= 0
    hv = np.where(has, H[s][np.maximum(ce, 0)], 0)
    j = np.minimum(np.searchsorted(uh, hv), len(uh) - 1)
    m = (uh[j] == hv) & has
    jt = np.minimum(np.searchsorted(tr_items, ci), len(tr_items) - 1)
    warm = tr_items[jt] == ci
    other = m & ((~warm) | (ucount[j] >= 2))
    r = {
        "rows": int(len(ci)),
        "has_embedding": r4(has.mean()),
        "cold_rows": r4((~warm).mean()),
        "cold_rows_with_train_duplicate": r4(m[~warm].mean()),
        "warm_rows_with_other_item_same_vector": r4((ucount[j] >= 2)[warm & m].mean())
        if (warm & m).any()
        else None,
        "rows_with_other_train_item_same_vector": r4(other.mean()),
    }
    if s == "val":
        y = np.asarray(A("val", "c_y")).astype(np.float64)
        r["ctr_all"] = r4(y.mean())
        r["ctr_cold"] = r4(y[~warm].mean())
        r["ctr_cold_with_duplicate"] = r4(y[(~warm) & m].mean())
    out[f"dup_{s}"] = r
    log("dup", s, json.dumps(r))
json.dump(out, open(f"{OUT}/p17_cover.json", "w"), indent=1, ensure_ascii=False)
log("DONE")
