"""10.11 (Fable, section 18 of the branches note): arrays of two new network inputs. CPU; reads the packed cache and research_fable2/p17_item_*.npy,
writes only new files in research_fable2/k3/.

k3_build.py all | s   K3 for every candidate row of train / val / test. Table: item -> sum of unit user embeddings of the feeds (all three
                      splits) that have the item in history ("all": any event type, "s": event types other than 1) and the number of such
                      feeds. Rules of columns 6-16 of c_stats (stats.py): histories of all splits, anonymous feeds (user_id 0) are not in the
                      table, the feeds of the row's own user are removed from the row's value (a clicked candidate enters the later history
                      of the same user, so without this the feature carries the label). A (user, item) pair has an own part only if the item
                      is both a candidate of a feed of the user and in a history of a feed of the user.
                      -> k3/<split>_c_k3_<tag>.npy (rows x 2: number of other users' feeds, cosine of the feed's user embedding to the sum;
                      0 when there are no such feeds), k3/<split>_c_k3_diag_<tag>.npy (rows x 2: cosine without the own-user exclusion, number
                      of own feeds removed) - the second file is for the leak check only.
k3_build.py hist      history-event inputs: k3/<split>_h_fidx.npy (int32 per history row: index of the item in p17_item_ids.npy, -1 if the
                      item was never a candidate) and k3/hf_table.npy ((items + 1) x 4 float32: 2 * (f4 - 0.5), 2 * (f5 - 0.5),
                      log1p(train feeds with the item as a candidate) / 5, 1; the last row is zeros, so index -1 reads "no values").
k3_build.py merge     k3/<split>_c_k3.npy (rows x 4: n_all, cos_all, n_s, cos_s) and k3/<split>_c_k3_diag.npy (rows x 4: cos_all without
                      exclusion, own feeds all, cos_s without exclusion, own feeds s); removes the per-tag parts after the check.
"""

import json, os, sys, time

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import scipy.sparse as sps

MODE = sys.argv[1]
assert MODE in ("all", "s", "hist", "merge"), MODE
HOME = os.path.expanduser("~/avito_claude")
os.chdir(HOME)
PACK = "work/tmp/avito_claude/packed"
SRC = "research_fable2"
OUT = "research_fable2/k3"
SP = ("train", "val", "test")
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
LOG = open(f"{OUT}/k3_build_{MODE}.log", "x")


def log(*a):
    s = f"[{time.time() - t0:7.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def A(s, k):
    return np.load(f"{PACK}/{s}/{k}.npy", mmap_mode="r")


def new(path):
    assert not os.path.exists(path), path
    return path


ids = np.load(f"{SRC}/p17_item_ids.npy")
NI = len(ids)
nf = [len(A(s, "n_cand")) for s in SP]
foff = np.r_[0, np.cumsum(nf)].astype(np.int64)
NF = int(foff[-1])
nrow = [len(A(s, "c_item")) for s in SP]
roff = np.r_[0, np.cumsum(nrow)].astype(np.int64)
R = int(roff[-1])
assert NF < (1 << 22) and NI < (1 << 26), (NF, NI)

if MODE == "merge":
    res = {}
    for si, s in enumerate(SP):
        parts = [np.load(f"{OUT}/{s}_c_k3_{t}.npy") for t in ("all", "s")]
        dparts = [np.load(f"{OUT}/{s}_c_k3_diag_{t}.npy") for t in ("all", "s")]
        x = np.concatenate(parts, 1)
        d = np.concatenate(dparts, 1)
        assert x.shape == (nrow[si], 4) and d.shape == (nrow[si], 4), (x.shape, d.shape)
        assert (
            np.isfinite(x).all()
            and np.isfinite(d).all()
            and (x[:, 0] >= x[:, 2]).all()
            and (np.abs(x[:, [1, 3]]) <= 1.0001).all()
        )
        np.save(new(f"{OUT}/{s}_c_k3.npy"), x)
        np.save(new(f"{OUT}/{s}_c_k3_diag.npy"), d)
        chk = np.load(f"{OUT}/{s}_c_k3.npy", mmap_mode="r")
        assert chk.shape == x.shape and np.array_equal(
            np.asarray(chk[-1000:]), x[-1000:]
        )
        res[s] = {
            "rows": int(nrow[si]),
            "with_all": round(float((x[:, 0] > 0).mean()), 4),
            "with_s": round(float((x[:, 2] > 0).mean()), 4),
            "own_rows_all": round(float((d[:, 1] > 0).mean()), 5),
            "own_rows_s": round(float((d[:, 3] > 0).mean()), 5),
            "cos_all_mean": round(float(x[x[:, 0] > 0, 1].mean()), 4),
            "cos_s_mean": round(float(x[x[:, 2] > 0, 3].mean()), 4),
        }
        log(s, json.dumps(res[s]))
    for s in SP:
        for t in ("all", "s"):
            os.remove(f"{OUT}/{s}_c_k3_{t}.npy")
            os.remove(f"{OUT}/{s}_c_k3_diag_{t}.npy")
    json.dump(res, open(new(f"{OUT}/k3_merge.json"), "w"), indent=1)
    log("DONE")
    sys.exit(0)

MAXID = (
    int(max(int(ids.max()), max(int(np.asarray(A(s, "h_item")).max()) for s in SP))) + 1
)
assert MAXID < 400_000_000, MAXID
idx_of = np.full(MAXID, -1, np.int32)
idx_of[ids] = np.arange(NI, dtype=np.int32)
assert idx_of[0] == -1
log("items", NI, "max item id", MAXID, "feeds", nf, "candidate rows", nrow)

if MODE == "hist":
    for f in [f"{s}_h_fidx.npy" for s in SP] + ["hf_table.npy", "k3_hist.json"]:
        assert not os.path.exists(f"{OUT}/{f}"), f
    fm = np.load(f"{SRC}/p17_item_fmean.npy")
    ctr = np.load(f"{SRC}/p17_item_cnt_train.npy")
    assert fm.shape == (NI, 5) and ctr.shape == (NI,)
    # the item tables must describe the current cache: ids = all candidate items, ctr = train feeds with the item as a candidate
    cj = idx_of[np.asarray(A("train", "c_item"))]
    assert (cj >= 0).all()
    assert np.array_equal(np.bincount(cj, minlength=NI), ctr)
    del cj
    for s in ("val", "test"):
        assert (idx_of[np.asarray(A(s, "c_item"))] >= 0).all()
    k = np.random.default_rng(0).integers(0, nrow[1], 2000)
    j = idx_of[np.asarray(A("val", "c_item"))[k]]
    assert (
        np.abs(fm[j, 3] - np.asarray(A("val", "c_f"))[k, 3].astype(np.float32)).mean()
        < 0.05
    )  # f4 of a show is close to the item mean
    tab = np.zeros((NI + 1, 4), np.float32)
    tab[:NI, 0] = 2 * (fm[:, 3] - 0.5)
    tab[:NI, 1] = 2 * (fm[:, 4] - 0.5)
    tab[:NI, 2] = np.log1p(ctr) / 5
    tab[:NI, 3] = 1.0
    assert np.isfinite(tab).all()
    np.save(new(f"{OUT}/hf_table.npy"), tab)
    res = {
        "items": NI,
        "table_cols": [
            "2*(f4_mean-0.5)",
            "2*(f5_mean-0.5)",
            "log1p(train_cand_feeds)/5",
            "has",
        ],
        "table_mean": [round(float(x), 4) for x in tab[:NI].mean(0)],
        "table_sd": [round(float(x), 4) for x in tab[:NI].std(0)],
    }
    for s in SP:
        hi = np.asarray(A(s, "h_item"))
        nh = np.asarray(A(s, "n_hist")).astype(np.int64)
        jh = np.where(hi > 0, idx_of[np.maximum(hi, 0)], -1).astype(np.int32)
        np.save(new(f"{OUT}/{s}_h_fidx.npy"), jh)
        loc = np.arange(len(hi), dtype=np.int64) - np.repeat(
            np.r_[0, np.cumsum(nh)][:-1], nh
        )
        hit = jh >= 0
        res[s] = {
            "events": int(len(hi)),
            "covered": round(float(hit.mean()), 4),
            "covered_recent8": round(float(hit[loc < 8].mean()), 4),
            "covered_recent32": round(float(hit[loc < 32].mean()), 4),
            "covered_deep64plus": round(float(hit[loc >= 64].mean()), 4),
            "covered_with_train_shows": round(
                float((hit & (tab[jh, 2] > 0)).mean()), 4
            ),
        }
        log(s, json.dumps(res[s]))
        del hi, jh, loc, hit
    json.dump(res, open(new(f"{OUT}/k3_hist.json"), "w"), indent=1)
    log("DONE")
    sys.exit(0)

# ---------------- K3 table for the event filter MODE
for f in (
    [f"{s}_c_k3_{MODE}.npy" for s in SP]
    + [f"{s}_c_k3_diag_{MODE}.npy" for s in SP]
    + [f"k3_build_{MODE}.json"]
):
    assert not os.path.exists(f"{OUT}/{f}"), f
uid = np.concatenate([np.asarray(A(s, "user_id")).astype(np.int64) for s in SP])
assert int(uid.max()) < (1 << 22) and int(uid.min()) >= 0
known = uid > 0
Un = np.concatenate([np.asarray(A(s, "user_emb")) for s in SP]).astype(np.float32)
Un /= np.maximum(np.linalg.norm(Un, axis=1, keepdims=True), 1e-6)
log(
    "feeds",
    NF,
    "anonymous",
    int((~known).sum()),
    "zero user embeddings",
    int((np.abs(Un).sum(1) == 0).sum()),
)
keys = []
ev = {}
for si, s in enumerate(SP):
    hi = np.asarray(A(s, "h_item"))
    nh = np.asarray(A(s, "n_hist")).astype(np.int64)
    jh = np.where(hi > 0, idx_of[np.maximum(hi, 0)], -1)
    fe = np.repeat(np.arange(nf[si], dtype=np.int32) + np.int32(foff[si]), nh)
    keep = (jh >= 0) & known[fe]
    if MODE == "s":
        keep &= np.asarray(A(s, "h_et")) != 1
    keys.append((jh[keep].astype(np.int64) << 22) | fe[keep])
    ev[s] = [int(len(hi)), int(keep.sum())]
    log("history events", s, ev[s])
    del hi, jh, fe, keep
ku = np.unique(np.concatenate(keys))
del keys
r = (ku >> 22).astype(np.int32)
c = (ku & ((1 << 22) - 1)).astype(np.int32)
del ku
cnt_item = np.bincount(r, minlength=NI).astype(np.int64)
ip = np.r_[0, np.cumsum(cnt_item)]
log(
    "distinct (item, feed) pairs", len(r), "items with feeds", int((cnt_item > 0).sum())
)
M = sps.csr_matrix((np.ones(len(r), np.float32), c, ip), shape=(NI, NF))
# own part: pairs sorted by (user, item), feeds as payload
key2 = (uid[c] << 26) | r
o2 = np.argsort(key2, kind="stable")
key2s = key2[o2]
feed2 = c[o2]
del key2, o2, r
log("pairs sorted by (user, item)")
cj = np.concatenate([idx_of[np.asarray(A(s, "c_item"))] for s in SP])
assert (cj >= 0).all() and len(cj) == R
cg = np.concatenate(
    [
        np.repeat(
            np.arange(nf[si], dtype=np.int32) + np.int32(foff[si]),
            np.asarray(A(s, "n_cand")).astype(np.int64),
        )
        for si, s in enumerate(SP)
    ]
)
q = (uid[cg] << 26) | cj
oq = np.argsort(q, kind="stable")
qs = q[oq]
del q
lo = np.empty(R, np.int64)
lo[oq] = np.searchsorted(key2s, qs, "left")
n_own = np.empty(R, np.int32)
n_own[oq] = (np.searchsorted(key2s, qs, "right") - lo[oq]).astype(np.int32)
del qs, oq, key2s
n_own[~known[cg]] = 0
log(
    "candidate rows with an own part",
    int((n_own > 0).sum()),
    "share",
    round(float((n_own > 0).mean()), 5),
    "max own feeds",
    int(n_own.max()),
)
ordc = np.argsort(cj, kind="stable")
cjs = cj[ordc]
out = np.zeros((R, 2), np.float32)
diag = np.zeros((R, 2), np.float32)
CH, SUB = 1_000_000, 2_000_000
bounds = np.searchsorted(cjs, np.arange(0, NI + CH, CH))
for k, a in enumerate(range(0, NI, CH)):
    b = min(a + CH, NI)
    T = np.asarray(M[a:b] @ Un, np.float32)
    for s0 in range(int(bounds[k]), int(bounds[k + 1]), SUB):
        s1 = min(s0 + SUB, int(bounds[k + 1]))
        rows = ordc[s0:s1]
        jj = cjs[s0:s1]
        v = T[jj - a]
        un = Un[cg[rows]]
        nt = cnt_item[jj]
        dot = np.einsum("ij,ij->i", v, un)
        nrm = np.sqrt(np.einsum("ij,ij->i", v, v))
        diag[rows, 0] = np.where(
            (nt > 0) & (nrm > 1e-3), dot / np.maximum(nrm, 1e-6), 0.0
        )
        no = n_own[rows].astype(np.int64)
        w = np.flatnonzero(no > 0)
        if len(w):
            L = no[w]
            ipo = np.r_[0, np.cumsum(L)]
            flat = np.repeat(lo[rows[w]] - ipo[:-1], L) + np.arange(ipo[-1])
            S = (
                sps.csr_matrix(
                    (np.ones(int(ipo[-1]), np.float32), feed2[flat], ipo),
                    shape=(len(w), NF),
                )
                @ Un
            )
            vw = v[w] - S
            dot[w] = np.einsum("ij,ij->i", vw, un[w])
            nrm[w] = np.sqrt(np.einsum("ij,ij->i", vw, vw))
        n = nt - no
        assert (n >= 0).all()
        out[rows, 0] = n
        out[rows, 1] = np.clip(
            np.where((n > 0) & (nrm > 1e-3), dot / np.maximum(nrm, 1e-6), 0.0),
            -1.0,
            1.0,
        )
        diag[rows, 1] = no
    if k % 5 == 0:
        log("items", b, "of", NI, "rows done", int(bounds[k + 1]), "of", R)
assert np.isfinite(out).all() and np.isfinite(diag).all()
res = {
    "mode": MODE,
    "pairs": int(len(c)),
    "items_with_feeds": int((cnt_item > 0).sum()),
    "history_events_total_kept": ev,
}
y = np.asarray(A("train", "c_y"))
own_tr = diag[: nrow[0], 1] > 0
res["train_positives_with_own_part"] = round(float(own_tr[y > 0].mean()), 4)
res["train_negatives_with_own_part"] = round(float(own_tr[y == 0].mean()), 5)
for si, s in enumerate(SP):
    x = out[roff[si] : roff[si + 1]]
    d = diag[roff[si] : roff[si + 1]]
    np.save(new(f"{OUT}/{s}_c_k3_{MODE}.npy"), x)
    np.save(new(f"{OUT}/{s}_c_k3_diag_{MODE}.npy"), d)
    res[s] = {
        "rows": int(len(x)),
        "with_feature": round(float((x[:, 0] > 0).mean()), 4),
        "own_rows": round(float((d[:, 1] > 0).mean()), 5),
        "n_q50_q90_q99": [float(v_) for v_ in np.quantile(x[::7, 0], [0.5, 0.9, 0.99])],
        "cos_mean": round(float(x[x[:, 0] > 0, 1].mean()), 4),
    }
    log(s, json.dumps(res[s]))
json.dump(res, open(new(f"{OUT}/k3_build_{MODE}.json"), "w"), indent=1)
log("DONE")
