"""08.11: user-side future intent. For a feed whose user has a later feed (val/test/train window), the later feed's history holds the events the user made
after this feed. Today only the exact item match is used (+10 flag). Here: cosine similarity of each candidate to the NEW future events (items in later
histories that are neither in the own history nor candidates of this feed), max over events; control: max cosine to the own (past) history.
Train (last 3 days, covered feeds only): CTR by bins of future-cos and past-cos, within-feed top-1. Val: the same features, NDCG of the n7b recipe
with a correction w x z(future-cos) on covered feeds, honest by halves. Test: coverage on public / private. research_fable/user_future.{log,json}. Read-only."""

import json, os, sys, time, numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
from blend import RUNS, future_flags
from train_nn import Split

t0 = time.time()
OUT = {}


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


STRONG = {
    1,
    2,
    3,
    4,
    5,
    6,
    8,
    9,
}  # history event types with high flag precision on train (7 and 10 excluded)


def later_map(sp, fsel=None):
    users = np.asarray(sp.a["user_id"]).astype(np.int64)
    ts = np.asarray(sp.a["timestamp"]).astype(np.int64)
    idx = np.arange(len(sp)) if fsel is None else fsel
    order = idx[np.argsort(users[idx], kind="stable")]
    u = users[order]
    starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
    ends = np.r_[starts[1:], len(order)]
    out = {}
    for a, b in zip(starts, ends):
        if b - a < 2 or u[a] == 0:
            continue
        fs = order[a:b]
        for f in fs:
            later = fs[ts[fs] > ts[f]]
            if len(later):
                out[int(f)] = later
    return out


def nrm(e):
    e = e.astype(np.float32)
    n = np.linalg.norm(e, axis=1, keepdims=True)
    return e / np.maximum(n, 1e-6)


def vecs(sp, idx):
    """c_emb / h_emb hold row indices into sp.emb (int8 memmap), -1 = missing"""
    idx = np.asarray(idx).astype(np.int64)
    ok = idx >= 0
    out = np.zeros((len(idx), 128), np.float32)
    if ok.any():
        out[ok] = np.asarray(sp.emb[idx[ok]]).astype(np.float32)
    return nrm(out), ok


def features(sp, lm):
    """per candidate row of covered feeds: max cos to new future events (all types / strong types), max cos to own history, number of new future events"""
    c_item = np.asarray(sp.a["c_item"])
    h_item = np.asarray(sp.a["h_item"])
    h_et = np.asarray(sp.a["h_et"])
    c_emb = sp.a["c_emb"]
    h_emb = sp.a["h_emb"]
    rows, mf, mfs, mp, nnew = [], [], [], [], []
    for f, later in lm.items():
        cs = slice(sp.c_off[f], sp.c_off[f + 1])
        own = h_item[sp.h_off[f] : sp.h_off[f + 1]]
        cand = c_item[cs]
        excl = set(own.tolist()) | set(cand.tolist())
        fi, fe, ft = [], [], []
        for g in later:
            hs = slice(sp.h_off[g], sp.h_off[g + 1])
            it = h_item[hs]
            et = h_et[hs]
            keep = np.fromiter((x not in excl for x in it.tolist()), bool, len(it))
            if keep.any():
                fi.append(it[keep])
                fe.append(np.asarray(h_emb[hs])[keep])
                ft.append(et[keep])
        if not fi:
            continue
        fi = np.concatenate(fi)
        fe = np.concatenate(fe)
        ft = np.concatenate(ft)
        _, u1 = np.unique(fi, return_index=True)
        fe = fe[u1]
        ft = ft[u1]
        F, okF = vecs(sp, fe)
        if not okF.any():
            continue
        F = F[okF]
        ft = ft[okF]
        fi = fi[u1][okF]
        C, okC = vecs(sp, np.asarray(c_emb[cs]))
        cos = C @ F.T
        cos[~okC] = np.nan
        rows.append(np.arange(cs.start, cs.stop))
        mf.append(cos.max(1))
        nnew.append(np.full(cs.stop - cs.start, len(fi)))
        st = np.isin(ft, list(STRONG))
        mfs.append(
            cos[:, st].max(1) if st.any() else np.full(cs.stop - cs.start, np.nan)
        )
        Pv, okP = vecs(sp, np.asarray(h_emb[sp.h_off[f] : sp.h_off[f + 1]]))
        if okP.any():
            pc = C @ Pv[okP].T
            pc[~okC] = np.nan
            mp.append(pc.max(1))
        else:
            mp.append(np.full(cs.stop - cs.start, np.nan))
    return (
        np.concatenate(rows),
        np.concatenate(mf),
        np.concatenate(mfs),
        np.concatenate(mp),
        np.concatenate(nnew),
    )


# ---------- train window
tr = Split("train")
ts = np.asarray(tr.a["timestamp"]).astype(np.int64)
T1 = ts.max() + 1
T0 = T1 - 3 * 86400
fidx = np.flatnonzero((ts >= T0) & (ts < T1))
lm = later_map(tr, fidx)
log("train window feeds", len(fidx), "with a later feed of the same user", len(lm))
rows, mf, mfs, mp, nnew = features(tr, lm)
y = np.asarray(tr.a["c_y"])[rows].astype(np.float64)
fid = np.repeat(np.arange(len(tr)), tr.n_cand)[rows]
log(
    "train covered feeds with new future events",
    len(np.unique(fid)),
    "rows",
    len(rows),
    "CTR",
    round(float(y.mean()), 5),
    "new future events per feed median",
    int(np.median(nnew)),
)
OUT["train"] = {
    "window_feeds": int(len(fidx)),
    "feeds_with_later": len(lm),
    "feeds_with_new_future_events": int(len(np.unique(fid))),
    "rows": int(len(rows)),
    "ctr": round(float(y.mean()), 5),
    "nnew_median": int(np.median(nnew)),
}


def ctr_by_bins(name, v, q=(0.5, 0.8, 0.9, 0.95, 0.99)):
    ok = np.isfinite(v)
    qs = np.quantile(v[ok], q)
    b = np.digitize(v, qs)
    res = {}
    labs = ["<p50", "p50-80", "p80-90", "p90-95", "p95-99", ">p99"]
    for i, lab in enumerate(labs):
        m = ok & (b == i)
        if m.sum() > 100:
            res[lab] = {
                "n": int(m.sum()),
                "ctr": round(float(y[m].mean()), 4),
                "lift": round(float(y[m].mean() / y[ok].mean()), 2),
            }
    OUT[f"train_ctr|{name}"] = res
    log(f"train CTR by bins of {name}:", json.dumps(res))
    return b, ok


bf, okf = ctr_by_bins("future-cos (all new events)", mf)
bs, oks = ctr_by_bins("future-cos (strong types)", mfs)
bp, okp = ctr_by_bins("past-cos (own history)", mp)
# joint: within past-cos bins, CTR by future-cos high/low
joint = {}
for i, lab in enumerate(["<p50", "p50-80", "p80-90", "p90-95", "p95-99", ">p99"]):
    m = okp & (bp == i) & okf
    if m.sum() > 500:
        hi = m & (bf >= 3)
        lo = m & (bf <= 1)
        joint[lab] = {
            "n": int(m.sum()),
            "ctr_future_hi(p90+)": round(float(y[hi].mean()), 4)
            if hi.sum() > 100
            else None,
            "ctr_future_lo(<p80)": round(float(y[lo].mean()), 4)
            if lo.sum() > 100
            else None,
        }
OUT["train_joint_past_future"] = joint
log("train CTR by past-cos bin x future-cos hi/lo:", json.dumps(joint))


# within-feed: is the candidate with the max future-cos the positive? top-1 by future-cos vs top-1 by past-cos vs random
def top1_ctr(v):
    ok = np.isfinite(v)
    vv = np.where(ok, v, -9)
    o = np.lexsort((-vv, fid))
    first = np.r_[True, fid[o][1:] != fid[o][:-1]]
    t1 = o[first]
    return round(float(y[t1].mean()), 4), int(len(t1))


OUT["train_top1"] = {
    "future-cos": top1_ctr(mf),
    "future-cos strong": top1_ctr(mfs),
    "past-cos": top1_ctr(mp),
    "feed_mean_ctr": round(float(y.mean()), 4),
}
log("train top-1 CTR within feed:", OUT["train_top1"])
# does the future-cos signal hold beyond the model? proxy: CTR by future-cos bins among rows with past-cos >= p90 and < p50
del tr, rows, mf, mfs, mp, nnew, y, fid
# ---------- val
va = Split("val")
nf = len(va)
yv = np.asarray(va.a["c_y"]).astype(np.float64)
tsv = np.asarray(va.a["timestamp"]).astype(np.int64)
lmv = later_map(va)
rows, mf, mfs, mp, nnew = features(va, lmv)
fidr = np.repeat(np.arange(nf), va.n_cand)
cov_feeds = np.unique(fidr[rows])
fh, fc, _ = future_flags(va)
corr = 10.0 * fh - 0.5 * fc
npos = np.bincount(fidr, weights=yv, minlength=nf)
OUT["val"] = {
    "feeds_with_later": len(lmv),
    "feeds_with_new_future_events": int(len(cov_feeds)),
    "rows": int(len(rows)),
    "positives_in_covered_feeds": int(npos[cov_feeds].sum()),
    "covered_feeds_with_positives": int((npos[cov_feeds] > 0).sum()),
    "flagged_positives": int((fh & (yv > 0)).sum()),
    "ctr_covered_rows": round(float(yv[rows].mean()), 5),
    "ctr_all": round(float(yv.mean()), 5),
}
log("val:", OUT["val"])
yc = yv[rows]
fidc = fidr[rows]


def val_ctr_bins(name, v):
    ok = np.isfinite(v)
    qs = np.quantile(v[ok], [0.5, 0.8, 0.9, 0.95])
    b = np.digitize(v, qs)
    res = {}
    for i, lab in enumerate(["<p50", "p50-80", "p80-90", "p90-95", ">p95"]):
        m = ok & (b == i)
        if m.sum() > 50:
            res[lab] = {"n": int(m.sum()), "ctr": round(float(yc[m].mean()), 4)}
    OUT[f"val_ctr|{name}"] = res
    log(f"val CTR by bins of {name}:", json.dumps(res))


val_ctr_bins("future-cos", mf)
val_ctr_bins("future-cos strong", mfs)
val_ctr_bins("past-cos", mp)
# NDCG of the n7b recipe with correction on covered feeds
pos_in = np.arange(len(yv)) - va.c_off[fidr]
disc = 1.0 / np.log2(pos_in + 2.0)
cd = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)


def ndcg(s):
    o = np.lexsort((yv, -s, fidr))
    return np.where(
        npos > 0, np.bincount(fidr, weights=yv[o] * disc, minlength=nf) / idcg, 1.0
    )


early_f = tsv < np.median(tsv)
denom = np.maximum(va.n_cand - 1, 1)[fidr].astype(np.float64)


def rank_z(s):
    o = np.lexsort((pos_in, s, fidr))
    r = np.empty(len(s))
    r[o] = np.arange(len(s)) - va.c_off[fidr[o]]
    r = r / denom
    mu = np.bincount(fidr, weights=s, minlength=nf) / va.n_cand
    sd = (
        np.sqrt(
            np.maximum(
                np.bincount(fidr, weights=s * s, minlength=nf) / va.n_cand - mu * mu, 0
            )
        )
        + 1e-9
    )
    return r, (s - mu[fidr]) / sd[fidr]


L = [
    (f"ftval_{k}_s{i}", w)
    for k, w in {
        "lagc2": 1,
        "t4c4": 1,
        "n3ac2_lo": 1,
        "sslc3_lo": 1,
        "s103c4_lo": 1,
        "m17c3_lo": 2,
        "m24c2_lo": 2,
        "m28c3_lo": 1,
    }.items()
    for i in (0, 1)
]
L += [(f"hm_fut2full_m{m}c3_s{i}", 1) for m in (30, 33) for i in range(6)] + [
    (f"hm_fut2full_m37c3_s{i}", 6) for i in range(6)
]
R, Z, WS = 0.0, 0.0, 0.0
for n, w in L:
    r, z = rank_z(np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
    R = R + w * r
    Z = Z + w * z
    WS += w
R, Z = R / WS, Z / WS


def load_adj(V):
    av = np.load(f"research_fable/{V}_adj_val.npy").astype(np.float64)
    Xv = np.load(f"research_fable/{V}_X_val.npy")
    hv = np.isfinite(Xv[:, 5]) | (Xv[:, 21] > 0) | (Xv[:, 22] > 0)
    return np.where(hv, av - av[hv].mean(), 0.0)


A = (load_adj("leak3") + load_adj("leak4") + load_adj("leak5")) / 3
bE = np.load("research_fable/f5_bucket_ext_val.npy")
base_ctr = yv.mean()
lift = np.zeros(19)
GB = {
    "<30m": [0, 1, 2],
    "30m-24h": [3, 4, 5, 6, 7, 8],
    "1-2d": [9, 10, 11],
    "2-4d": [12, 13, 14],
}
KG = {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1}
for g, ks in GB.items():
    for b in ks:
        m = bE == b
        if m.sum() > 50:
            lift[b] = KG[g] * (yv[m].mean() / base_ctr - 1)
S0 = R + 0.6 * Z + corr + lift[bE] + 0.3 * A
N0 = ndcg(S0)
log(
    "ref n7b recipe",
    round(float(N0.mean()), 6),
    "on covered feeds",
    round(float(N0[cov_feeds].mean()), 6),
    "covered feeds with positives",
    int((npos[cov_feeds] > 0).sum()),
)


def zfeat(v):
    out = np.zeros(len(yv))
    vv = np.where(np.isfinite(v), v, np.nan)
    for f in cov_feeds:
        m = fidc == f
        x = vv[m]
        if np.isfinite(x).sum() >= 2:
            x = np.where(np.isfinite(x), x, np.nanmean(x))
            out[rows[m]] = (x - x.mean()) / (x.std() + 1e-9)
    return out


zf, zs, zp = zfeat(mf), zfeat(mfs), zfeat(mp)
cm = np.zeros(nf, bool)
cm[cov_feeds] = True
cme, cml = cm & early_f, cm & ~early_f
TAB = {}
for nm, z in [
    ("future-cos", zf),
    ("future-cos strong", zs),
    ("past-cos (control)", zp),
]:
    for w in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]:
        n = ndcg(S0 + w * z)
        d = n - N0
        TAB[(nm, w)] = d
        r = {
            "all": round(float(n.mean()), 6),
            "d_all": round(float(d.mean()), 6),
            "d_covered": round(float(d[cm].mean()), 5),
            "se_covered": round(float(d[cm].std() / np.sqrt(cm.sum())), 5),
            "d_cov_early": round(float(d[cme].mean()), 5),
            "d_cov_late": round(float(d[cml].mean()), 5),
        }
        OUT[f"val_ndcg|{nm}|w{w}"] = r
        log(f"val {nm:20s} w{w:<5} {r}")
    for pick, ev, lab in [(cme, cml, "early->late"), (cml, cme, "late->early")]:
        best = max(
            [w for (n_, w) in TAB if n_ == nm], key=lambda w: TAB[(nm, w)][pick].mean()
        )
        d = TAB[(nm, best)][ev]
        OUT[f"honest|{nm}|{lab}"] = {
            "w": best,
            "d_covered_other_half": round(float(d.mean()), 5),
            "se": round(float(d.std() / np.sqrt(ev.sum())), 5),
        }
        log(
            f"  honest {nm} {lab}: w {best}, on other half (covered feeds) {d.mean():+.5f} (se {d.std() / np.sqrt(ev.sum()):.5f})"
        )
# ---------- test coverage
te = Split("test")
tst = np.asarray(te.a["timestamp"]).astype(np.int64)
order = np.argsort(tst, kind="stable")
pub = np.zeros(len(te), bool)
pub[order[: int(round(0.3 * len(te)))]] = True
lmt = later_map(te)
covt = np.array(sorted(lmt.keys()))
# feeds with at least one new future event (cheap: item sets only)
c_item = np.asarray(te.a["c_item"])
h_item = np.asarray(te.a["h_item"])
has_new = []
for f, later in lmt.items():
    excl = set(h_item[te.h_off[f] : te.h_off[f + 1]].tolist()) | set(
        c_item[te.c_off[f] : te.c_off[f + 1]].tolist()
    )
    ok = any(
        (x not in excl)
        for g in later
        for x in h_item[te.h_off[g] : te.h_off[g + 1]].tolist()
    )
    if ok:
        has_new.append(f)
has_new = np.array(has_new)
rowsw = np.repeat(te.n_cand, 1)
OUT["test"] = {
    "feeds_with_later": len(lmt),
    "public_share_with_later": round(
        float(pub[covt].mean() * len(covt) / pub.sum()), 4
    ),
    "private_share_with_later": round(float((~pub[covt]).sum() / (~pub).sum()), 4),
    "feeds_with_new_future_events": int(len(has_new)),
    "public_share_with_new_events": round(float(pub[has_new].sum() / pub.sum()), 4),
    "private_share_with_new_events": round(
        float((~pub[has_new]).sum() / (~pub).sum()), 4
    ),
    "public_rows_share_with_new_events": round(
        float(te.n_cand[has_new[pub[has_new]]].sum() / te.n_cand[pub].sum()), 4
    ),
}
log("test coverage:", OUT["test"])
json.dump(OUT, open("research_fable/user_future.json", "w"), indent=1)
log("done")
