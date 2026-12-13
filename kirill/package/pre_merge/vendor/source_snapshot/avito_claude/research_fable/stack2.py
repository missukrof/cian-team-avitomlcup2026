"""Residual second level over the best blend: LightGBM lambdarank on val with init_score = blend, features = per-line ranks/z,
disagreement, cold flags, split counts, own history, later flags, f1-f5, category, item stats. Honest protocol: fit on one half of
val (by median timestamp), evaluate on the other, both directions; plus 5-fold by feed on all val. Also: blend in z mode vs rank mode.
Writes research_fable/stack2.{log,json}, research_fable/stack2_test_<variant>.npy for the best variant (fit on all val). CPU 4 threads."""

import json, os, sys, time

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
sys.path.insert(0, "research_fable/pylib")
import numpy as np
import lightgbm as lgb
from blend import RUNS, feed_rank, future_flags
from stacker import own_history, same_split_counts
from train_nn import Split

t0 = time.time()
out = {}


def log(*a):
    print(*a, round(time.time() - t0), flush=True)


G = {
    "lag": ["lagc2_s0", "lagc2_s1"],
    "main": ["t4c4_s0", "t4c4_s1"],
    "s103c3": ["sslc3_lo_s0", "sslc3_lo_s1"],
    "s103c4": ["s103c4_lo_s0", "s103c4_lo_s1"],
    "n3c2": ["n3ac2_lo_s0", "n3ac2_lo_s1"],
    "n3c3": ["n3ac3_lo_s0", "n3ac3_lo_s1"],
    "m17c2": ["m17c2_lo_s0", "m17c2_lo_s1"],
    "m17c3": ["m17c3_lo_s0", "m17c3_lo_s1"],
}
BEST = dict(lag=2, main=2, n3c2=2, s103c3=2, s103c4=2, m17c3=4)


def feed_z(sp, s):
    z = np.empty_like(s, dtype=np.float64)
    for i in range(len(sp)):
        a, b = sp.c_off[i], sp.c_off[i + 1]
        x = s[a:b].astype(np.float64)
        z[a:b] = (x - x.mean()) / (x.std() + 1e-9)
    return z


def build(sp, split, prefix):
    fh, fc, _ = future_flags(sp)
    corr = 10.0 * fh - 0.5 * fc
    ranks, zs = {}, {}
    for k, v in G.items():
        raw = [
            np.load(f"{RUNS}/ftval_{r}/{split}_scores.npy").astype(np.float64)
            for r in v
        ]
        ranks[k] = sum(feed_rank(sp, s) for s in raw) / len(raw)
        zs[k] = sum(feed_z(sp, s) for s in raw) / len(raw)
    blend = sum(ranks[k] * w for k, w in BEST.items()) / sum(BEST.values()) + corr
    blend_z = sum(zs[k] * w for k, w in BEST.items()) / sum(BEST.values()) + corr
    R = np.stack([ranks[k] for k in G], 1)
    Z = np.stack([zs[k] for k in G], 1)
    cols, names = [blend], ["blend"]
    for j, k in enumerate(G):
        cols += [R[:, j], Z[:, j]]
        names += [f"{k}_rank", f"{k}_z"]
    cols += [R.mean(1), R.std(1), R.max(1) - R.min(1), Z.mean(1), Z.std(1)]
    names += ["rank_mean", "rank_std", "rank_range", "z_mean", "z_std"]
    cold = np.load(f"{RUNS}/_cold_{split}.npy").astype(np.float32)
    cols += [cold, fh.astype(np.float32), fc.astype(np.float32)]
    names += ["cold", "later_hist", "later_cand"]
    a, b = same_split_counts(sp)
    cols += [a, b]
    names += ["split_cand_feeds", "split_hist_feeds"]
    h1, h2, h3 = own_history(sp)
    cols += [h1, h2, h3]
    names += ["own_hist", "own_hist_n", "own_hist_pos_from_end"]
    cols += [
        np.repeat(sp.n_cand, sp.n_cand).astype(np.float32),
        np.repeat(sp.n_hist, sp.n_cand).astype(np.float32),
    ]
    names += ["n_cand", "n_hist"]
    cf = np.asarray(sp.a["c_f"]).astype(np.float32)
    cols += [cf[:, k] for k in range(5)]
    names += [f"f{k + 1}" for k in range(5)]
    cols.append(np.asarray(sp.a["c_cat"]).astype(np.float32))
    names.append("cat")
    st = np.load(f"work/tmp/avito_claude/packed/{sp.name}/c_stats.npy", mmap_mode="r")
    st = np.log1p(np.asarray(st, dtype=np.float32))
    cols += [st[:, k] for k in range(st.shape[1])]
    names += [f"stat{k}" for k in range(st.shape[1])]
    # cold share of the feed and whether the item is in histories of the other split
    fidr = np.repeat(np.arange(len(sp)), sp.n_cand)
    cs = np.bincount(fidr, weights=cold, minlength=len(sp)) / sp.n_cand
    cols.append(cs[fidr].astype(np.float32))
    names.append("feed_cold_share")
    X = np.stack(cols, 1).astype(np.float32)
    return X, names, blend, blend_z, corr


va = Split("val")
nf = len(va)
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"]).astype(np.int64)
fidr = np.repeat(np.arange(nf), va.n_cand)
pos_in = np.arange(len(y)) - va.c_off[fidr]
disc = 1.0 / np.log2(pos_in + 2.0)
npos = np.bincount(fidr, weights=y, minlength=nf)
cd = np.cumsum(1.0 / np.log2(np.arange(2, va.n_cand.max() + 2)))
idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)


def ndcg(s):
    o = np.lexsort((y, -s, fidr))
    return np.where(
        npos > 0, np.bincount(fidr, weights=y[o] * disc, minlength=nf) / idcg, 1.0
    )


Xv, names, blend_v, blendz_v, corr_v = build(va, "val", "ftval")
base = ndcg(blend_v)
log(
    "features",
    Xv.shape,
    "base %.5f" % base.mean(),
    "z-mode %.5f" % ndcg(blendz_v).mean(),
)
out["base"] = round(float(base.mean()), 5)
out["z_mode"] = round(float(ndcg(blendz_v).mean()), 5)
early = ts < np.median(ts)
late = ~early
out["halves"] = {
    "early": [int(early.sum()), round(float(base[early].mean()), 5)],
    "late": [int(late.sum()), round(float(base[late].mean()), 5)],
}
# other-split hist flag (item in test histories) for val; in val histories for test - added as feature
te = Split("test")
ht = np.unique(np.asarray(te.a["h_item"]))
hv = np.unique(np.asarray(va.a["h_item"]))
Xv = np.concatenate(
    [Xv, np.isin(np.asarray(va.a["c_item"]), ht).astype(np.float32)[:, None]], 1
)
names.append("in_other_split_hist")


def fit_eval(tr_f, ev_f, k_init, rounds, leaves, lr, seed=7):
    rtr = np.isin(fidr, np.where(tr_f)[0])
    rev = np.isin(fidr, np.where(ev_f)[0])
    params = dict(
        objective="lambdarank",
        learning_rate=lr,
        num_leaves=leaves,
        min_data_in_leaf=200,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=5.0,
        num_threads=4,
        lambdarank_truncation_level=60,
        verbose=-1,
        seed=seed,
        label_gain=[0, 1],
        max_bin=63,
    )
    init_tr = blend_v[rtr] * k_init if k_init else None
    ds = lgb.Dataset(
        Xv[rtr],
        y[rtr],
        group=va.n_cand[tr_f],
        init_score=init_tr,
        feature_name=names,
        free_raw_data=False,
    )
    m = lgb.train(params, ds, num_boost_round=max(rounds))
    res = {}
    for r in rounds:
        p = m.predict(Xv[rev], num_iteration=r) + (
            blend_v[rev] * k_init if k_init else 0.0
        )
        full = blend_v.copy()
        full[rev] = p
        d = (ndcg(full) - base)[ev_f]
        res[r] = [round(float(d.mean()), 5), round(float(d.std() / np.sqrt(len(d))), 5)]
    imp = m.feature_importance("gain")
    top = np.argsort(-imp)[:10]
    return res, [(names[i], round(float(imp[i] / imp.sum()), 3)) for i in top]


rounds = [25, 50, 100, 200, 400]
out["variants"] = {}
for k_init, leaves, lr in [
    (0, 15, 0.03),
    (10, 15, 0.03),
    (30, 15, 0.03),
    (30, 7, 0.02),
    (10, 31, 0.03),
]:
    key = f"init{k_init}_l{leaves}_lr{lr}"
    r1, top1 = fit_eval(early, late, k_init, rounds, leaves, lr)
    r2, top2 = fit_eval(late, early, k_init, rounds, leaves, lr)
    out["variants"][key] = {
        "fit_early_eval_late": r1,
        "fit_late_eval_early": r2,
        "top_features_early": top1,
    }
    log(key, "e->l", r1, "l->e", r2, top1[:5])
json.dump(out, open("research_fable/stack2.json", "w"), indent=1, ensure_ascii=False)
# 5-fold by feed on all val for the two most promising settings
rng = np.random.RandomState(0)
fold = rng.randint(0, 5, nf)
out["cv5"] = {}
for k_init, leaves, lr, r in [(30, 15, 0.03, 100), (10, 15, 0.03, 100)]:
    full = blend_v.copy()
    for f in range(5):
        tr_f, ev_f = fold != f, fold == f
        rtr = np.isin(fidr, np.where(tr_f)[0])
        rev = np.isin(fidr, np.where(ev_f)[0])
        params = dict(
            objective="lambdarank",
            learning_rate=lr,
            num_leaves=leaves,
            min_data_in_leaf=200,
            feature_fraction=0.7,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l2=5.0,
            num_threads=4,
            lambdarank_truncation_level=60,
            verbose=-1,
            seed=7,
            label_gain=[0, 1],
            max_bin=63,
        )
        ds = lgb.Dataset(
            Xv[rtr],
            y[rtr],
            group=va.n_cand[tr_f],
            init_score=blend_v[rtr] * k_init if k_init else None,
            feature_name=names,
        )
        m = lgb.train(params, ds, num_boost_round=r)
        full[rev] = m.predict(Xv[rev]) + (blend_v[rev] * k_init if k_init else 0.0)
    d = ndcg(full) - base
    out["cv5"][f"init{k_init}_l{leaves}_r{r}"] = {
        "all": [round(float(d.mean()), 5), round(float(d.std() / np.sqrt(nf)), 5)],
        "early": round(float(d[early].mean()), 5),
        "late": round(float(d[late].mean()), 5),
    }
    log("cv5", k_init, leaves, r, out["cv5"][f"init{k_init}_l{leaves}_r{r}"])
json.dump(out, open("research_fable/stack2.json", "w"), indent=1, ensure_ascii=False)
log("done")
