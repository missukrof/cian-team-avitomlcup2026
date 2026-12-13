# Learn on TEST (no labels) how Kirill's part A systematically differs from my stack as a function of MY features,
# then check on VAL (labels) whether adding that "tilt" to my score helps. If it does, the tilt is real pool-regime signal.
import sys, os, json

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, lightgbm as lgb, warnings

warnings.filterwarnings("ignore")
W = "work/fresh_1113"
D = W + "/data"
T = int(os.environ.get("THREADS", "8"))
FE = "v1_X,covis2,ist2,prev,cf,svd64,pte,cfrec,prev2".split(",")


def grp(split):
    K = np.load(f"{D}/feat/{split}_v1_K.npy")
    f = K[:, 0]
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    cnt = np.diff(np.r_[start, len(f)])
    inv = np.repeat(np.arange(len(start)), cnt)
    return K, start, cnt, inv


def zz(x, start, cnt, inv):
    x = np.asarray(x, dtype=np.float64)
    mu = np.add.reduceat(x, start) / cnt
    d = x - mu[inv]
    sd = np.sqrt(np.add.reduceat(d * d, start) / cnt)
    return d / (sd[inv] + 1e-12)


def feats(split):
    Xs = []
    for n in FE:
        a = np.load(f"{D}/feat/{split}_{n}.npy").astype(np.float32)
        Xs.append(
            np.nan_to_num(a[:, :16] if n == "cf" else a, nan=-1.0, posinf=0, neginf=0)
        )
    ct = np.load(f"{D}/i2v/{split}_ctok.npy")
    return np.concatenate(Xs + [(ct >= 0).astype(np.float32)[:, None]], 1)


Kt, st, ct_, it = grp("test")
Xt = feats("test")
zA = zz(np.load(f"{D}/feat/test_score_anchorA.npy"), st, ct_, it)
zm = zz(np.load(f"{W}/subs/sub_v18b_test.npy"), st, ct_, it)
hasf = np.load(f"{D}/leak/test_hasf.npy")[Kt[:, 0]]
ok = ~hasf
runs = [
    "full_s:best",
    "full_p:ema",
    "full_l:best",
    "full_q:ema",
    "full_o:ema",
    "full_r:best",
    "full_x:ema",
    "full_t:ema",
]


def nnens(split, start, cnt, inv):
    s = 0
    for rn in runs:
        n, t = rn.split(":")
        P = np.load(f"{W}/runs/{n}/{split}_pred_{t}.npy").astype(np.float64)
        s = s + zz(P[:, 0] + 0.25 * P[:, 1], start, cnt, inv)
    return zz(s, start, cnt, inv)


znt = nnens("test", st, ct_, it)
P = dict(
    objective="regression",
    learning_rate=0.06,
    num_leaves=63,
    min_data_in_leaf=400,
    feature_fraction=0.7,
    bagging_fraction=0.5,
    bagging_freq=1,
    lambda_l2=10,
    num_threads=T,
    verbose=-1,
    max_bin=127,
)
Kv, sv, cv_, iv = grp("val")
Xv = feats("val")
yv = Kv[:, 2].astype(np.float64)
clean = np.load(f"{D}/feat/val_clean_feed_mask.npy")
nf = len(sv)


def ndcg(score):
    order = np.lexsort((yv, -score, iv))
    ys = yv[order]
    rank = np.arange(len(yv)) - np.repeat(sv, cv_)
    disc = 1 / np.log2(rank + 2)
    dcg = np.bincount(iv, weights=ys * disc, minlength=nf)
    npos = np.bincount(iv, weights=ys, minlength=nf).astype(int)
    cd = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, 400) + 1))]
    return np.where(npos > 0, dcg / np.maximum(cd[npos], 1e-9), 1.0)


znv = nnens("val", sv, cv_, iv)
zsv = zz(np.load(f"{W}/subs/sub_v18b_val.npy"), sv, cv_, iv)
n_nn = ndcg(znv)
n_st = ndcg(zsv)
print(
    f"val: NN ensemble {n_nn[clean].mean():.4f} | stack {n_st[clean].mean():.4f}",
    flush=True,
)
for tag, base_t, base_v, nb in [
    ("his - my NN ensemble", znt, znv, n_nn),
    ("his - my stack", zm, zsv, n_st),
]:
    d = zA - base_t
    m = lgb.train(P, lgb.Dataset(np.c_[Xt[ok], base_t[ok]], d[ok]), 400)
    g = m.predict(np.c_[Xv, base_v])
    g = g - (np.add.reduceat(g, sv) / cv_)[iv]
    print(f"[{tag}] tilt std on val {g.std():.3f}", flush=True)
    for c in (0.25, 0.5, 0.75, 1.0, 1.5):
        n = ndcg(base_v + c * g)
        dd = n - nb
        print(
            f"   base + {c}*tilt: clean {n[clean].mean():.4f} delta {dd[clean].mean():+.4f} ± {dd[clean].std() / np.sqrt(clean.sum()):.4f}",
            flush=True,
        )
    if tag.endswith("stack"):
        np.save(f"{D}/feat/val_tilt_stack.npy", g.astype(np.float32))
        gt = m.predict(np.c_[Xt, zm])
        np.save(
            f"{D}/feat/test_tilt_stack.npy",
            (gt - (np.add.reduceat(gt, st) / ct_)[it]).astype(np.float32),
        )
print("done", flush=True)
