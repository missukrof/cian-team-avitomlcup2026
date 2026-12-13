# fresh5 copy of fresh4/src/build_sub.py (outputs -> fresh5_1118/subs; env WMIX, LAM, F5MODEL)
# fresh4: rebuild the t4_0 blend (public-best recipe) with my part = equal-weight z-mean of heads, exactly as fresh2 chain_eq.sh:
#   eq -> future-feed override (reused from f2_eq46: s[m] = old[m] + 0.1*(new_base - old_base)) -> f5corr (saved model, test-only world, lambda 1) -> t4_0 blend.
# usage: python build_sub.py OUT RUNLIST   (run "name:tag" or "name:tag@var" -> test preds from fresh4/preds/var/test_name_tag.npy)
import sys, os, json, time

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, pandas as pd, polars as pl, lightgbm as lgb

W = "work/fresh_1113"
D = W + "/data"
F2 = "work/fresh2_1117/subs"
O = "work/fresh4_1118"
O5 = "work/fresh5_1118"
t0 = time.time()
out = sys.argv[1]
rl = sys.argv[2]
runs = (open(rl).read().strip() if os.path.exists(rl) else rl).split(",")
LAM = float(os.environ.get("LAM", "1.0"))
WMIX = float(os.environ.get("WMIX", "0.35"))


def RD(n):
    for r in [
        O5 + "/runs",
        O + "/runs",
        "work/fresh3_1117/runs",
        "work/fresh2_1117/runs",
        W + "/runs",
    ]:
        if os.path.isdir(f"{r}/{n}"):
            return f"{r}/{n}"


K = np.load(f"{D}/feat/test_v1_K.npy")
ft = K[:, 0]
assert (K[:, 1] == np.load(f"{D}/test/c_item_id.npy")).all()
start = np.r_[0, np.flatnonzero(np.diff(ft)) + 1]
cnt = np.diff(np.r_[start, len(ft)])
inv = np.repeat(np.arange(len(start)), cnt)


def z(x):
    x = np.asarray(x, dtype=np.float64)
    mu = np.add.reduceat(x, start) / cnt
    d = x - mu[inv]
    sd = np.sqrt(np.add.reduceat(d * d, start) / cnt)
    return d / (sd[inv] + 1e-12)


def pr(x):
    return pd.Series(x).groupby(ft).rank(pct=True).to_numpy()


def load(rn):
    rn, var = (rn.split("@") + [""])[:2]
    name, tag = (rn.split(":") + ["best"])[:2]
    f = (
        f"{O}/preds/{var}/test_{name}_{tag}.npy"
        if var
        else f"{RD(name)}/test_pred_{tag}.npy"
    )
    P = np.load(f).astype(np.float64)
    return P[:, 0] + 0.25 * P[:, 1]


bt = z(z(sum(z(load(r)) for r in runs)))
bt_old = np.load(f"{F2}/f2_eq46_stack_test.npy").astype(np.float64)
st_old = np.load(f"{F2}/f2_eq46_test.npy").astype(np.float64)
m = np.load(f"{D}/leak/test_X.npy", mmap_mode="r")[:, 0] > 0
m = np.asarray(m)
st = bt.copy()
st[m] = st_old[m] + 0.1 * (bt[m] - bt_old[m])
print(
    "my part vs f2_eq46 test: corr",
    round(float(np.corrcoef(bt, bt_old)[0, 1]), 6),
    "override rows",
    int(m.sum()),
    flush=True,
)
# f5corr exactly as f5corr_f2.py apply("test"), saved model
s = open(W + "/src/f5corr.py").read()
a = s.index("def world_feats")
b = s.index("names=json.load", a)
ns = {"np": np, "pl": pl}
exec(s[a:b], ns)
wf = ns["world_feats"]
names = json.load(open(f"{D}/feat/val_v1_names.json"))
cf5, cf4, cM = names.index("f5"), names.index("f4"), names.index("M")
Xs = np.load(f"{D}/feat/test_v1_X.npy", mmap_mode="r")
ts = np.load(f"{D}/test/ts.npy")[ft]
f5 = np.asarray(Xs[:, cf5])
zt = z(st)
ctx = np.column_stack(
    [
        f5,
        np.asarray(Xs[:, cf4]),
        np.log(np.asarray(Xs[:, cM])),
        zt,
        ((ts + 10800) % 86400) / 3600.0,
    ]
).astype(np.float32)
c = lgb.Booster(model_file=os.environ.get("F5MODEL", f"{D}/f5corr_model.txt")).predict(
    np.concatenate([wf(K[:, 1], ts, f5), ctx], 1)
)
c_old = np.load(f"{F2}/f2_eq46b_f5_test.npy").astype(np.float64) - z(st_old)
print(
    "f5corr vs fresh2: corr", round(float(np.corrcoef(c, c_old)[0, 1]), 6), flush=True
)
A = np.load(f"{D}/feat/test_score_anchorA.npy")
if os.environ.get(
    "ANCHOR"
):  # 19.11: anchor without the 0.2*z(GBDT cfrec_prev2) term = z(Kirill u4749_s42_h47w3_h49w3), read-only; ANCHOR=<name> -> fresh5_1118/subs/anchor/<name>.parquet (lightened A, src/anchor5.py)
    import hashlib

    bp = "work/avito_claude/research_claude/subs/u4749_s42_h47w3_h49w3.parquet"
    if os.environ["ANCHOR"] == "u4749":
        assert (
            hashlib.md5(open(bp, "rb").read()).hexdigest()
            == "e7c3ea1d4e9b9723e5799774b9fd7cf0"
        )
    elif os.environ["ANCHOR"].startswith("kirill:"):
        bp = (
            f"work/avito_claude/research_claude/subs/{os.environ['ANCHOR'][7:]}.parquet"
        )
        print(
            "ANCHOR", bp, hashlib.md5(open(bp, "rb").read()).hexdigest(), flush=True
        )  # read-only
    else:
        bp = f"work/fresh5_1118/subs/anchor/{os.environ['ANCHOR']}.parquet"
        print("ANCHOR", bp, hashlib.md5(open(bp, "rb").read()).hexdigest(), flush=True)
    u = pl.read_parquet(bp)
    fidt = np.load(f"{D}/test/feed_id.npy")
    kk = pl.DataFrame(
        {"feed_id": fidt[ft].astype(np.int32), "item_id": K[:, 1].astype(np.int32)}
    ).with_row_index("r")
    j = kk.join(
        u.with_columns(
            pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)
        ),
        on=["feed_id", "item_id"],
        how="left",
    ).sort("r")
    assert j["score"].null_count() == 0
    A_old = A
    A = z(j["score"].to_numpy().astype(np.float64))
    print(
        "ANCHOR: corr z with old anchor",
        round(float(np.corrcoef(A, z(A_old))[0, 1]), 6),
        flush=True,
    )
zA = z(A)
zb = zt
hasf = np.load(f"{D}/leak/test_hasf.npy")[ft]
sc = np.where(hasf, 0.3 * zA + 0.7 * zb, A + (WMIX / (1 - WMIX)) * (zb + LAM * c))
fid = np.load(f"{D}/test/feed_id.npy")
ss = pl.read_parquet(
    "work/avito_jupyter_bundle/work/data/competition/sample_submission.parquet"
)
sub = pl.DataFrame(
    {
        "feed_id": fid[ft].astype(np.int32),
        "item_id": K[:, 1].astype(np.int32),
        "score": sc.astype(np.float32),
    }
)
chk = ss.select(["feed_id", "item_id"]).join(sub, on=["feed_id", "item_id"], how="left")
assert len(chk) == len(ss) and chk["score"].null_count() == 0 and np.isfinite(sc).all()
os.makedirs(f"{O5}/subs", exist_ok=True)
chk.write_parquet(f"{O5}/subs/{out}.parquet", compression="zstd")
np.save(f"{O5}/subs/{out}_test.npy", sc.astype(np.float32))
np.save(f"{O5}/subs/{out}_mypart_test.npy", bt.astype(np.float32))
ref = pl.read_parquet(f"{F2}/t4_0_f2_eq46s_w35_futfix.parquet")
assert (ref["feed_id"].to_numpy() == chk["feed_id"].to_numpy()).all() and (
    ref["item_id"].to_numpy() == chk["item_id"].to_numpy()
).all()
r0 = pd.Series(ref["score"].to_numpy()).groupby(ref["feed_id"].to_numpy()).rank()
r1 = pd.Series(chk["score"].to_numpy()).groupby(chk["feed_id"].to_numpy()).rank()
print(
    "written",
    out,
    "| vs t4_0_f2_eq46s: rank corr",
    round(float(np.corrcoef(r0, r1)[0, 1]), 6),
    "same rank share",
    round(float((r0.to_numpy() == r1.to_numpy()).mean()), 4),
    round(time.time() - t0),
    flush=True,
)
