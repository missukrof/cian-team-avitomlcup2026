"""06.11: future features of research_fable/leak_train4.py (NAMES, feats on val + test) aligned to train_nn Split row order,
for finetuning with future features inside the network. Writes research_claude/futX_{val,test}.npy (float32, NaN kept)."""

import glob, os, sys

os.environ["OMP_NUM_THREADS"] = "4"
os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from train_nn import Split

DATA = "work/avito_jupyter_bundle/work/data/competition"
FS = ["f1", "f2", "f3", "f4", "f5"]
D = 86400
DAY0 = 1788642048
WINDOWS = [(DAY0 + 4 * D, DAY0 + 9 * D), (DAY0 + 11 * D, DAY0 + 15 * D)]


def flat(t, cols):
    lens = pc.list_value_length(t["item_id"]).to_numpy(zero_copy_only=False)
    d = {}
    for c in cols:
        col = t[c].combine_chunks()
        d[c] = (
            col.flatten().to_numpy(zero_copy_only=False)
            if (pa.types.is_list(col.type) or pa.types.is_large_list(col.type))
            else np.repeat(col.to_numpy(zero_copy_only=False), lens)
        )
    return d


def load(split, lo=None, hi=None):
    cols = (
        ["feed_id", "timestamp", "item_id"]
        + FS
        + (["target"] if split != "test" else [])
    )
    parts = []
    for f in sorted(glob.glob(f"{DATA}/{split}/impressions/*.parquet")):
        t = pq.read_table(f, columns=cols)
        if lo is not None:
            t = t.filter(
                pc.and_(
                    pc.greater_equal(t["timestamp"], lo), pc.less(t["timestamp"], hi)
                )
            )
        if t.num_rows == 0:
            continue
        d = flat(t, cols)
        parts.append(
            {
                k: (
                    v.astype(np.float32)
                    if k in FS
                    else v.astype(np.int64)
                    if k in ("timestamp", "item_id", "feed_id")
                    else v.astype(np.int8)
                )
                for k, v in d.items()
            }
        )
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


NAMES = (
    FS
    + ["log_gap_next"]
    + [f"dn_{c}" for c in FS]
    + [f"dl1_{c}" for c in FS]
    + [f"dl4_{c}" for c in FS]
    + [
        "n_later_1d",
        "n_later_1_4d",
        "n_earlier_1d",
        "log_gap_next2",
        "dn2_f5",
        "dl2_f5",
        "dl2_f4",
        "n_later_6h",
        "t_to_end_d",
    ]
)
IX = {n: i for i, n in enumerate(NAMES)}
CUR = [IX[c] for c in FS] + [IX["t_to_end_d"]]


def feats(item, ts, F, t_end):
    o = np.lexsort((ts, item))
    it_s, ts_s, F_s = item[o], ts[o], F[o]
    n = len(o)
    ar = np.arange(n)
    key = (it_s << 32) | ts_s

    def nxt_from(ts0, gap):
        j = np.searchsorted(key, (it_s << 32) | (ts0 + gap), side="left")
        ok = j < n
        j2 = np.minimum(j, n - 1)
        ok &= it_s[j2] == it_s
        return np.where(ok, j2, -1)

    def last_within(h):
        j = np.searchsorted(key, (it_s << 32) | (ts_s + h), side="right") - 1
        ok = (j >= 0) & (j > ar)
        j2 = np.maximum(j, 0)
        ok &= (it_s[j2] == it_s) & (ts_s[j2] > ts_s)
        return np.where(ok, j2, -1)

    def cnt(lo, hi):
        return (
            np.searchsorted(key, (it_s << 32) | (ts_s + hi), side="right")
            - np.searchsorted(key, (it_s << 32) | (ts_s + lo), side="left")
        ).astype(np.float32)

    def dF(j, cols=None):
        Fc = F_s if cols is None else F_s[:, cols]
        return np.where(
            j[:, None] >= 0, Fc[np.maximum(j, 0)] - Fc, np.float32(np.nan)
        ).astype(np.float32)

    def gap_of(j):
        return np.log1p(np.where(j >= 0, ts_s[np.maximum(j, 0)] - ts_s, np.nan)).astype(
            np.float32
        )

    nx = nxt_from(ts_s, 1800)
    nx2 = np.where(nx >= 0, nxt_from(ts_s[np.maximum(nx, 0)], 1800), -1)
    l1, l2, l4 = last_within(D), last_within(2 * D), last_within(4 * D)
    n_earlier = (
        np.searchsorted(key, (it_s << 32) | (ts_s - 1), side="right")
        - np.searchsorted(key, (it_s << 32) | (ts_s - D), side="left")
    ).astype(np.float32)
    X = np.column_stack(
        [
            F_s.astype(np.float32),
            gap_of(nx),
            dF(nx),
            dF(l1),
            dF(l4),
            cnt(1800, D),
            cnt(D, 4 * D),
            n_earlier,
            gap_of(nx2),
            dF(nx2, [4]),
            dF(l2, [4]),
            dF(l2, [3]),
            cnt(1800, 6 * 3600),
            (np.minimum(t_end - ts_s, 4 * D) / float(D)).astype(np.float32),
        ]
    )
    assert X.shape[1] == len(NAMES), (X.shape, len(NAMES))
    inv = np.empty(n, np.int64)
    inv[o] = ar
    return X[inv]


v = load("val")
te_ = load("test")
n_v = len(v["item_id"])
item = np.concatenate([v["item_id"], te_["item_id"]])
tsr = np.concatenate([v["timestamp"], te_["timestamp"]])
F = np.stack([np.concatenate([v[c], te_[c]]) for c in FS], 1)
X = feats(item, tsr, F, int(tsr.max()))
va, te = Split("val"), Split("test")


def key2(f, i):
    return (np.asarray(f, np.int64) << 32) | np.asarray(i, np.int64)


def to_split(sp, f_raw, i_raw):
    k_sp = key2(
        np.repeat(np.asarray(sp.a["feed_id"]), sp.n_cand), np.asarray(sp.a["c_item"])
    )
    k_raw = key2(f_raw, i_raw)
    oo = np.argsort(k_raw)
    idx = np.searchsorted(k_raw[oo], k_sp)
    assert np.array_equal(k_raw[oo][idx], k_sp)
    return oo[idx]


X_v, X_t = (
    X[:n_v][to_split(va, v["feed_id"], v["item_id"])],
    X[n_v:][to_split(te, te_["feed_id"], te_["item_id"])],
)
ref = np.load("research_fable/leak4_X_val.npy")
print(
    "same as leak4_X_val:",
    np.allclose(np.nan_to_num(ref, nan=-9), np.nan_to_num(X_v, nan=-9)),
)
np.save("research_claude/futX_val.npy", X_v.astype(np.float32))
np.save("research_claude/futX_test.npy", X_t.astype(np.float32))
print(X_v.shape, X_t.shape, NAMES)
