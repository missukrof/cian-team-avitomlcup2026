# item2vec (skip-gram, negative sampling) with gensim over the de-leaked history corpus.
# usage: THREADS=8 python src/i2v_gensim.py <dim> <window> <negative> <epochs> <out_name>
import sys, os, time, logging

sys.path.insert(0, "work/fresh_1113/pylib")
import numpy as np, polars as pl

logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
D = "work/fresh_1113/data"
O = f"{D}/i2v"
t0 = time.time()
DIM = int(sys.argv[1])
WIN = int(sys.argv[2])
NEG = int(sys.argv[3])
EP = int(sys.argv[4])
NAME = sys.argv[5]
TH = int(os.environ.get("THREADS", "8"))
txt = f"{O}/corpus.txt"
if not os.path.exists(txt):
    nl = 0
    nt = 0
    with open(txt + ".tmp", "wb") as f:
        for s in ["train", "val", "test"]:
            tok = np.load(f"{O}/{s}_tok.npy", mmap_mode="r")
            H = np.load(f"{D}/{s}/H.npy").astype(np.int64)
            off = np.r_[0, np.cumsum(H)]
            CH = 200000
            for a in range(0, len(H), CH):
                b = min(len(H), a + CH)
                t = np.asarray(tok[off[a] : off[b]])
                fidx = np.repeat(np.arange(a, b, dtype=np.int32), H[a:b])
                m = t >= 0
                df = (
                    pl.DataFrame({"f": fidx[m], "t": t[m]})
                    .group_by("f", maintain_order=True)
                    .agg(pl.col("t").cast(pl.String).str.join(" "), pl.len().alias("n"))
                    .filter(pl.col("n") >= 2)
                )
                f.write(("\n".join(df["t"].to_list()) + "\n").encode())
                nl += len(df)
                nt += int(df["n"].sum())
            print(s, "lines", nl, "tokens", nt, round(time.time() - t0), flush=True)
    os.rename(txt + ".tmp", txt)
print(
    "corpus ready",
    os.path.getsize(txt) / 1e9,
    "GB",
    round(time.time() - t0),
    flush=True,
)
from gensim.models import Word2Vec

m = Word2Vec(
    corpus_file=txt,
    vector_size=DIM,
    window=WIN,
    min_count=1,
    sg=1,
    hs=0,
    negative=NEG,
    sample=1e-4,
    workers=TH,
    epochs=EP,
    seed=1,
)
print("trained", round(time.time() - t0), "vocab", len(m.wv.index_to_key), flush=True)
V = int(np.load(f"{O}/vocab.npy", mmap_mode="r").shape[0])
keys = np.array(m.wv.index_to_key, dtype=np.int64)
vec = m.wv.vectors
vec = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
out = np.lib.format.open_memmap(
    f"{O}/{NAME}.npy", mode="w+", dtype=np.float16, shape=(V, DIM)
)
out[:] = 0
CH = 2_000_000
for a in range(0, len(keys), CH):
    out[keys[a : a + CH]] = vec[a : a + CH].astype(np.float16)
out.flush()
cnt = np.zeros(V, np.int32)
cnt[keys] = (
    np.array([m.wv.get_vecattr(k, "count") for k in m.wv.index_to_key[:0]] or 0)
    if False
    else 0
)
np.save(f"{O}/{NAME}_has.npy", np.isin(np.arange(V), keys))
print(
    "saved",
    NAME,
    out.shape,
    "with vectors",
    len(keys),
    round(time.time() - t0),
    flush=True,
)
