"""Time-lagged train-label statistics for train rows -> PACK/train/c_stats_lag.npy (same 17 columns as c_stats.npy).

For a train feed at time t, columns 0 and 3-5 count only train feeds of the item that happened before t - lag, where lag
is drawn per feed uniformly from [LAG_MIN, LAG_MAX] days. Val sits 2-5 days and test 6-10 days after the end of train,
so train rows now see stats as stale and as often empty as val/test rows do. Other columns are copied from c_stats.npy;
val and test keep their c_stats.npy (they already only see the past).
"""

import numpy as np

PACK = "work/tmp/avito_claude/packed"
LAG_MIN, LAG_MAX = 2.0, 10.0


def main():
    d = f"{PACK}/train"
    nc = np.load(f"{d}/n_cand.npy")
    fts = np.load(f"{d}/timestamp.npy").astype(np.int64)
    rng = np.random.default_rng(2026)
    lag = (rng.uniform(LAG_MIN, LAG_MAX, len(nc)) * 86400).astype(np.int64)
    t0 = fts.min()
    t = np.repeat(fts - t0, nc)
    cut = np.repeat(fts - t0 - lag, nc)
    item = np.load(f"{d}/c_item.npy").astype(np.int64)
    y = np.load(f"{d}/c_y.npy").astype(np.float64)
    pos = np.load(f"{d}/c_pos.npy").astype(np.int64)
    pmax = 1024
    pc = np.minimum(pos, pmax - 1)
    rate = np.bincount(pc, weights=y, minlength=pmax) / np.maximum(
        np.bincount(pc, minlength=pmax), 1
    )
    exam = rate / rate[0]
    for p in range(51, pmax):
        exam[p] = min(exam[p], exam[p - 1]) if exam[p] > 0 else exam[p - 1]
    e = exam[pc]
    del pos, pc
    prior_rate = y.sum() / e.sum()
    print("rows", len(item), "prior rate", prior_rate, flush=True)

    key = (item << 32) | t
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    del key
    cy = np.concatenate([[0.0], np.cumsum(y[order])])
    ce = np.concatenate([[0.0], np.cumsum(e[order])])
    del order, y, e
    print("sorted", flush=True)

    def search(q):
        o = np.argsort(q, kind="stable")
        r = np.empty(len(q), np.int64)
        r[o] = np.searchsorted(key_s, q[o], side="left")
        return r

    start = search(item << 32)
    stop = search((item << 32) | np.maximum(cut, 0))
    stop = np.where(cut > 0, stop, start)
    n_imp = (stop - start).astype(np.float32)
    p_ = cy[stop] - cy[start]
    e_ = ce[stop] - ce[start]
    del key_s, cy, ce, start, stop, item, t, cut
    out = np.lib.format.open_memmap(
        f"{d}/c_stats_lag.npy", mode="w+", dtype=np.float32, shape=(len(n_imp), 17)
    )
    src = np.load(f"{d}/c_stats.npy", mmap_mode="r")
    step = 20_000_000
    for a in range(0, len(n_imp), step):
        b = min(a + step, len(n_imp))
        blk = np.array(src[a:b])
        blk[:, 0] = n_imp[a:b]
        blk[:, 3] = p_[a:b]
        blk[:, 4] = e_[a:b]
        blk[:, 5] = (p_[a:b] + 2.0 * prior_rate) / (e_[a:b] + 2.0) / prior_rate
        out[a:b] = blk
    out.flush()
    print(
        "train rows with lagged impressions > 0:",
        round(float((n_imp > 0).mean()), 3),
        "with lagged positives > 0:",
        round(float((p_ > 0).mean()), 3),
        flush=True,
    )
    print(
        "old: impressions > 0:",
        round(float((np.asarray(src[:, 0]) > 0).mean()), 3),
        "positives > 0:",
        round(float((np.asarray(src[:, 3]) > 0).mean()), 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
