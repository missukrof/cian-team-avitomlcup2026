import numpy as np

d = "work/tmp/avito_claude/packed/train"
nc = np.load(f"{d}/n_cand.npy")
ts = np.load(f"{d}/timestamp.npy").astype(np.int64)
day = np.repeat((ts - ts.min()) // 86400, nc)
st = np.load(f"{d}/c_stats_lag.npy", mmap_mode="r")
c0 = np.asarray(st[:, 0]) > 0
c3 = np.asarray(st[:, 3]) > 0
for k in range(int(day.max()) + 1):
    m = day == k
    print(k, int(m.sum()), round(float(c0[m].mean()), 3), round(float(c3[m].mean()), 3))
