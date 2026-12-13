# pub116.py : structure of the 116 'future' feeds vs a "score only the last feed of each user" rule; anon feeds by day.
import numpy as np, glob, os

D = "work/fresh_1113/data"
uid = np.load(f"{D}/test/user_id.npy")
ts = np.load(f"{D}/test/ts.npy").astype(np.int64)
fid = np.load(f"{D}/test/feed_id.npy")
N = len(uid)
day = (ts + 3 * 3600) // 86400
d0 = day.min()
order = np.argsort(ts, kind="stable")
rank = np.empty(N, int)
rank[order] = np.arange(N)
pub = rank < int(0.3 * N)
print(
    "feeds",
    N,
    "public(first 30% by ts)",
    pub.sum(),
    "days",
    np.unique(day - d0, return_counts=True),
)
named = uid != 0
u, inv, cnt = np.unique(uid[named], return_inverse=True, return_counts=True)
last = np.zeros(N, bool)
idx = np.flatnonzero(named)
mx = np.full(len(u), -1)
np.maximum.at(mx, inv, ts[idx])
last[idx] = ts[idx] == mx[inv]
print(
    "named feeds",
    named.sum(),
    "named users",
    len(u),
    "users with >=2 feeds",
    (cnt >= 2).sum(),
    "non-last named feeds",
    (named & ~last).sum(),
    "of them public",
    (named & ~last & pub).sum(),
)
print(
    "anon feeds",
    (~named).sum(),
    "anon in public",
    (~named & pub).sum(),
    "anon by day",
    np.bincount((day - d0)[~named]),
)
fm = [f for f in glob.glob(f"{D}/leak/*")]
print("leak files", [os.path.basename(f) for f in fm][:20])
