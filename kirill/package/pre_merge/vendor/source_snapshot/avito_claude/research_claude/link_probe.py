"""Upper bound of linking feeds of one person across user_ids: val positives not caught by own later feeds (fh = 0) that sit in the
history of a later feed of another user; and how many of those users share >= 20 history items with the feed's user."""

import os, sys
import numpy as np

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
import blend as B
from train_nn import Split

va = Split("val")
fh, fc, _ = B.future_flags(va)
y = np.asarray(va.a["c_y"]) > 0
users = np.asarray(va.a["user_id"])
ts = np.asarray(va.a["timestamp"])
c_item = np.asarray(va.a["c_item"])
h_item = np.asarray(va.a["h_item"])
print(
    f"positives {y.sum()}, caught by fh {np.mean(fh[y]):.3f}, fh rows that are positive {np.mean(y[fh]):.3f}"
)
# user history sets
uh = {}
for f in range(len(va)):
    uh.setdefault(int(users[f]), set()).update(
        h_item[va.h_off[f] : va.h_off[f + 1]].tolist()
    )
# item -> list of (ts, user) of feeds whose history contains it
from collections import defaultdict

inv = defaultdict(list)
for f in range(len(va)):
    for it in set(h_item[va.h_off[f] : va.h_off[f + 1]].tolist()):
        inv[it].append((int(ts[f]), int(users[f])))
n_other = n_link = n_link_neg = n_other_neg = 0
rows = np.flatnonzero(~fh)
fid_row = np.repeat(np.arange(len(va)), va.n_cand)
for r in rows:
    f = fid_row[r]
    u = int(users[f])
    t = int(ts[f])
    lst = [v for (tt, v) in inv.get(int(c_item[r]), ()) if tt > t and v != u]
    if not lst:
        continue
    link = any(len(uh[u] & uh[v]) >= 20 for v in set(lst)) if u != 0 else False
    if y[r]:
        n_other += 1
        n_link += link
    else:
        n_other_neg += 1
        n_link_neg += link
pos_left = int((y & ~fh).sum())
print(
    f"positives not in own later feeds: {pos_left}; in a later history of another user: {n_other} ({n_other / pos_left:.3f}); "
    f"of them with a linked user (>=20 common history items): {n_link}"
)
print(
    f"negatives not in own later feeds in another later history: {n_other_neg}; linked: {n_link_neg}"
)
