import numpy as np, overnight as O, train_nn_v9 as T

tr = T.Split("train", True)
p = O.ResumableBatches(tr, 64, 384, 41, 0, 0).plan()
a = np.concatenate(p)
print(len(p), len(a), len(np.unique(a)) == len(tr) == len(a))
nc = np.minimum(tr.n_cand, 384).astype(np.int64)
nh = np.maximum(tr.n_hist, 1).astype(np.int64)
pad = sum(len(b) * (nc[b].max() + nh[b].max() + 1) for b in p)
print("token efficiency", round((nc + nh + 1).sum() / pad, 3))
