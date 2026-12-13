"""09.11 claude: spherical k-means (K=1024) over content embeddings of items, sampled from the train / val / test item tables
(400k / 150k / 150k rows, non-zero), for --nclust in xp_overnight3p.py. Output research_claude/xp_cent1024.npy (K x 128 float32)."""

import os, sys, json, numpy as np, torch

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
OUT = "research_claude/xp_cent1024.npy"
assert not os.path.exists(OUT)
import cl_train_nn_v11m as T

rng = np.random.default_rng(0)
parts = []
for name, n in (("train", 400_000), ("val", 150_000), ("test", 150_000)):
    sp = T.Split(name)
    idx = np.sort(rng.choice(sp.emb.shape[0], n, replace=False))
    v = np.asarray(sp.emb[idx]).astype(np.float32)
    v = v[np.abs(v).sum(1) > 0]
    parts.append(v)
    print(name, sp.emb.shape, len(v), flush=True)
X = torch.from_numpy(np.concatenate(parts)).cuda()
X = torch.nn.functional.normalize(X, dim=-1)
K = 1024
C = X[torch.from_numpy(rng.choice(len(X), K, replace=False)).cuda()].clone()
for it in range(25):
    a = torch.cat(
        [(X[i : i + 100_000] @ C.T).argmax(1) for i in range(0, len(X), 100_000)]
    )
    S = torch.zeros(K, X.shape[1], device=X.device).index_add_(0, a, X)
    cnt = torch.bincount(a, minlength=K)
    empty = cnt == 0
    S[empty] = X[torch.randint(0, len(X), (int(empty.sum()),), device=X.device)]
    C = torch.nn.functional.normalize(S, dim=-1)
    if it % 5 == 4 or it == 24:
        sim = torch.cat(
            [
                (X[i : i + 100_000] @ C.T).max(1).values
                for i in range(0, len(X), 100_000)
            ]
        ).mean()
        print(
            json.dumps(
                {
                    "it": it,
                    "mean_sim": round(float(sim), 4),
                    "empty": int(empty.sum()),
                    "max_cnt": int(cnt.max()),
                    "min_cnt": int(cnt.min()),
                }
            ),
            flush=True,
        )
np.save(OUT, C.cpu().numpy().astype(np.float32))
print("saved", OUT)
