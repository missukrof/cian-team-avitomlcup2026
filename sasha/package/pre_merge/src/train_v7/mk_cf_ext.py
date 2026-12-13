# Build a drop-in replacement of the 18-col collaborative file where the "whole history" columns come from the extended query (cf_score_ext.py):
#   s_all, n_all, ss_all <- s_ext, n_ext, ss_ext ; mx_all, nl_all <- mx_ext, nl_ext ; the rest (recent-events queries, top-100, item-level) unchanged.
# Variants: full (all five columns), knn (only the user-kNN three), max (elementwise max of old and new for the five).
# Usage: python mk_cf_ext.py <part>
import numpy as np, sys, os

part = sys.argv[1]
C = np.load(f'./tmp/cup7/cf/{part}_cf.npy').astype(np.float32)
X = np.load(f'./tmp/cup7/cf/{part}_cfx.npy').astype(np.float32)
m = [(0, 0), (1, 1), (8, 2), (15, 3), (17, 4)]
for var in ['full', 'knn', 'max']:
    D = C.copy()
    for j, k in m if var != 'knn' else m[:3]:
        D[:, j] = np.maximum(C[:, j], X[:, k]) if var == 'max' else X[:, k]
    os.makedirs(f'./tmp/cup7/cf_ext_{var}', exist_ok=True)
    np.save(f'./tmp/cup7/cf_ext_{var}/{part}_cf.npy', D.astype(np.float16))
    print(part, var, 'rows changed', float((D != C).any(1).mean()))
