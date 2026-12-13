import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import l5_incr as L5

L5.W = (-0.1, -0.07, -0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1)
z = np.load(os.path.join(os.environ.get('LEAK_CACHE', 'cache'), 'l19_feats.npz'))
zf = L5.zfeed
top = [
    'maxcos_hist_all',
    'rank_f3_in_cat',
    'maxcos_hist_newest20',
    'meancos_hist20',
    'cos_cat_centroid_in_feed',
    'cos_user_emb',
    'cat_share_hist20',
]
X = {k: zf(np.nan_to_num(z[k].astype(np.float64))) for k in top}
for k in top:
    L5.honest(k, X[k])

comb = (
    0.0621 * X['maxcos_hist_all']
    + 0.0905 * X['rank_f3_in_cat']
    - 0.0380 * X['cos_cat_centroid_in_feed']
    + 0.0338 * X['cos_user_emb']
    + 0.0242 * X['cat_share_hist20']
)
comb = comb / comb.std()
L5.honest('joint (logit-weighted)', comb)
