# Two-level (category -> item) features for the stack, val and test:
#  per candidate: n in its category in the feed; for signals x (NN long-avg score, f1, f3, f5, h_max, h_l10mean, ui_cos):
#   rank pct within its category, x - category max, category mean (category strength), category max rank among the feed's categories.
# Usage: python feat_catrel.py <nn_avg_dir>   (dir with val.npy/test.npy of the long-net average, train-only -> no leakage on val)
import numpy as np, sys, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

nn_dir = sys.argv[1]
n1 = json.load(open('./tmp/cup7/feat/v1_names.json'))
for part in ['val', 'test']:
    d = load(part, ['c_off', 'c_cat'], mmap=False)
    off = d['c_off']
    fi = feed_index(off)
    N = len(fi)
    F = len(off) - 1
    A = np.load(f'./tmp/cup7/feat/{part}_v1.npy')
    sig = {'nn': np.load(f'{nn_dir}/{part}.npy').astype(np.float64)}
    for n in ['f1', 'f3', 'f5', 'h_max', 'h_l10mean', 'ui_cos']:
        sig[n] = np.nan_to_num(A[:, n1.index(n)].astype(np.float64), nan=-2.0)
    key = fi.astype(np.int64) * 64 + d['c_cat'].astype(np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    G = len(uk)
    gf = (uk // 64).astype(np.int64)
    gcnt = np.bincount(inv, minlength=G).astype(np.float64)
    cols, names = [gcnt[inv]], ['cr_n']
    ncat_feed = np.bincount(gf, minlength=F)
    for nm, x in sig.items():
        gmax = np.full(G, -np.inf)
        np.maximum.at(gmax, inv, x)
        gmean = np.bincount(inv, weights=x, minlength=G) / gcnt
        o = np.lexsort((x, inv))
        r = np.empty(N)
        gstart = np.r_[0, np.cumsum(gcnt)[:-1]].astype(np.int64)
        r[o] = np.arange(N) - np.repeat(gstart, gcnt.astype(np.int64))
        rk = r / np.maximum(gcnt[inv] - 1, 1)
        # rank of the category (by its max) among categories of the feed (0 = best)
        og = np.lexsort((-gmax, gf))
        cr = np.empty(G)
        fstart = np.r_[0, np.cumsum(ncat_feed)[:-1]]
        cr[og] = np.arange(G) - np.repeat(fstart, ncat_feed)
        cols += [rk, x - gmax[inv], gmean[inv], cr[inv] / np.maximum(ncat_feed[gf[inv]] - 1, 1)]
        names += [f'cr_{nm}_rk', f'cr_{nm}_dmax', f'cr_{nm}_cmean', f'cr_{nm}_crank']
    M = np.stack(cols, 1).astype(np.float32)
    np.save(f'./tmp/cup7/feat/{part}_cr.npy', M)
json.dump(names, open('./tmp/cup7/feat/cr_names.json', 'w'))
print('saved', M.shape, names[:6])
