"""After N1/N2: (1) plain averages of the models trained with the auxiliary prod-order task;
(2) is the predicted prod order (aux head) useful NON-linearly on top of the click score? In train both ends of the shown
feed are clicked more often (U-shape), a linear 'main + w*aux' cannot use that. Small LightGBM stacker on
[click z-score, aux z-score, aux rank from top / from end, feed size], fitted on one day of val and scored on the other.
Val only."""

import sys, time
import numpy as np, lightgbm as lgb

try:
    from cup import ndcg_flat
except ImportError:
    from cupnp import ndcg_flat
from blend import znorm

D = './tmp/cup2/data'
R = './tmp/cup2/runs'
AUX = sys.argv[1:] or [
    'M3_joint_lm4cc_e4_aux15',
    'M2_joint_lm4cc_e4_aux5',
    'N1_joint_cl6_aux15_e4',
    'N2_joint_d384_aux15_e4',
]
t0 = time.time()
off = np.load(f'{D}/val/c_off.npy')
y = np.load(f'{D}/val/c_target.npy').astype(np.float32)
n = len(off) - 1
M = np.diff(off)
ts = np.load(f'{D}/val/ts.npy').astype(np.int64)
cut = int(np.argmax(np.diff(ts))) + 1
late = np.arange(n) >= cut
fe = np.repeat(np.arange(n), M)
lc = late[fe]
print('val feeds', n, 'early', cut, 'late', n - cut, 'rows', len(y), flush=True)


def rep(name, s):
    nd = ndcg_flat(s.astype(np.float32), y, off)
    print(f'{name:52s} all {nd.mean():.5f} early {nd[~late].mean():.5f} late {nd[late].mean():.5f}', flush=True)
    return nd


Z = {r: znorm(np.load(f'{R}/{r}/val_zs.npy'), off) for r in AUX}
A = {r: znorm(np.load(f'{R}/{r}/val_aux.npy'), off) for r in AUX}
for r in AUX:
    rep(r, Z[r])
for k in range(2, len(AUX) + 1):
    rep('mean of first %d aux models' % k, sum(Z[r] for r in AUX[:k]))
zb = znorm(sum(Z.values()), off)
za = znorm(sum(A.values()), off)
nb = rep('BASE = mean of all aux models', zb)
rep('aux heads (mean) alone', za)
rep('minus aux heads alone', -za)
print(
    'corr(main z, aux z)',
    float(np.mean(zb * za)),
    'corr between aux heads of two models',
    float(np.mean(A[AUX[0]] * A[AUX[1]])),
    flush=True,
)


def rank_in_feed(s):  # 0 = highest score
    o = np.lexsort((-s, fe))
    rk = np.empty(len(s), np.int64)
    rk[o] = np.arange(len(s)) - np.repeat(off[:-1], M)
    return rk


ra = rank_in_feed(za)
rb = rank_in_feed(zb)
Mc = np.repeat(M, M)
# descriptive: click rate by predicted prod-order decile inside the feed, and residual vs the click score
dec = np.minimum(ra * 10 // Mc, 9)
print(
    'CTR by decile of predicted prod order (0 = predicted top):',
    [round(float(y[dec == k].mean()), 4) for k in range(10)],
    flush=True,
)
print(
    'CTR of predicted first / predicted last item:',
    float(y[ra == 0].mean()),
    float(y[ra == Mc - 1].mean()),
    'mean CTR',
    float(y.mean()),
    flush=True,
)
# same deciles, but only for candidates in the top-10 by the click score (does aux still separate them?)
top = rb < 10
print(
    'inside click-score top-10: CTR by aux decile:',
    [round(float(y[top & (dec == k)].mean()), 4) for k in range(10)],
    flush=True,
)
# parametric: zb + a*za + b*za^2
for a in (0.0, -0.05, 0.05):
    for b in (-0.05, -0.02, 0.02, 0.05):
        nd = ndcg_flat(zb + a * za + b * za * za, y, off)
        print(
            f'  zb + {a}*za + {b}*za^2: all {nd.mean() - nb.mean():+.5f} early {nd[~late].mean() - nb[~late].mean():+.5f} late {nd[late].mean() - nb[late].mean():+.5f}',
            flush=True,
        )

X = np.c_[zb, za, ra / Mc, (Mc - 1 - ra), ra, rb / Mc, Mc, za * za].astype(np.float32)
names = ['zb', 'za', 'ra_pct', 'ra_from_end', 'ra', 'rb_pct', 'M', 'za2']
P = dict(
    objective='lambdarank',
    learning_rate=0.03,
    num_leaves=7,
    min_data_in_leaf=2000,
    lambda_l2=50.0,
    feature_fraction=0.8,
    num_threads=24,
    verbose=-1,
    lambdarank_truncation_level=300,
    seed=1,
)
for tag, trm in (('fit early -> score late', ~late), ('fit late -> score early', late)):
    rows = trm[fe]
    ds = lgb.Dataset(X[rows], y[rows], group=M[trm], feature_name=names, init_score=zb[rows].astype(np.float64))
    for cols, nm in ((None, 'all features'),):
        m = lgb.train(P, ds, 300)
        for it in (25, 50, 100, 200, 300):
            p = zb + m.predict(X, num_iteration=it).astype(np.float32)
            nd = ndcg_flat(p, y, off)
            print(
                f'{tag} [{nm}] it{it}: fit-day {nd[trm].mean() - nb[trm].mean():+.5f} OTHER day {nd[~trm].mean() - nb[~trm].mean():+.5f}',
                flush=True,
            )
        print('   gain', sorted(zip(m.feature_importance('gain').round(0).tolist(), names), reverse=True), flush=True)
    # control: the same stacker without aux features (how much a re-shaping of zb alone gives)
    Xc = X[:, [0, 5, 6]]
    dsc = lgb.Dataset(Xc[rows], y[rows], group=M[trm], init_score=zb[rows].astype(np.float64))
    mc = lgb.train(P, dsc, 300)
    for it in (50, 200):
        nd = ndcg_flat(zb + mc.predict(Xc, num_iteration=it).astype(np.float32), y, off)
        print(
            f'{tag} [control: no aux] it{it}: fit-day {nd[trm].mean() - nb[trm].mean():+.5f} OTHER day {nd[~trm].mean() - nb[~trm].mean():+.5f}',
            flush=True,
        )
print('done', time.time() - t0)
