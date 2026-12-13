"""Distilling the production ranker: LightGBM predicts the shown position (prod order) of train candidates from the
same features as gb4; then the predicted prod order is scored as a ranker of clicks on val (feeds there are shuffled).
usage: python gb_pos.py [n_train_feeds] [rounds]"""

import os, sys, json, time
import numpy as np, lightgbm as lgb
from cup import ndcg_flat, ragged_idx
from blend import znorm

GB = './tmp/cup2/gb4'
D = './tmp/cup2/data'
R = './tmp/cup2/runs'
NF = int(sys.argv[1]) if len(sys.argv) > 1 else 180000
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 300
t0 = time.time()
names = json.load(open(f'{GB}/names.json'))
cat_idx = [names.index('cat')]
X = np.load(f'{GB}/train_X.npy', mmap_mode='r')
off = np.load(f'{GB}/train_off.npy')
idx = np.load(f'{GB}/train_idx.npy')
ytr = np.load(f'{GB}/train_y.npy')
c_off = np.load(f'{D}/train/c_off.npy')
c_pos = np.load(f'{D}/train/c_pos.npy', mmap_mode='r')
n = len(idx)
HO = 20000
lo = n - NF - HO
rows = slice(int(off[lo]), int(off[n]))
M = np.diff(off)[lo:]
o = off[lo:] - off[lo]
pos = np.asarray(c_pos[ragged_idx(c_off[idx[lo:]], M)]).astype(np.int64)
fe = np.repeat(np.arange(len(M)), M)
order = np.lexsort((pos, fe))
rk = np.empty(len(pos), np.int64)
rk[order] = np.arange(len(pos)) - np.repeat(o[:-1], M)
y = np.asarray(ytr[rows]).astype(np.float32)
Xs = np.asarray(X[rows])
print('rows', Xs.shape, 'feeds', len(M), 'load', time.time() - t0, flush=True)
grade = np.select([pos == 0, pos <= 2, pos <= 9, pos <= 29, pos <= 79], [5, 4, 3, 2, 1], 0)
ntr_rows = int(o[NF])
tr = slice(0, ntr_rows)
ho = slice(ntr_rows, len(pos))
P = dict(
    objective='rank_xendcg',
    learning_rate=0.08,
    num_leaves=127,
    min_data_in_leaf=300,
    feature_fraction=0.6,
    bagging_fraction=0.7,
    bagging_freq=1,
    lambda_l2=10.0,
    num_threads=26,
    verbose=-1,
    max_bin=127,
    cat_smooth=50,
    seed=1,
)
ds = lgb.Dataset(Xs[tr], grade[tr], group=M[:NF], feature_name=names, categorical_feature=cat_idx, free_raw_data=False)

val_off = np.load(f'{D}/val/c_off.npy')
vy = np.load(f'{D}/val/c_target.npy')
VX = np.load(f'{GB}/val_X.npy')
ts = np.load(f'{D}/val/ts.npy').astype(np.int64)
cut = int(np.argmax(np.diff(ts))) + 1
late = np.arange(len(val_off) - 1) >= cut
zb = znorm(
    sum(
        znorm(np.load(f'{R}/{r}/val_zs.npy'), val_off)
        for r in ['J3_joint256_lm4cc_e4', 'K1_joint_lm4cc_e4_s41', 'K3_joint_lm4cc_e4_s43']
    ),
    val_off,
)
b_all = ndcg_flat(zb, vy, val_off).mean()
oh = o[NF:] - o[NF]


def report(tag, m):
    ph = m.predict(Xs[ho])
    pv = m.predict(VX)
    # how well the prod order is reproduced on held-out train feeds: mean per-feed Spearman-like = NDCG of grades + pair accuracy proxy
    zr = znorm(ph.astype(np.float32), oh)
    rr = -znorm(rk[ho].astype(np.float32), oh)
    corr = float(np.mean(zr * rr))
    nd_click_ho = ndcg_flat(ph.astype(np.float32), y[ho], oh).mean()
    nd_pos_ho = ndcg_flat(-pos[ho].astype(np.float32), y[ho], oh).mean()
    nv = ndcg_flat(pv.astype(np.float32), vy, val_off)
    zv = znorm(pv.astype(np.float32), val_off)
    mg = ' '.join(
        f'w={w}: {ndcg_flat(zb + w * zv, vy, val_off).mean() - b_all:+.5f}' for w in (-0.1, 0.05, 0.1, 0.2, 0.4)
    )
    print(
        f'{tag}: holdout corr(pred, prod rank) {corr:.3f} | holdout click NDCG of pred {nd_click_ho:.4f} (true -pos {nd_pos_ho:.4f}) | '
        f'VAL click NDCG of predicted prod order: all {nv.mean():.5f} late {nv[late].mean():.5f} | base {b_all:.5f} + w*z: {mg}',
        flush=True,
    )
    return pv


def cb(env):
    if (env.iteration + 1) % 100 == 0:
        report(f'it{env.iteration + 1} {time.time() - t0:.0f}s', env.model)


m = lgb.train(P, ds, rounds, callbacks=[cb])
pv = report('final', m)
os.makedirs(f'{R}/gbpos', exist_ok=True)
np.save(f'{R}/gbpos/val_zs.npy', pv.astype(np.float32))
m.save_model(f'{R}/gbpos/base.txt')
imp = sorted(zip(m.feature_importance('gain'), names), reverse=True)[:20]
print('top gain', [(nm, int(g)) for g, nm in imp])
# reference: the same features, same rows, but trained on clicks (so the comparison is on equal data)
ds2 = lgb.Dataset(Xs[tr], y[tr], group=M[:NF], feature_name=names, categorical_feature=cat_idx, free_raw_data=False)
m2 = lgb.train(P, ds2, rounds)
pv2 = m2.predict(VX)
nv2 = ndcg_flat(pv2.astype(np.float32), vy, val_off)
print(
    f'reference click model on the same rows: VAL all {nv2.mean():.5f} late {nv2[late].mean():.5f} | corr of z with prod-order model '
    f'{float(np.mean(znorm(pv2.astype(np.float32), val_off) * znorm(pv.astype(np.float32), val_off))):.3f}',
    flush=True,
)
for w in (0.25, 0.5, 1.0, 2.0):
    s = znorm(pv2.astype(np.float32), val_off) + w * znorm(pv.astype(np.float32), val_off)
    print(f'  click model + {w} * prod-order model: VAL all {ndcg_flat(s, vy, val_off).mean():.5f}', flush=True)
print('done', time.time() - t0)
