"""LightGBM ranker on hand-made features (feats.py). Same protocol/outputs as the NN runs.

usage: python gbdt.py <name> [objective] [rounds] [ft_rounds]
"""

import os, sys, json, time
import numpy as np, lightgbm as lgb
from cup import load_part, ndcg_flat

GB = os.environ.get('GB', './tmp/cup2/gb')
ROOT = './tmp/cup2/data'
name = sys.argv[1]
obj = sys.argv[2] if len(sys.argv) > 2 else 'lambdarank'
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 600
ft_rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 100
out = f'./tmp/cup2/runs/{name}'
os.makedirs(out, exist_ok=True)
names = json.load(open(f'{GB}/names.json'))
cat_idx = [names.index('cat')]
P = dict(
    objective=obj,
    learning_rate=0.06,
    num_leaves=int(os.environ.get('LEAVES', '255')),
    min_data_in_leaf=300,
    feature_fraction=0.6,
    bagging_fraction=0.7,
    bagging_freq=1,
    lambda_l2=10.0,
    num_threads=24,
    verbose=-1,
    max_bin=127,
    lambdarank_truncation_level=300,
    cat_smooth=50,
    seed=1,
)
if obj == 'binary':
    P.pop('lambdarank_truncation_level')
log = open(f'{out}/log.txt', 'a')


def say(*a):
    m = f'[{time.strftime("%H:%M:%S")}] ' + ' '.join(str(x) for x in a)
    print(m, flush=True)
    log.write(m + '\n')
    log.flush()


val = load_part(ROOT, 'val')
voff = val['c_off']
vy = np.asarray(val['c_target'])
day = (val['ts'].astype(np.int64) + 3 * 3600) // 86400
early = day <= day.min() + 1
late = ~early
VX = np.load(f'{GB}/val_X.npy')
TX = np.load(f'{GB}/test_X.npy')
cflat = np.repeat(np.arange(len(early)), np.diff(voff))


def rep(tag, sc):
    nd = ndcg_flat(sc, vy, voff)
    say(f'EVAL {tag} all {nd.mean():.5f} early {nd[early].mean():.5f} late {nd[late].mean():.5f}')
    return nd


base_path = f'{out}/base.txt'
if not os.path.exists(base_path):
    X = np.load(f'{GB}/train_X.npy', mmap_mode='r')
    y = np.load(f'{GB}/train_y.npy')
    off = np.load(f'{GB}/train_off.npy')
    say('train', X.shape)
    ds = lgb.Dataset(X, y, group=np.diff(off), feature_name=names, categorical_feature=cat_idx, free_raw_data=True)
    vds = lgb.Dataset(VX, vy, group=np.diff(voff), reference=ds)

    def cb(env):
        if (env.iteration + 1) % 100 == 0:
            rep(f'base it{env.iteration + 1}', env.model.predict(VX))

    base = lgb.train(P, ds, rounds, callbacks=[cb])
    base.save_model(base_path)
    del ds, X
base = lgb.Booster(model_file=base_path)
zs = base.predict(VX)
r0 = rep('zero-shot', zs)
np.save(f'{out}/val_zs.npy', zs.astype(np.float32))
np.save(f'{out}/test_zs.npy', base.predict(TX).astype(np.float32))
imp = sorted(zip(base.feature_importance('gain'), names), reverse=True)[:25]
say('top gain', [(n, int(g)) for g, n in imp])


def ft(fmask, k):
    cm = fmask[cflat]
    ds = lgb.Dataset(VX[cm], vy[cm], group=np.diff(voff)[fmask], feature_name=names, categorical_feature=cat_idx)
    P2 = dict(P)
    P2.update(learning_rate=0.03, min_data_in_leaf=100, num_leaves=63)
    return lgb.train(P2, ds, k, init_model=base_path)


res = {}
for k in sorted({ft_rounds // 4, ft_rounds // 2, ft_rounds}):
    mA = ft(early, k)
    scA = mA.predict(VX)
    ndA = rep(f'ft-early k={k}', scA)
    res[k] = float(ndA[late].mean())
mA = ft(early, ft_rounds)
scA = mA.predict(VX)
mB = ft(late, ft_rounds)
scB = mB.predict(VX)
ndB = rep('ft-late', scB)
oof = scA.copy()
ce = early[cflat]
oof[ce] = scB[ce]
np.save(f'{out}/val_oof.npy', oof.astype(np.float32))
ndA = ndcg_flat(scA, vy, voff)
say(
    f'RESULT {name} zs_late {r0[late].mean():.5f} | FT early->late {ndA[late].mean():.5f} | FT late->early {ndB[early].mean():.5f} | by k {res}'
)
mC = ft(np.ones(len(early), bool), ft_rounds)
np.save(f'{out}/test_ft.npy', mC.predict(TX).astype(np.float32))
mC.save_model(f'{out}/final.txt')
say('DONE')
