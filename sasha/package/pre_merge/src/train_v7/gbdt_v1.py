# LightGBM lambdarank on VAL with GroupKFold by user (anon = own group) + time split (day1 -> day2).
# Usage: python gbdt_v1.py <tag> <feature-groups: base[,X][,L]> [seed]
import numpy as np, sys, time, os, json
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

E = os.environ.get
EXTRA = E('EXTRA', '')  # "name:val.npy:test.npy,..."
tag = sys.argv[1]
groups = sys.argv[2].split(',')
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
FT = './tmp/cup7/feat'
names = json.load(open(f'{FT}/v1_names.json'))
Xv = np.load(f'{FT}/val_v1.npy')
Xt = np.load(f'{FT}/test_v1.npy')
XG = ['px_before', 'px_after', 'px_dt_prev_h', 'px_dt_next_h', 't_to_end_h']
LG = ['link', 'link_dt_h', 'link_nv']
use = [n for n in names if n not in XG + LG]
if 'X' in groups:
    use += XG
if 'L' in groups:
    use += LG
ix = [names.index(n) for n in use]
Xv = Xv[:, ix]
Xt = Xt[:, ix]
if EXTRA:
    ev_, et_ = [], []
    for spec in EXTRA.split(','):
        nm, pv, pt_ = spec.split(':')
        ev_.append(np.load(pv).astype(np.float32))
        et_.append(np.load(pt_).astype(np.float32))
        use.append(nm)
    Xv = np.concatenate([Xv, np.stack(ev_, 1)], 1)
    Xt = np.concatenate([Xt, np.stack(et_, 1)], 1)
v = load('val', ['c_off', 'c_tgt', 'user_id', 'ts', 'feed_id'], mmap=False)
off = v['c_off']
y = v['c_tgt'].astype(np.float32)
F = len(off) - 1
L = np.diff(off)
fi = feed_index(off)
# folds by user
uid = v['user_id'].astype(np.int64)
gkey = np.where(uid > 0, uid, -(np.arange(F) + 1))
_, ginv = np.unique(gkey, return_inverse=True)
rng = np.random.default_rng(12345)
perm_g = rng.permutation(ginv.max() + 1)
fold = perm_g[ginv] % 5
day = (v['ts'].astype(np.int64) + 3 * 3600) // 86400
d0 = day.min()
dayi = (day != d0).astype(int)
E = os.environ.get
params = dict(
    objective=E('OBJ', 'lambdarank'),
    lambdarank_truncation_level=300,
    metric='ndcg',
    eval_at=[300],
    learning_rate=float(E('LR', '0.02')),
    num_leaves=int(E('NL', '31')),
    min_data_in_leaf=int(E('MDL', '1000')),
    feature_fraction=float(E('FF', '0.5')),
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=float(E('L2', '30')),
    verbose=-1,
    num_threads=int(E('NT', '12')),
    seed=seed,
    max_bin=255,
)
cat_feats = [use.index('cat')] if 'cat' in use else []
NR = int(E('NR', '800'))


def rows_of(feeds_mask):
    return feeds_mask[fi]


def fit(tr_feeds, va_feeds=None, nround=NR):
    r = rows_of(tr_feeds)
    ds = lgb.Dataset(Xv[r], y[r], group=L[tr_feeds], categorical_feature=cat_feats, free_raw_data=False)
    vs = []
    if va_feeds is not None:
        rv = rows_of(va_feeds)
        vs = [lgb.Dataset(Xv[rv], y[rv], group=L[va_feeds], categorical_feature=cat_feats, reference=ds)]
    ev = {}
    m = lgb.train(params, ds, nround, valid_sets=vs, callbacks=[lgb.record_evaluation(ev)] if vs else [])
    return m, ev


t0 = time.time()
oof = np.zeros(len(y), np.float64)
curves = []
for k in range(5):
    trf = fold != k
    vaf = fold == k
    m, ev = fit(trf, vaf)
    curves.append(np.array(ev['valid_0']['ndcg@300']))
    oof[rows_of(vaf)] = m.predict(Xv[rows_of(vaf)], num_threads=params['num_threads'])
    print(
        'fold',
        k,
        'best it',
        int(curves[-1].argmax()) + 1,
        'best',
        round(curves[-1].max(), 5),
        'last',
        round(curves[-1][-1], 5),
        round(time.time() - t0, 1),
        flush=True,
    )
cm = np.mean(curves, 0)
best_it = int(cm.argmax()) + 1
print('mean curve best it', best_it, round(cm.max(), 5), 'at NR', round(cm[-1], 5))
per = ndcg_feeds(oof, y, off, return_per_feed=True)
print(
    f'OOF NDCG (it={NR}) all {np.nanmean(per):.5f} day1 {np.nanmean(per[dayi == 0]):.5f} day2 {np.nanmean(per[dayi == 1]):.5f}'
)
# time split: train day1 -> eval day2 (and reverse)
for a, b in [(0, 1), (1, 0)] if E('TS', '1') == '1' else []:
    m, ev = fit(dayi == a, dayi == b)
    c = np.array(ev['valid_0']['ndcg@300'])
    print(
        f'time split train d{a} -> eval d{b}: best it {int(c.argmax()) + 1} best {c.max():.5f} at NR {c[-1]:.5f}',
        flush=True,
    )
# full fit -> test
m, _ = fit(np.ones(F, bool), None, NR)
pt = m.predict(Xt, num_threads=params['num_threads'])
od = f'./tmp/cup7/out/{tag}'
os.makedirs(od, exist_ok=True)
np.save(f'{od}/val_oof.npy', oof.astype(np.float32))
np.save(f'{od}/test.npy', pt.astype(np.float32))
imp = m.feature_importance('gain')
o = np.argsort(-imp)
print('top features:', [(use[i], round(imp[i] / imp.sum(), 3)) for i in o[:25]])
json.dump(
    dict(tag=tag, groups=groups, use=use, params=params, NR=NR, oof=float(np.nanmean(per))),
    open(f'{od}/meta.json', 'w'),
)
print('done', round(time.time() - t0, 1))
