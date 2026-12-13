# GBDT trained on a TRAIN sample (feeds from 17-19.09, item stats from earlier days), applied to val/test.
# Nuisance (prod position, distance to feed end) is a feature at train time and fixed to constants at inference.
# Output: ./tmp/cup7/nn/trgbdt_<obj>/{val,test}.npy  (no val labels used -> val scores are out-of-sample)
import numpy as np, sys, os, json, time
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

obj = sys.argv[1] if len(sys.argv) > 1 else 'binary'
XF = os.environ.get('XF', '0') == '1'
FXN = os.environ.get('FXN', '0') == '1'
TAG = os.environ.get('TAG', f'trgbdt_{obj}' + ('_xf' if XF else '') + ('_fxn' if FXN else ''))
FT = './tmp/cup7/feat'
nt = json.load(open(f'{FT}/trs_v1_names.json'))
Xt_ = np.load(f'{FT}/trs_v1.npy')
nv = json.load(open(f'{FT}/v1_names.json'))
feats = [n for n in nt if n not in ('label', 'nz_pos', 'nz_end') and n in nv]
use = feats + ['nz_pos', 'nz_end']
X = Xt_[:, [nt.index(n) for n in use]]
y = Xt_[:, nt.index('label')]
S = np.load(f'{FT}/trs_feeds.npy')
tr = load('train', ['c_off'])
off = np.asarray(tr['c_off'])
L = (off[S + 1] - off[S]).astype(np.int64)
xfn = json.load(open('./tmp/cup7/xf/xf_names.json'))
if XF:
    rows = np.repeat(off[S], L) + (np.arange(L.sum()) - np.repeat(np.cumsum(L) - L, L))
    xtr = np.asarray(np.load('./tmp/cup7/xf/train_xf.npy', mmap_mode='r')[rows]).astype(np.float32)
    X = np.concatenate([X[:, : len(feats)], xtr, X[:, len(feats) :]], 1)
    use = feats + ['xf_' + n for n in xfn] + ['nz_pos', 'nz_end']
if FXN:
    rows_ = np.repeat(off[S], L) + (np.arange(L.sum()) - np.repeat(np.cumsum(L) - L, L))
    ftr = np.asarray(np.load('./tmp/cup7/fx/train_fx.npy', mmap_mode='r')[rows_]).astype(np.float32)
    k_ = len(use) - 2
    X = np.concatenate([X[:, :k_], ftr, X[:, k_:]], 1)
    use = use[:k_] + [f'fxn{i}' for i in range(13)] + use[k_:]
F = len(S)
fi = np.repeat(np.arange(F), L)
rng = np.random.default_rng(5)
hold = rng.random(F) < 0.1
params = dict(
    objective=obj,
    metric='ndcg',
    eval_at=[300],
    lambdarank_truncation_level=300,
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=500,
    feature_fraction=0.7,
    bagging_fraction=0.7,
    bagging_freq=1,
    lambda_l2=10,
    verbose=-1,
    num_threads=20,
    max_bin=255,
)
cat = [use.index('cat')]
t0 = time.time()
dtr = lgb.Dataset(X[~hold[fi]], y[~hold[fi]], group=L[~hold], categorical_feature=cat, free_raw_data=False)
dva = lgb.Dataset(X[hold[fi]], y[hold[fi]], group=L[hold], categorical_feature=cat, reference=dtr)
ev = {}
m = lgb.train(
    params, dtr, 1500, valid_sets=[dva], callbacks=[lgb.record_evaluation(ev), lgb.early_stopping(100, verbose=False)]
)
print(
    'train-holdout ndcg best',
    round(max(ev['valid_0']['ndcg@300']), 5),
    'iters',
    m.best_iteration,
    round(time.time() - t0, 1),
    flush=True,
)
od = f'./tmp/cup7/nn/{TAG}'
os.makedirs(od, exist_ok=True)
for part in ['val', 'test']:
    A = np.load(f'{FT}/{part}_v1.npy')
    parts_ = [A[:, [nv.index(n) for n in feats]]]
    if XF:
        parts_.append(np.load(f'./tmp/cup7/xf/{part}_xf.npy').astype(np.float32))
    if FXN:
        parts_.append(np.load(f'./tmp/cup7/fx/{part}_fx.npy').astype(np.float32))
    parts_.append(np.zeros((len(A), 2), np.float32))
    Z = np.concatenate(parts_, 1)
    Z[:, -2] = 20
    Z[:, -1] = 10
    p = m.predict(Z, num_iteration=m.best_iteration, num_threads=20)
    np.save(f'{od}/{part}.npy', p.astype(np.float32))
    if part == 'val':
        v = load('val', ['c_off', 'c_tgt'], mmap=False)
        print('val NDCG (train-trained GBDT):', round(ndcg_feeds(p, v['c_tgt'], v['c_off']), 5), flush=True)
imp = m.feature_importance('gain')
o = np.argsort(-imp)
print('top:', [(use[i], round(float(imp[i] / imp.sum()), 3)) for i in o[:15]])
