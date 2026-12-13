# Stack GBDT on VAL (folds by user, same as everywhere) over feature blocks + NN scores.
# Usage: BLOCKS=v1,X,XW,LK NN="a2:/path/val.npy:/path/test.npy,..." python gbdt_v3.py <tag> [seed]
import numpy as np, sys, time, os, json
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

E = os.environ.get
tag = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
blocks = E('BLOCKS', 'v1,X,XW,LK').split(',')
FT = './tmp/cup7/feat'
v = load('val', ['c_off', 'c_tgt', 'user_id', 'ts'], mmap=False)
off = v['c_off']
y = v['c_tgt'].astype(np.float32)
F = len(off) - 1
L = np.diff(off)
fi = feed_index(off)
t_ = load('test', ['c_off'], mmap=False)
offt = t_['c_off']
fit_ = feed_index(offt)
Xv_l, Xt_l, use = [], [], []
n1 = json.load(open(f'{FT}/v1_names.json'))
XG = ['px_before', 'px_after', 'px_dt_prev_h', 'px_dt_next_h', 't_to_end_h']
LG = ['link', 'link_dt_h', 'link_nv']
a = np.load(f'{FT}/val_v1.npy')
b = np.load(f'{FT}/test_v1.npy')
sel = [n for n in n1 if n not in XG + LG] if 'v1' in blocks else []
if 'X' in blocks:
    sel += XG
ix = [n1.index(n) for n in sel]
Xv_l.append(a[:, ix])
Xt_l.append(b[:, ix])
use += sel
if 'XW' in blocks:
    n2 = json.load(open(f'{FT}/v2_names.json'))
    s2 = [n for n in n2 if n.startswith('xb_') or n.startswith('xa_') or n == 't_from_start_h']
    ix = [n2.index(n) for n in s2]
    Xv_l.append(np.load(f'{FT}/val_v2.npy')[:, ix])
    Xt_l.append(np.load(f'{FT}/test_v2.npy')[:, ix])
    use += s2
if 'v4' in blocks:
    n4 = json.load(open(f'{FT}/v4_names.json'))
    s4 = [n for n in n4 if n != 'neglink']
    ix = [n4.index(n) for n in s4]
    Xv_l.append(np.load(f'{FT}/val_v4.npy')[:, ix])
    Xt_l.append(np.load(f'{FT}/test_v4.npy')[:, ix])
    use += s4
if 'FX' in blocks or 'FXNF' in blocks or 'FXR' in blocks:
    nfx = json.load(open(f'{FT}/fx_names.json'))
    if 'FX' in blocks:
        keep = nfx
    elif 'FXNF' in blocks:
        keep = [n for n in nfx if n not in ('fx_d5_next', 'fx_h_next')]
    else:
        keep = [n for n in nfx if n.endswith('_mean') or n.endswith('_res') or n == 'fx_n']
    ix = [nfx.index(n) for n in keep]
    Xv_l.append(np.load(f'{FT}/val_fx.npy')[:, ix])
    Xt_l.append(np.load(f'{FT}/test_fx.npy')[:, ix])
    use += keep
if 'F5T' in blocks:
    n5 = json.load(open(f'{FT}/f5t_names.json'))
    Xv_l.append(np.load(f'{FT}/val_f5t.npy'))
    Xt_l.append(np.load(f'{FT}/test_f5t.npy'))
    use += n5
if 'CR' in blocks:
    ncr = json.load(open(f'{FT}/cr_names.json'))
    Xv_l.append(np.load(f'{FT}/val_cr.npy'))
    Xt_l.append(np.load(f'{FT}/test_cr.npy'))
    use += ncr
if 'L2' in blocks:
    Xv_l.append(np.load(f'{FT}/val_link2.npy'))
    Xt_l.append(np.load(f'{FT}/test_link2.npy'))
    use += ['lk2_strength', 'lk2_n', 'lk2_gap_h']
if 'LK' in blocks:
    nl = json.load(open(f'{FT}/link_names.json'))
    Xv_l.append(np.load(f'{FT}/val_link.npy'))
    Xt_l.append(np.load(f'{FT}/test_link.npy'))
    use += nl


def feed_norm(x, fidx, nfeed):
    x = x.astype(np.float64)
    cnt = np.bincount(fidx, minlength=nfeed)
    mu = np.bincount(fidx, weights=x, minlength=nfeed) / np.maximum(cnt, 1)
    mx = np.full(nfeed, -np.inf)
    np.maximum.at(mx, fidx, x)
    order = np.lexsort((x, fidx))
    offs = np.r_[0, np.cumsum(cnt)]
    r = np.empty(len(x))
    r[order] = np.arange(len(x)) - np.repeat(offs[:-1], cnt)
    return np.stack([x, x - mu[fidx], x - mx[fidx], r / np.maximum(cnt[fidx] - 1, 1)], 1).astype(np.float32)


NN = E('NN', '')
if NN:
    for spec in NN.split(','):
        nm, pv, pt = spec.split(':')
        Xv_l.append(feed_norm(np.load(pv), fi, F))
        Xt_l.append(feed_norm(np.load(pt), fit_, len(offt) - 1))
        use += [f'{nm}', f'{nm}_dm', f'{nm}_dmax', f'{nm}_rk']
Xv = np.concatenate(Xv_l, 1)
Xt = np.concatenate(Xt_l, 1)
print('features', Xv.shape[1], flush=True)
uid = v['user_id'].astype(np.int64)
gkey = np.where(uid > 0, uid, -(np.arange(F) + 1))
_, ginv = np.unique(gkey, return_inverse=True)
fold = np.random.default_rng(12345).permutation(ginv.max() + 1)[ginv] % 5
dayi = (((v['ts'].astype(np.int64) + 3 * 3600) // 86400) != ((v['ts'].min() + 3 * 3600) // 86400)).astype(int)
params = dict(
    objective=E('OBJ', 'binary'),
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
    num_threads=int(E('NT', '14')),
    seed=seed,
    max_bin=255,
)
NR = int(E('NR', '800'))
cat_feats = [use.index('cat')] if 'cat' in use else []


def fit(trf, vaf=None, nr=NR):
    r = trf[fi]
    ds = lgb.Dataset(Xv[r], y[r], group=L[trf], categorical_feature=cat_feats, free_raw_data=False)
    vs = []
    if vaf is not None:
        rv = vaf[fi]
        vs = [lgb.Dataset(Xv[rv], y[rv], group=L[vaf], categorical_feature=cat_feats, reference=ds)]
    ev = {}
    m = lgb.train(params, ds, nr, valid_sets=vs, callbacks=[lgb.record_evaluation(ev)] if vs else [])
    return m, ev


t0 = time.time()
oof = np.zeros(len(y))
curves = []
for k in range(5):
    m, ev = fit(fold != k, fold == k)
    c = np.array(ev['valid_0']['ndcg@300'])
    curves.append(c)
    r = (fold == k)[fi]
    oof[r] = m.predict(Xv[r], num_threads=params['num_threads'])
cm = np.mean(curves, 0)
per = ndcg_feeds(oof, y, off, return_per_feed=True)
print(
    f'[{tag}] OOF NDCG {np.nanmean(per):.5f} (d1 {np.nanmean(per[dayi == 0]):.5f} d2 {np.nanmean(per[dayi == 1]):.5f}); mean-curve best it {int(cm.argmax()) + 1} {cm.max():.5f}, at NR {cm[-1]:.5f}  t={time.time() - t0:.0f}s',
    flush=True,
)
if E('TS', '1') == '1':
    m, ev = fit(dayi == 0, dayi == 1)
    c = np.array(ev['valid_0']['ndcg@300'])
    print(f'[{tag}] time split d1->d2: at NR {c[-1]:.5f} best {c.max():.5f}@{int(c.argmax()) + 1}', flush=True)
m, _ = fit(np.ones(F, bool), None)
pt = m.predict(Xt, num_threads=params['num_threads'])
od = f'./tmp/cup7/out/{tag}'
os.makedirs(od, exist_ok=True)
np.save(f'{od}/val_oof.npy', oof.astype(np.float32))
np.save(f'{od}/test.npy', pt.astype(np.float32))
np.save(f'{od}/val_per_feed.npy', per)
imp = m.feature_importance('gain')
o = np.argsort(-imp)
print('top:', [(use[i], round(float(imp[i] / imp.sum()), 3)) for i in o[:20]])
json.dump(
    dict(tag=tag, blocks=blocks, NN=NN, use=use, params=params, NR=NR, oof=float(np.nanmean(per))),
    open(f'{od}/meta.json', 'w'),
)
