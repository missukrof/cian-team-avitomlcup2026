# v1 features for val / test (per candidate row, feed CSR order as in ./tmp/cup7/data/<part>).
# Usage: python feat_v1.py <part>
import numpy as np, sys, time, os, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

part = 'train'
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 150000
CUT_DAY = '2026-09-17'  # sample feeds with ts >= cut (MSK), item stats from rows with ts < cut
t0 = time.time()
import datetime

cut = int(datetime.datetime(2026, 9, 17, tzinfo=datetime.timezone(datetime.timedelta(hours=3))).timestamp())
full = load('train')
tsf = np.asarray(full['ts'])
offf = np.asarray(full['c_off'])
hofff = np.asarray(full['h_off'])
cand_feeds = np.flatnonzero(tsf >= cut)
S = np.sort(np.random.default_rng(77).choice(cand_feeds, min(NS, len(cand_feeds)), replace=False))


def sub_csr(off_full, S):
    lens = off_full[S + 1] - off_full[S]
    new = np.zeros(len(S) + 1, np.int64)
    np.cumsum(lens, out=new[1:])
    idx = np.repeat(off_full[S] - new[:-1], lens) + np.arange(new[-1])
    return new, idx


c_new, cidx = sub_csr(offf, S)
h_new, hidx = sub_csr(hofff, S)
d = {'c_off': c_new, 'h_off': h_new}
for k in ['feed_id', 'ts', 'user_id']:
    d[k] = np.asarray(full[k])[S]
d['uemb'] = np.asarray(full['uemb'][S])
for k in ['c_item', 'c_eidx', 'c_cat', 'c_f', 'c_tgt', 'c_pos']:
    d[k] = np.asarray(full[k][cidx])
for k in ['h_item', 'h_eidx', 'h_cat', 'h_et', 'h_es']:
    d[k] = np.asarray(full[k][hidx])
np.save('./tmp/cup7/feat/trs_feeds.npy', S)
print('train sample feeds', len(S), 'rows', int(c_new[-1]), round(time.time() - t0, 1), flush=True)
off = d['c_off']
hoff = d['h_off']
F = len(off) - 1
N = int(off[-1])
L = np.diff(off)
H = np.diff(hoff)
fi = feed_index(off)
E = emb('train')
FT = './tmp/cup7/feat'
cols = {}


def add(name, arr):
    cols[name] = np.asarray(arr, dtype=np.float32)


# ---------- raw
cf = d['c_f']
for j in range(5):
    add(f'f{j + 1}', cf[:, j])
add('cat', d['c_cat'])


# ---------- within-feed
# rank pct within feed (average ties), deviation from feed mean
def feed_rank_pct(x):
    order = np.lexsort((x, fi))
    r = np.empty(N, np.float64)
    r[order] = np.arange(N) - np.repeat(off[:-1], L)
    # average ties: approximate by mean rank of equal values via sorting key
    xs = x[order]
    fs = fi[order]
    newgrp = np.ones(N, bool)
    newgrp[1:] = (xs[1:] != xs[:-1]) | (fs[1:] != fs[:-1])
    gid = np.cumsum(newgrp) - 1
    rs = r[order]
    gm = np.bincount(gid, weights=rs) / np.bincount(gid)
    out = np.empty(N)
    out[order] = gm[gid]
    return out / np.maximum(L[fi] - 1, 1)


for j in range(5):
    x = cf[:, j].astype(np.float64)
    add(f'f{j + 1}_rk', feed_rank_pct(x))
    mu = np.bincount(fi, weights=x, minlength=F) / L
    add(f'f{j + 1}_dm', x - mu[fi])
add('L', L[fi])
cc = d['c_cat'].astype(np.int64)
cat_cnt = np.zeros((F, 54), np.int32)
np.add.at(cat_cnt, (fi, cc), 1)
add('cat_feed_share', cat_cnt[fi, cc] / L[fi])
add('n_cat_feed', (cat_cnt > 0).sum(1)[fi])
print('raw/within done', round(time.time() - t0, 1), flush=True)

# ---------- embeddings
ce = d['c_eidx']
he = d['h_eidx']
ue = d['uemb'].astype(np.float32)
uen = ue / (np.linalg.norm(ue, axis=1, keepdims=True) + 1e-6)
het = d['h_et'].astype(np.int64)
hcat = d['h_cat'].astype(np.int64)
hitem = d['h_item']
citem = d['c_item']


def nrm_rows(idx):
    x = np.asarray(E[np.maximum(idx, 0)]).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    x[idx < 0] = 0
    return x


names_e = (
    [
        'ui_cos',
        'h_max',
        'h_mean',
        'h_top5',
        'h_l10mean',
        'h_l10max',
        'h_last1',
        'h_argmax_rel',
        'hc_cnt',
        'hc_share',
        'hc_first',
        'hc_cnt10',
        'hc_cnt_nv',
        'hx_cnt',
        'hx_cnt_nv',
    ]
    + [f'h_max_et{e}' for e in range(1, 11)]
    + [f'hc_cnt_et{e}' for e in range(2, 11)]
)
EM = np.full((N, len(names_e)), np.nan, np.float32)
for f in range(F):
    a, b = off[f], off[f + 1]
    ha, hb = hoff[f], hoff[f + 1]
    C = nrm_rows(ce[a:b])
    out = EM[a:b]
    out[:, 0] = C @ uen[f]
    h = hb - ha
    ccat = cc[a:b]
    if h > 0:
        Hm = nrm_rows(he[ha:hb])
        S = C @ Hm.T  # (m, h)
        out[:, 1] = S.max(1)
        out[:, 2] = S.mean(1)
        k = min(5, h)
        out[:, 3] = np.partition(S, h - k, axis=1)[:, h - k :].mean(1)
        out[:, 4] = S[:, :10].mean(1)
        out[:, 5] = S[:, :10].max(1)
        out[:, 6] = S[:, 0]
        out[:, 7] = S.argmax(1) / h
        hc = hcat[ha:hb]
        et = het[ha:hb]
        same = ccat[:, None] == hc[None, :]
        out[:, 8] = same.sum(1)
        out[:, 9] = out[:, 8] / h
        anyc = same.any(1)
        out[:, 10] = np.where(anyc, same.argmax(1), 256)
        out[:, 11] = same[:, :10].sum(1)
        nv = et != 1
        out[:, 12] = (same & nv[None, :]).sum(1)
        hit = hitem[ha:hb]
        sx = citem[a:b][:, None] == hit[None, :]
        out[:, 13] = sx.sum(1)
        out[:, 14] = (sx & nv[None, :]).sum(1)
        for e in range(1, 11):
            m = et == e
            if m.any():
                out[:, 14 + e] = S[:, m].max(1)
        for e in range(2, 11):
            m = et == e
            out[:, 23 + e] = (same & m[None, :]).sum(1)
    else:
        out[:, 8] = 0
        out[:, 9] = 0
        out[:, 10] = 256
        out[:, 11] = 0
        out[:, 12] = 0
        out[:, 13] = 0
        out[:, 14] = 0
        out[:, 25:] = 0
    if f % 5000 == 0:
        print('emb', f, F, round(time.time() - t0, 1), flush=True)
for i, nm in enumerate(names_e):
    cols[nm] = EM[:, i]
# within-feed ranks of key sims
add('ui_cos_rk', feed_rank_pct(cols['ui_cos'].astype(np.float64)))
add('h_l10mean_rk', feed_rank_pct(np.nan_to_num(cols['h_l10mean'], nan=-9).astype(np.float64)))
add('h_max_rk', feed_rank_pct(np.nan_to_num(cols['h_max'], nan=-9).astype(np.float64)))
print('emb done', round(time.time() - t0, 1), flush=True)

# ---------- feed-level
add('H', H[fi])
add('anon', (d['user_id'] == 0)[fi])
tr_users = np.unique(np.asarray(full['user_id'])[tsf < cut])
add('user_in_train', np.isin(d['user_id'], tr_users)[fi])
hour = ((d['ts'].astype(np.int64) + 3 * 3600) % 86400) / 3600.0
add('hour', hour[fi])
hfi = feed_index(hoff)
etc = np.zeros((F, 11), np.float32)
np.add.at(etc, (hfi, het), 1)
for e in range(2, 11):
    add(f'u_et{e}_share', (etc[:, e] / np.maximum(H, 1))[fi])

# ---------- item train stats (rows with ts < cut only)
ts_rows_full = np.repeat(tsf, np.diff(offf))
before = ts_rows_full < cut
itf = np.asarray(full['c_item'])[before].astype(np.int64)
tgf = np.asarray(full['c_tgt'])[before].astype(np.float64)
NI = int(max(itf.max(), d['c_item'].max())) + 2
imp_t = np.bincount(itf, minlength=NI).astype(np.float32)
clk_t = np.bincount(itf, weights=tgf, minlength=NI).astype(np.float32)
pos_t = np.bincount(itf, weights=np.asarray(full['c_pos'])[before].astype(np.float64), minlength=NI) / np.maximum(
    imp_t, 1
)
last_t = np.full(NI, -1, np.int64)
np.maximum.at(last_t, itf, ts_rows_full[before])
first_t = np.full(NI, 2**31 - 1, np.int64)
np.minimum.at(first_t, itf, ts_rows_full[before])
hbef = np.repeat(tsf < cut, np.diff(hofff))
hi_full = np.asarray(full['h_item'])[hbef].astype(np.int64)
het_full = np.asarray(full['h_et'])[hbef]
hcnt_t = np.bincount(hi_full, minlength=NI).astype(np.float32)
hcnt2_t = np.bincount(hi_full[het_full != 1], minlength=NI).astype(np.float32)
del itf, tgf, ts_rows_full, before, hi_full, het_full, hbef
it = citem.astype(np.int64)
imp = imp_t[it]
clk = clk_t[it]
add('itr_imp', imp)
add('itr_clk', clk)
p0 = 0.025
add('itr_ctr', (clk + 20 * p0) / (imp + 20))
add('itr_pos', np.where(imp > 0, pos_t[it], np.nan))
last = last_t[it].astype(np.float64)
first = first_t[it].astype(np.float64)
tsr = d['ts'][fi].astype(np.float64)
add('itr_days_last', np.where(imp > 0, (tsr - last) / 86400, np.nan))
add('itr_days_first', np.where(imp > 0, (tsr - first) / 86400, np.nan))
add('itr_hcnt', hcnt_t[it])
add('itr_hcnt_nv', hcnt2_t[it])
add('cold', imp == 0)
print('item stats done', round(time.time() - t0, 1), flush=True)

# nuisance for the train sample
pos_ = d['c_pos'].astype(np.int64)
order = np.lexsort((pos_, fi))
rk = np.empty(N, np.int64)
rk[order] = np.arange(N) - np.repeat(off[:-1], L)
add('nz_pos', pos_)
add('nz_end', (L[fi] - 1 - rk))
add('label', d['c_tgt'])
names = list(cols.keys())
M = np.stack([cols[k] for k in names], 1).astype(np.float32)
np.save(f'{FT}/trs_v1.npy', M)
json.dump(names, open(f'{FT}/trs_v1_names.json', 'w'))
print('saved', M.shape, round(time.time() - t0, 1), flush=True)
