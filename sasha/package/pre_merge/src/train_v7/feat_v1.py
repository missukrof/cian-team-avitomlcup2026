# v1 features for val / test (per candidate row, feed CSR order as in ./tmp/cup7/data/<part>).
# Usage: python feat_v1.py <part>
import numpy as np, sys, time, os, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

part = sys.argv[1]
t0 = time.time()
d = load(part, mmap=False)
off = d['c_off']
hoff = d['h_off']
F = len(off) - 1
N = int(off[-1])
L = np.diff(off)
H = np.diff(hoff)
fi = feed_index(off)
E = emb(part)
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
tr_users = np.unique(np.load(f'{DATA}/train/user_id.npy'))
add('user_in_train', np.isin(d['user_id'], tr_users)[fi])
hour = ((d['ts'].astype(np.int64) + 3 * 3600) % 86400) / 3600.0
add('hour', hour[fi])
hfi = feed_index(hoff)
etc = np.zeros((F, 11), np.float32)
np.add.at(etc, (hfi, het), 1)
for e in range(2, 11):
    add(f'u_et{e}_share', (etc[:, e] / np.maximum(H, 1))[fi])

# ---------- item train stats
it = citem.astype(np.int64)
imp = np.load(f'{FT}/itr_imp.npy')[it]
clk = np.load(f'{FT}/itr_clk.npy')[it]
add('itr_imp', imp)
add('itr_clk', clk)
p0 = 0.025
add('itr_ctr', (clk + 20 * p0) / (imp + 20))
add('itr_pos', np.where(imp > 0, np.load(f'{FT}/itr_pos.npy')[it], np.nan))
last = np.load(f'{FT}/itr_last.npy')[it].astype(np.float64)
first = np.load(f'{FT}/itr_first.npy')[it].astype(np.float64)
tsr = d['ts'][fi].astype(np.float64)
add('itr_days_last', np.where(imp > 0, (tsr - last) / 86400, np.nan))
add('itr_days_first', np.where(imp > 0, (tsr - first) / 86400, np.nan))
add('itr_hcnt', np.load(f'{FT}/itr_hcnt.npy')[it])
add('itr_hcnt_nv', np.load(f'{FT}/itr_hcnt_nv.npy')[it])
add('cold', imp == 0)
print('item stats done', round(time.time() - t0, 1), flush=True)

# ---------- X: within-part impressions of the same item before / after (no labels)
ts_row = d['ts'][fi].astype(np.int64)
o = np.lexsort((ts_row, it))
its = it[o]
tss = ts_row[o]
newi = np.ones(N, bool)
newi[1:] = its[1:] != its[:-1]
gid = np.cumsum(newi) - 1
gstart = np.flatnonzero(newi)
gcnt = np.bincount(gid)
rank_in = np.arange(N) - gstart[gid]
# strictly before / after counts by timestamp (ties excluded)
# before = number with ts < own ts: use searchsorted within group via global key
key = its * (1 << 32) + tss
lo = np.searchsorted(key, its * (1 << 32) + tss, side='left')
hi = np.searchsorted(key, its * (1 << 32) + tss, side='right')
before = lo - gstart[gid]
after = gstart[gid] + gcnt[gid] - hi
prev_ts = np.where(before > 0, tss[np.maximum(lo - 1, 0)], -1)
next_ts = np.where(after > 0, tss[np.minimum(hi, N - 1)], -1)
X = np.zeros((N, 4), np.float32)
X[o, 0] = before
X[o, 1] = after
X[o, 2] = np.where(prev_ts >= 0, (tss - prev_ts) / 3600.0, np.nan)
X[o, 3] = np.where(next_ts >= 0, (next_ts - tss) / 3600.0, np.nan)
add('px_before', X[:, 0])
add('px_after', X[:, 1])
add('px_dt_prev_h', X[:, 2])
add('px_dt_next_h', X[:, 3])
tmax = int(d['ts'].max())
add('t_to_end_h', ((tmax - d['ts']) / 3600.0)[fi])
print('X done', round(time.time() - t0, 1), flush=True)

# ---------- LINK: candidate appears in history of a LATER feed of the same user (user_id>0), not in own history
uid = d['user_id']
ts = d['ts']
link = np.zeros(N, np.float32)
link_dt = np.full(N, np.nan, np.float32)
link_nv = np.zeros(N, np.float32)
ou = np.argsort(uid, kind='stable')
us = uid[ou]
bnd = np.flatnonzero(np.r_[True, us[1:] != us[:-1], True])
for g in range(len(bnd) - 1):
    fs = ou[bnd[g] : bnd[g + 1]]
    if len(fs) < 2 or us[bnd[g]] == 0:
        continue
    fs = fs[np.argsort(ts[fs], kind='stable')]
    for i, fa in enumerate(fs[:-1]):
        own = set(hitem[hoff[fa] : hoff[fa + 1]].tolist())
        a, b = off[fa], off[fa + 1]
        cand = citem[a:b]
        for fb in fs[i + 1 :]:
            if ts[fb] <= ts[fa]:
                continue
            hb_items = hitem[hoff[fb] : hoff[fb + 1]]
            hb_et = het[hoff[fb] : hoff[fb + 1]]
            mp = {}
            for x, e in zip(hb_items.tolist(), hb_et.tolist()):
                if x not in own:
                    mp[x] = max(mp.get(x, 0), e)
            for j, x in enumerate(cand.tolist()):
                if x in mp:
                    if link[a + j] == 0:
                        link_dt[a + j] = (ts[fb] - ts[fa]) / 3600.0
                    link[a + j] = 1
                    if mp[x] != 1:
                        link_nv[a + j] = 1
add('link', link)
add('link_dt_h', link_dt)
add('link_nv', link_nv)
print(
    'LINK done',
    round(time.time() - t0, 1),
    'link rows',
    int(link.sum()),
    'feeds',
    len(np.unique(fi[link > 0])),
    flush=True,
)

names = list(cols.keys())
M = np.stack([cols[k] for k in names], 1).astype(np.float32)
np.save(f'{FT}/{part}_v1.npy', M)
json.dump(names, open(f'{FT}/v1_names.json', 'w'))
print('saved', M.shape, round(time.time() - t0, 1), flush=True)
