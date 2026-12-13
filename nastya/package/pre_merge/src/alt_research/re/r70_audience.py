import sys

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np
import polars as pl
import r66lib as L

OUT = Path(L.WORK)
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / 'r70.log'
log = lambda *a: L.say(*a, fh=LOG)
BOUNDS = (L.CUT['priv'], L.CUT['pub'])
BUCKETS = {'fresh': (0, 1, 2), 'pub': (0, 1), 'priv': (0,)}

v = L.load_store('val', hitem=True)
te = L.load_store('test', hitem=True)
S = np.unique(np.r_[v['item'], te['item']])
nS = len(S)
log(f'candidate items val + test {nS}')


acc = np.zeros((nS * 3, 128), np.float32)
cnt = np.zeros(nS * 3, np.int64)
users_v = np.unique(v['user_id'][v['user_id'] > 0])
cm_parts = []
for tag in L.TAGS:
    st = L.load_store(tag, hitem=True)
    m = L.isin_sorted(st['h_item'], S)
    hc, hi = st['h_code'][m], st['h_item'][m]
    pair = np.unique(hc.astype(np.int64) * (1 << 31) + np.searchsorted(S, hi))
    fcode, irank = pair >> 31, pair & ((1 << 31) - 1)
    b = np.digitize(st['day'][fcode], BOUNDS)
    key = irank * 3 + b
    U = L.unit(st['uemb'].astype(np.float32))
    for s0 in range(0, len(key), 3_000_000):
        k_, f_ = key[s0 : s0 + 3_000_000], fcode[s0 : s0 + 3_000_000]
        o = np.argsort(k_, kind='stable')
        k_, f_ = k_[o], f_[o]
        uk, first = np.unique(k_, return_index=True)
        acc[uk] += np.add.reduceat(U[f_], first, axis=0)
        cnt[uk] += np.diff(np.r_[first, len(k_)])

    fm = L.isin_sorted(st['user_id'], users_v)
    rows = np.flatnonzero(fm[st['code']])
    if len(rows):
        cm_parts.append(
            pl.DataFrame(
                {
                    'u': st['user_id'][st['code'][rows]],
                    'cat': st['cat'][rows],
                    'day': st['day'][st['code'][rows]].astype(np.int16),
                    'tgt': st['tgt'][rows].astype(np.int8),
                }
            )
            .group_by('u', 'cat', 'day')
            .agg(pl.len().alias('n'), pl.col('tgt').cast(pl.Int32).sum().alias('clk'))
        )
    log(f'{tag}: history pairs with a val/test candidate item {len(key)}')
    del st, U


def _segmented_prefix_query(ev_grp, ev_ts, ev_vec, q_grp, q_ts):
    """For each query (q_grp, q_ts), return count and vector sum of events with same group and ev_ts < q_ts."""
    key_dt = np.dtype([('g', np.int64), ('t', np.int64)])
    ev_keys = np.empty(len(ev_grp), dtype=key_dt)
    ev_keys['g'] = ev_grp
    ev_keys['t'] = ev_ts
    ord_e = np.argsort(ev_keys, kind='mergesort')
    ev_sorted = ev_keys[ord_e]

    q_lo = np.empty(len(q_grp), dtype=key_dt)
    q_lo['g'] = q_grp
    q_lo['t'] = np.iinfo(np.int64).min
    q_hi = np.empty(len(q_grp), dtype=key_dt)
    q_hi['g'] = q_grp
    q_hi['t'] = q_ts

    lo = np.searchsorted(ev_sorted, q_lo, side='left')
    hi = np.searchsorted(ev_sorted, q_hi, side='left')
    cnt = (hi - lo).astype(np.int64)
    if ev_vec is None:
        return None, cnt
    cs = np.zeros((len(ev_vec) + 1, ev_vec.shape[1]), dtype=np.float64)
    np.cumsum(ev_vec[ord_e].astype(np.float64), axis=0, out=cs[1:])
    return cs[hi] - cs[lo], cnt


def causal_audience_prefix(st, want_vec=True):
    ukey = np.where(st['user_id'] > 0, st['user_id'], -st['feed_id'])
    m = L.isin_sorted(st['h_item'], S)
    ev_df = pl.DataFrame(
        {
            'fc': st['h_code'][m].astype(np.int64),
            'ir': np.searchsorted(S, st['h_item'][m]).astype(np.int64),
        }
    ).unique()
    fcode = ev_df['fc'].to_numpy()
    irank = ev_df['ir'].to_numpy()
    ts_e, u_e = st['ts'][fcode], ukey[fcode]
    U_e = L.unit(st['uemb'].astype(np.float32))[fcode] if want_vec else None

    i_r = np.searchsorted(S, st['item']).astype(np.int64)
    ts_r = st['ts'][st['code']]
    u_r = ukey[st['code']]

    tot_v, tot_c = _segmented_prefix_query(irank, ts_e, U_e, i_r, ts_r)

    all_u = np.unique(np.concatenate((u_e, u_r)))
    nu = np.int64(len(all_u))
    own_ev_grp = irank * nu + np.searchsorted(all_u, u_e)
    own_q_grp = i_r * nu + np.searchsorted(all_u, u_r)
    own_v, own_c = _segmented_prefix_query(own_ev_grp, ts_e, U_e, own_q_grp, ts_r)

    out_c = tot_c - own_c
    out_v = (tot_v - own_v).astype(np.float32) if want_vec else None
    return out_v, out_c


pv_vec, pv_cnt = causal_audience_prefix(v, True)
_, pt_cnt = causal_audience_prefix(te, False)
assert (pv_cnt >= 0).all() and (pt_cnt >= 0).all()
iv = np.searchsorted(S, v['item'])
it_ = np.searchsorted(S, te['item'])
uv = L.unit(v['uemb'].astype(np.float32))[v['code']]
COS, CNT = {}, {}
for rg, bs in BUCKETS.items():
    vec = pv_vec.copy()
    c = pv_cnt.copy()
    for b in bs:
        vec += acc[iv * 3 + b]
        c += cnt[iv * 3 + b]
    COS[rg] = np.where(c > 0, np.einsum('ij,ij->i', L.unit(vec), uv), 0.0)
    CNT[rg] = c
ct = pt_cnt + cnt[it_ * 3] + cnt[it_ * 3 + 1] + cnt[it_ * 3 + 2]
tpub = te['ts'][te['code']] <= L.PUB_TS
for rg in BUCKETS:
    log(
        f'AUD {rg}: covered rows {np.mean(CNT[rg] > 0):.4f} (>= 3: {np.mean(CNT[rg] >= 3):.4f}); from the part only {np.mean(pv_cnt > 0):.4f}'
    )
log(
    f'AUD test covered: Public {np.mean(ct[tpub] > 0):.4f} Private {np.mean(ct[~tpub] > 0):.4f} (fidelity vs val fresh '
    f'{np.mean(ct[tpub] > 0) / np.mean(CNT["fresh"] > 0):.2f}x / {np.mean(ct[~tpub] > 0) / np.mean(CNT["fresh"] > 0):.2f}x)'
)


cm = pl.concat(cm_parts) if cm_parts else pl.DataFrame({'u': [], 'cat': [], 'day': [], 'n': [], 'clk': []})
vrows = pl.DataFrame({'u': v['user_id'][v['code']], 'cat': v['cat']}).with_row_index('r')
CN, CC = {}, {}
for rg, cut in L.CUT.items():
    a = cm.filter(pl.col('day') < cut).group_by('u', 'cat').agg(pl.col('n').sum(), pl.col('clk').sum())
    j = vrows.join(a, on=['u', 'cat'], how='left').sort('r')
    CN[rg] = j['n'].fill_null(0).to_numpy().astype(float)
    CC[rg] = j['clk'].fill_null(0).to_numpy().astype(float)
    sh = CN[rg] > 0
    log(
        f'CATM {rg}: rows with (user, category) shown in train {sh.mean():.4f}; CTR of rows with a past click in the category '
        f'{v["tgt"][CC[rg] > 0].mean() if (CC[rg] > 0).any() else 0:.4f} / shown, never clicked {v["tgt"][sh & (CC[rg] == 0)].mean():.4f} / rest {v["tgt"][~sh].mean():.4f}'
    )


J = L.Judge(log)
sj = J.sj
vals = {}
for rg in L.CUT:
    vals.update({f'cos_{rg}': COS[rg], f'cnt_{rg}': CNT[rg].astype(float), f'cn_{rg}': CN[rg], f'cc_{rg}': CC[rg]})
al = J.align(v['feed_id'][v['code']], v['item'], vals)
assert all(np.isfinite(x).all() for x in al.values())


def zc(x, g):
    code, n = sj.code, sj.n
    c = np.bincount(code, g, minlength=n)
    mu = np.bincount(code, x * g, minlength=n) / np.maximum(c, 1)
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2 * g, minlength=n) / np.maximum(c, 1), 0))
    return np.where((g > 0) & (c[code] > 1), (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1), 0.0)


def feed_auc(x, g):
    """mean within-feed AUC of x among the covered rows (feeds with a click and a non-click covered)"""
    code, y = sj.code, sj.t
    d = pl.DataFrame({'c': code[g > 0], 'x': x[g > 0], 'y': y[g > 0]})
    d = d.with_columns(
        pl.col('x').rank('average').over('c').alias('r'),
        pl.col('y').sum().over('c').alias('P'),
        pl.len().over('c').alias('N'),
    )
    a = (
        d.filter((pl.col('P') > 0) & (pl.col('P') < pl.col('N')))
        .group_by('c')
        .agg(
            ((pl.col('r') * pl.col('y')).sum() - pl.col('P').first() * (pl.col('P').first() + 1) / 2)
            / (pl.col('P').first() * (pl.col('N').first() - pl.col('P').first()))
        )
    )
    return float(a[:, 1].mean()) if a.height else float('nan'), a.height


for k in (1, 3):
    g = (al['cnt_fresh'] >= k).astype(float)
    au, nfd = feed_auc(al['cos_fresh'], g)
    log(
        f'AUD fresh, count >= {k}: within-feed AUC of cos among covered rows {au:.4f} ({nfd} feeds); of alt10 there {feed_auc(J.Z10["fresh"], g)[0]:.4f}'
    )
sc = {}
for k in (1, 3):
    for lam in (-0.1, 0.05, 0.1, 0.2, 0.3):
        sc[f'aud>={k}@{lam}'] = {
            rg: J.Z10[rg] + lam * zc(al[f'cos_{rg}'], (al[f'cnt_{rg}'] >= k).astype(float)) for rg in sj.RG
        }
J.run('AUD', sc, OUT / 'r70_aud.json')
sc = {}
for nm, f in (
    ('lgn', lambda rg: np.log1p(al[f'cn_{rg}'])),
    ('ctr', lambda rg: np.log((al[f'cc_{rg}'] + 0.3) / (al[f'cn_{rg}'] + 20))),
):
    for lam in (-0.1, 0.05, 0.1, 0.2):
        sc[f'catm_{nm}@{lam}'] = {rg: J.Z10[rg] + lam * zc(f(rg), (al[f'cn_{rg}'] > 0).astype(float)) for rg in sj.RG}
J.run('CATM', sc, OUT / 'r70_catm.json')
log('R70 DONE')
