"""Evaluate completed runs_v2 models (pop14 + CF24/istat) on top of #1 (0.4027288 pub)."""

import os, sys, time
import numpy as np
import pyarrow.parquet as pq

T0 = time.time()
sys.path.insert(0, './tmp/v6_kek/recheck/V4_closures')
sys.path.insert(0, './tmp/v6_kek/src')

D4 = './tmp/v6_kek/recheck/V4_closures'
src = (
    open(f'{D4}/b2_loglik.py')
    .read()
    .split('Fz, Fo, Fu, Fp = fam(')[0]
    .replace('os.path.dirname(os.path.abspath(__file__))', repr(D4))
)
exec(src)

K16 = (
    'v6k_x2_pd045_drop00_s74 v6k_x2_pd045_drop00_s75 v6k_x2_pd045_drop00_s71 '
    'v6k_x2_ssl_pd045_drop00_s74 v6k_x2_pd045_drop00_s72 v6k_x2_pd045_drop00_s73 '
    'v6k_x2_pd045_drop00_s76 v6k_x2_pd045_drop00_h_s77 v6k_x2_pd045_drop00_h_s78 '
    'v6k_x2_ssl_pd045_drop00_s75 v6k_x2_ssl_pd045_drop00_h_s81 v6k_x2_ssl_pd045_drop00_h_s82 '
    'v6k_x2_ssl_pd045_drop00_h_s83 v6k_x2_cat5_pd045_drop00_h_s84 v6k_x2_ld4_pd045_drop00_h_s84 '
    'v6k_x2_pop14_pd045_drop00_h_s92'
).split()
G6 = (
    'v6x_ssl_pd045_s74_x2g v6x_ssl_pd045_s75_x2g v6x_ssl_pd045_drop00_s74_x2g '
    'v6x_ssl_pd045_s76_x2g v6x_ssl_pd045_s73_x2g v6xg_pd045_drop00_s74_x2g'
).split()
RS2 = 'v6k_x2_cat5ld4ssl_pd045_drop00_h_s104 v6k_x2_cat5ld4ssl_pd045_drop00_h_s105'.split()
NOW = SSL6 + ['v6_pop_ssl_pd045_s72']
U10 = [n for n in U17 if n not in NOW]

fu10 = fam(U10)
f6 = fam(G6)
fk16 = fam(K16)
frs2 = fam(RS2)
fcb1 = znet('v6k_x2_cb2_pd045_drop00_h_s77')


def ld_gem(path):
    raw = np.load(path).astype(np.float64).ravel()
    assert len(raw) == len(key) and np.isfinite(raw).all(), path
    return zfeed(V, raw[ix])


SH = '.'
names7 = [
    'gemini_v6cf_cb2_s201',
    'gemini_v6cf_priv_s202',
    'gemini_v6cf_cb2_s203',
    'gemini_v6cf_priv_d320_s213',
    'gemini_v6cf_priv_s214',
    'gemini_v6cf_priv_d320_s215',
    'gemini_v6cf_priv_d320_e3_s216',
]
f7 = {nm: ld_gem(f'{SH}/runs/{nm}/val_zs.npy') for nm in names7}
F7e = zfeed(V, sum(f7.values()) / len(f7))

v2_all = ['gemini_v6cf_v2_s214_d1113', 'gemini_v6cf_v2_s213_d320_d1113', 'gemini_v6cf_v2_s215_d320_d1113']
v2 = {nm: ld_gem(f'{SH}/runs_v2/{nm}/val_zs.npy') for nm in v2_all if os.path.exists(f'{SH}/runs_v2/{nm}/val_zs.npy')}
P(f'Found {len(v2)} completed v2 models: {list(v2.keys())}')

KEYS = ['S', 'A', 'lgb', 'U', 'VC', 'V6', 'm1', 'covl', 'ho']
kap = 3.35
PB = dict(S=0.56, A=0.0, lgb=0.0, U=0.20, VC=0.3, V6=0.0, m1=0.1 * kap * 2.0, covl=0.5 * kap, ho=0.3 * kap)
MA = np.stack([np.asarray(CA[k], np.float64) for k in KEYS], 1)
MF = np.stack([np.asarray(CF[k], np.float64) for k in KEYS], 1)
w = np.array([PB[k] for k in KEYS])
GF1 = 0.1 * f6 + 0.2 * frs2 + 0.7 * fk16
CB1_A = MA @ w + 0.8 * fu10 + 2.5 * GF1 + 0.3 * fcb1
CB1_F = MF @ w + 0.8 * fu10 + 2.5 * GF1 + 0.3 * fcb1

S7 = './model_submissions/pre_merge/individual_models'
R = V.raw
rkey = R['feed_id'].astype(np.int64) * (1 << 32) + R['item_id'].astype(np.int64)
ro = np.argsort(rkey)
t = pq.read_table(f'{S7}/n3/val_n3.parquet', columns=['feed_id', 'item_id', 'score'])
k = t['feed_id'].to_numpy().astype(np.int64) * (1 << 32) + t['item_id'].to_numpy().astype(np.int64)
p = ro[np.searchsorted(rkey[ro], k)]
assert np.array_equal(rkey[p], k)
s = np.empty(len(rkey), np.float64)
s[p] = t['score'].to_numpy().astype(np.float64)
v7_n3 = zfeed(V, s)

clean = ~(fsum(V, (np.abs(rule) > 0).astype(float)) > 0)
m3 = lambda d: f'{d.mean() * 1e4:+6.2f}±{d.std(ddof=1) / np.sqrt(len(d)) * 1e4:4.2f}'

REF_A = ndcg(V, CB1_A + 2.0 * v7_n3 + 12.0 * F7e + rule + eps)
REF_F = ndcg(V, CB1_F + 2.0 * v7_n3 + 12.0 * F7e + rule + eps)
P(
    f'\nREF #1 (CB1+2*V7N3+12*F7e = 0.4027288 pub): all={REF_A.mean():.6f} | clean={REF_A[clean].mean():.6f} | late={REF_F[late].mean():.6f}'
)

for nm, z_ in v2.items():
    P(f'\n  {nm}:')
    P(
        f'    solo: no_rule={ndcg(V, z_ + eps).mean():.6f} | with_rule={ndcg(V, z_ + rule + eps).mean():.6f} | late={ndcg(V, z_ + rule + eps)[late].mean():.6f}'
    )
    P(
        f'    corr(F7e)={np.corrcoef(z_, F7e)[0, 1]:.4f} | corr(s214)={np.corrcoef(z_, f7["gemini_v6cf_priv_s214"])[0, 1]:.4f}'
    )

V2 = zfeed(V, sum(v2.values()) / len(v2))
F_plus = zfeed(V, (sum(f7.values()) + sum(v2.values())) / (len(f7) + len(v2)))
P(
    f'\n  F7e solo         : with_rule={ndcg(V, F7e + rule + eps).mean():.6f} | late={ndcg(V, F7e + rule + eps)[late].mean():.6f}'
)
P(
    f'  F7e+V2 (avg {len(f7) + len(v2)})  : with_rule={ndcg(V, F_plus + rule + eps).mean():.6f} | late={ndcg(V, F_plus + rule + eps)[late].mean():.6f}'
)

P('\n--- Stack tests vs REF #1 ---')
for label, F_ in [
    (
        'Replace s214 -> s214_v2 in F7e',
        zfeed(
            V, (sum(v for k_, v in f7.items() if k_ != 'gemini_v6cf_priv_s214') + v2['gemini_v6cf_v2_s214_d1113']) / 7.0
        ),
    ),
    ('Equal avg F7e + V2 (all 8)', F_plus),
    ('F7e + 2.0*V2 (on top of 12*F7e)', zfeed(V, 12.0 * F7e + 2.0 * V2)),
    ('F7e + 4.0*V2 (on top of 12*F7e)', zfeed(V, 12.0 * F7e + 4.0 * V2)),
    ('10*F7e + 2*V2', zfeed(V, 10.0 * F7e + 2.0 * V2)),
    ('9*F7e + 3*V2', zfeed(V, 9.0 * F7e + 3.0 * V2)),
]:
    ea = ndcg(V, CB1_A + 2.0 * v7_n3 + 12.0 * F_ + rule + eps)
    ef = ndcg(V, CB1_F + 2.0 * v7_n3 + 12.0 * F_ + rule + eps)
    P(
        f'  {label:<34}: all={ea.mean():.6f} ({m3(ea - REF_A)}) | clean ({m3((ea - REF_A)[clean])}) | early ({m3((ea - REF_A)[~late])}) | late ({m3((ef - REF_F)[late])})'
    )

P(f'\nDONE in {time.time() - T0:.1f}s')
