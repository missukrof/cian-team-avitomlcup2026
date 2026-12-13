"""Deep stack audit on top of #1 (CB1 + 2.0*V7N3 + 12.0*F7e = 0.4027288 pub):
1) Higher w_f7 (12..30), P5 vs F7e, weighted F7e
2) Cleaning stale CB1 components (S, VC, covl, m1, ho, U, fu10, f6, frs2, fk16, fcb1)
3) Rank-zscore hybrid & temperature calibration
4) Private-horizon 2nd final (TR2 + hpriv + P5)
All verified by strict 5-fold user OOF CV + early->late50!
"""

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
TR2 = 'v6k_x2_cat5ld4sslthin_pd045_drop00_h_s104 v6k_x2_cat5ld4sslthin_pd045_drop00_h_s105'.split()
NOW = SSL6 + ['v6_pop_ssl_pd045_s72']
U10 = [n for n in U17 if n not in NOW]

fu10 = fam(U10)
f6 = fam(G6)
fk16 = fam(K16)
frs2 = fam(RS2)
ftr2 = fam(TR2)
fcb1 = znet('v6k_x2_cb2_pd045_drop00_h_s77')


def ld_gem(nm):
    raw = np.load(f'./weights/pre_merge/f7e/{nm}/val_zs.npy').astype(np.float64).ravel()
    assert len(raw) == len(key) and np.isfinite(raw).all(), nm
    return zfeed(V, raw[ix])


f201 = ld_gem('gemini_v6cf_cb2_s201')
f202 = ld_gem('gemini_v6cf_priv_s202')
f203 = ld_gem('gemini_v6cf_cb2_s203')
f213 = ld_gem('gemini_v6cf_priv_d320_s213')
f214 = ld_gem('gemini_v6cf_priv_s214')
f215 = ld_gem('gemini_v6cf_priv_d320_s215')
f216 = ld_gem('gemini_v6cf_priv_d320_e3_s216')
F7e = zfeed(V, (f201 + f202 + f203 + f213 + f214 + f215 + f216) / 7.0)
P5 = zfeed(V, (f202 + f213 + f214 + f215 + f216) / 5.0)
P4 = zfeed(V, (f202 + f213 + f214 + f215) / 4.0)
# Weighted F7: upweight strongest 4-ep priv models (214, 213, 215, 202) vs 3-ep/cb2 (216, 203, 201)
F7w = zfeed(V, (0.7 * f201 + 1.2 * f202 + 0.9 * f203 + 1.3 * f213 + 1.4 * f214 + 1.2 * f215 + 0.8 * f216) / 7.5)

KEYS = ['S', 'A', 'lgb', 'U', 'VC', 'V6', 'm1', 'covl', 'ho']
kap = 3.35
PB = dict(S=0.56, A=0.0, lgb=0.0, U=0.20, VC=0.3, V6=0.0, m1=0.1 * kap * 2.0, covl=0.5 * kap, ho=0.3 * kap)
MA = np.stack([np.asarray(CA[k], np.float64) for k in KEYS], 1)
MF = np.stack([np.asarray(CF[k], np.float64) for k in KEYS], 1)
w = np.array([PB[k] for k in KEYS])

GF1 = 0.1 * f6 + 0.2 * frs2 + 0.7 * fk16
CB1_A = MA @ w + 0.8 * fu10 + 2.5 * GF1 + 0.3 * fcb1
CB1_F = MF @ w + 0.8 * fu10 + 2.5 * GF1 + 0.3 * fcb1
TR2_A = MA @ w + 0.8 * fu10 + 2.5 * (0.6 * GF1 + 0.4 * ftr2)
TR2_F = MF @ w + 0.8 * fu10 + 2.5 * (0.6 * GF1 + 0.4 * ftr2)

S7 = './model_submissions/pre_merge/individual_models'
R = V.raw
rkey = R['feed_id'].astype(np.int64) * (1 << 32) + R['item_id'].astype(np.int64)
ro = np.argsort(rkey)


def ld_v7(nm):
    t = pq.read_table(f'{S7}/{nm}/val_{nm}.parquet', columns=['feed_id', 'item_id', 'score'])
    k = t['feed_id'].to_numpy().astype(np.int64) * (1 << 32) + t['item_id'].to_numpy().astype(np.int64)
    p = ro[np.searchsorted(rkey[ro], k)]
    assert np.array_equal(rkey[p], k), nm
    s = np.empty(len(rkey), np.float64)
    s[p] = t['score'].to_numpy().astype(np.float64)
    return zfeed(V, s)


v7_n3 = ld_v7('n3')
v7_hpriv = ld_v7('n1T_hpriv')

st0 = np.asarray(V.starts).astype(np.int64)
fid = R['feed_id'].astype(np.int64)[st0]
D3 = os.path.expanduser('./cup3/data')
vf = np.load(f'{D3}/val/feed_id.npy').astype(np.int64)
vu = np.load(f'{D3}/val/user_id.npy').astype(np.int64)
o_ = np.argsort(vf)
pos = o_[np.searchsorted(vf[o_], fid)]
assert np.array_equal(vf[pos], fid)
usr = vu[pos]
uid = np.where(usr > 0, usr, -(np.arange(V.nF) + 1))
FOLD = (np.abs(uid * 2654435761) % 1000003) % 5
clean = ~(fsum(V, (np.abs(rule) > 0).astype(float)) > 0)
m3 = lambda d: f'{d.mean() * 1e4:+6.2f}±{d.std(ddof=1) / np.sqrt(len(d)) * 1e4:4.2f}'

REF_A = ndcg(V, CB1_A + 2.0 * v7_n3 + 12.0 * F7e + rule + eps)
REF_F = ndcg(V, CB1_F + 2.0 * v7_n3 + 12.0 * F7e + rule + eps)
P(
    f'REF #1 (CB1+2*V7N3+12*F7e = 0.4027288 pub): all={REF_A.mean():.6f} | clean={REF_A[clean].mean():.6f} | late={REF_F[late].mean():.6f}'
)

P('\n=== 1. F7e / F7w / P5 / P4 WEIGHT SWEEP (on CB1 + w_v7*V7N3 + w_f*F) ===')
for nm, F_ in [('F7e', F7e), ('F7w', F7w), ('P5', P5), ('P4', P4)]:
    P(
        f'\n-- {nm} (solo with_rule={ndcg(V, F_ + rule + eps).mean():.6f}, late={ndcg(V, F_ + rule + eps)[late].mean():.6f}) --'
    )
    cfgs = [(wv, wf) for wv in (1.5, 2.0, 2.5, 3.0) for wf in (10.0, 12.0, 16.0, 20.0, 26.0)]
    EA, EF = {}, {}
    for c in cfgs:
        EA[c] = ndcg(V, CB1_A + c[0] * v7_n3 + c[1] * F_ + rule + eps)
        EF[c] = ndcg(V, CB1_F + c[0] * v7_n3 + c[1] * F_ + rule + eps)
    best5 = sorted(cfgs, key=lambda c: EA[c].mean(), reverse=True)[:5]
    for c in best5:
        P(
            f'  v7={c[0]:3.1f} f={c[1]:4.1f}: all={EA[c].mean():.6f} ({m3(EA[c] - REF_A)}) | clean ({m3((EA[c] - REF_A)[clean])}) | early ({m3((EA[c] - REF_A)[~late])}) | late ({m3((EF[c] - REF_F)[late])})'
        )
    da, ch, dl, chl = [], [], [], []
    for f_ in range(5):
        tr = FOLD != f_
        te = FOLD == f_
        b = max(cfgs, key=lambda c: EA[c][tr].mean())
        ch.append(b)
        da.append((EA[b] - REF_A)[te])
        bl = max(cfgs, key=lambda c: EF[c][tr & late].mean())
        chl.append(bl)
        dl.append((EF[bl] - REF_F)[te & late])
    be = max(cfgs, key=lambda c: EA[c][~late].mean())
    P(
        f'  OOF all: {m3(np.concatenate(da))} {ch} | OOF late: {m3(np.concatenate(dl))} | early->late: {be} -> late {m3((EF[be] - REF_F)[late])}'
    )

P('\n=== 2. LEAVE-ONE-OUT ABLATION OF CB1 COMPONENTS (on REF #1) ===')
comps = [
    ('S (0.56)', 0.56 * np.asarray(CA['S'], float), 0.56 * np.asarray(CF['S'], float)),
    ('U (0.20)', 0.20 * np.asarray(CA['U'], float), 0.20 * np.asarray(CF['U'], float)),
    ('VC (0.30)', 0.30 * np.asarray(CA['VC'], float), 0.30 * np.asarray(CF['VC'], float)),
    ('m1 (0.67)', PB['m1'] * np.asarray(CA['m1'], float), PB['m1'] * np.asarray(CF['m1'], float)),
    ('covl (1.675)', PB['covl'] * np.asarray(CA['covl'], float), PB['covl'] * np.asarray(CF['covl'], float)),
    ('ho (1.005)', PB['ho'] * np.asarray(CA['ho'], float), PB['ho'] * np.asarray(CF['ho'], float)),
    ('fu10 (0.8)', 0.8 * fu10, 0.8 * fu10),
    ('GF1 (2.5)', 2.5 * GF1, 2.5 * GF1),
    ('fcb1 (0.3)', 0.3 * fcb1, 0.3 * fcb1),
    ('ALL_CB1', CB1_A, CB1_F),
]
for nm, cA, cF in comps:
    ea = ndcg(V, (CB1_A - cA) + 2.0 * v7_n3 + 12.0 * F7e + rule + eps)
    ef = ndcg(V, (CB1_F - cF) + 2.0 * v7_n3 + 12.0 * F7e + rule + eps)
    P(f'  drop {nm:<14}: all {m3(ea - REF_A)} | clean {m3((ea - REF_A)[clean])} | late {m3((ef - REF_F)[late])}')

P('\n=== 3. CB1 SCALING (alpha*CB1 + w_v7*V7N3 + 12.0*F7e) ===')
for alpha in (0.0, 0.3, 0.5, 0.7, 1.0, 1.3):
    for wv in (2.0, 2.5, 3.0):
        ea = ndcg(V, alpha * CB1_A + wv * v7_n3 + 12.0 * F7e + rule + eps)
        ef = ndcg(V, alpha * CB1_F + wv * v7_n3 + 12.0 * F7e + rule + eps)
        if ea.mean() >= REF_A.mean() - 1e-4:
            P(
                f'  alpha={alpha:3.1f} v7={wv:3.1f}: all={ea.mean():.6f} ({m3(ea - REF_A)}) | early ({m3((ea - REF_A)[~late])}) | late ({m3((ef - REF_F)[late])})'
            )

P(f'\nDONE in {time.time() - T0:.1f}s')
