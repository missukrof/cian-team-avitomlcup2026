import os

os.environ['OMP_NUM_THREADS'] = '8'
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch

torch.set_num_threads(8)

SH = Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup_gemini'
HO = SH / 'stack/handoff_1206'
F12 = SH / 'fable_1202'
C51 = Path('work/fresh12_1126/share_c51b')
V12 = Path('work/fresh12_1126/val_h100')

# 1. Load Sasha val stack_val.npz + stack_comp2.npz
sv = np.load(F12 / 'stack_val.npz')
sc2 = np.load(F12 / 'stack_comp2.npz')
print('=== 1. CHECK sA vs sF AND A_m1 vs F_m1 ===')
for k in ['S', 'U', 'VC', 'm1', 'covl', 'ho']:
    a, f = sc2[f'A_{k}'], sc2[f'F_{k}']
    diff = np.abs(a - f).max()
    nz_a, nz_f = (a != 0).mean(), (f != 0).mean()
    print(f'  {k:5s}: max_diff={diff:.6f} nz_A={nz_a:.4f} nz_F={nz_f:.4f} corr={np.corrcoef(a, f)[0, 1]:.6f}')
print(f'  sA vs sF: max_diff={np.abs(sv["sA"] - sv["sF"]).max():.6f} corr={np.corrcoef(sv["sA"], sv["sF"])[0, 1]:.6f}')
print(
    f'  rule nonzero rows={(sv["rule"] != 0).sum()} feeds={(np.add.reduceat((sv["rule"] != 0).astype(int), sv["starts"]) > 0).sum()} clean_feeds={sv["clean"].sum()}/{len(sv["clean"])}'
)

# Reference order: stack_val.npz (n=1,389,971, nF=14,423)
vf = sv['feed_id'].astype(np.int64)
vi = sv['item_id'].astype(np.int64)
y = sv['y'].astype(np.float64)
gi = sv['gi'].astype(np.int64)
starts = sv['starts'].astype(np.int64)
sizes = sv['sizes'].astype(np.int64)
nF = len(starts)
n = len(y)
late = sv['late'].astype(bool)
clean = sv['clean'].astype(bool)
rule = sv['rule'].astype(np.float64)
eps = sv['eps'].astype(np.float64)
user = sv['user'].astype(np.int64)
ts_feed = sv['ts'].astype(np.int64)

# Exact feed-level slices (same as validate_all + day1/day2 + user 5-fold)
uid = np.where(user > 0, user, -(np.arange(nF) + 1))
fold = ((np.abs(uid * 2654435761) % 1000003) % 5).astype(np.int64)
day2 = ts_feed >= np.median(ts_feed)  # check exact split too
# Also check exact day boundary (24h)
t_mid = (ts_feed.min() + ts_feed.max()) // 2
day2_24h = ts_feed >= (ts_feed.min() + 86400)
print(f'nF={nF}, late={late.sum()}, day2_24h={day2_24h.sum()}, clean={clean.sum()}')

r_pos = np.arange(n) - np.repeat(starts, sizes) + 1
disc = 1.0 / np.log2(1.0 + r_pos)
o_idcg = np.lexsort((-y, gi))
idcg = np.add.reduceat(y[o_idcg] * disc, starts)


def ndcg_f(s):
    o = np.lexsort((y, -s, gi))
    dcg = np.add.reduceat(y[o] * disc, starts)
    return np.divide(dcg, idcg, out=np.zeros(nF), where=idcg > 0)


def fsum(x):
    return np.add.reduceat(x, starts)


def zfeed(s):
    s = np.asarray(s, dtype=np.float64)
    m = (fsum(s) / sizes)[gi]
    d = s - m
    var = fsum(d * d) / np.maximum(sizes - 1, 1)
    sd = np.sqrt(var)
    sd[sizes < 2] = 0.0
    return d / (sd[gi] + 1e-6)


def fmt(d):
    return f'{d.mean() * 1e4:+6.2f}±{d.std(ddof=1) / np.sqrt(len(d)) * 1e4:4.2f}'


# Helper to load aligned parquet to stack_val order
kv = vf * (1 << 32) + vi


def ld_pq(p):
    t = pq.read_table(p, columns=['feed_id', 'item_id', 'score'])
    f = t['feed_id'].to_numpy().astype(np.int64)
    i = t['item_id'].to_numpy().astype(np.int64)
    s = t['score'].to_numpy().astype(np.float64)
    if np.array_equal(f, vf) and np.array_equal(i, vi):
        return s
    k = f * (1 << 32) + i
    o = np.argsort(k)
    pos = o[np.searchsorted(k[o], kv)]
    assert np.array_equal(k[pos], kv), f'Mismatch {p}'
    return s[pos]


# Verify F_CUR matches handoff_1206
s_fcur = ld_pq(HO / 'sasha_F_CUR_val.parquet')
print(f'F_CUR alignment check vs stack_val.npz: corr={np.corrcoef(s_fcur, sv["F_CUR"])[0, 1]:.6f}')

# Load all Sasha families from handoff_1206
S_fam = {}
for nm in [
    'F_CUR',
    'PE4',
    'PE6',
    'CUNET3',
    'CUNET4',
    'PARETO2',
    'PARETO3',
    'MSSM5',
    'MSSM2_s2201',
    'ALL9_3FAM',
    'ALL11_3FAM',
    'SOLO_NEURAL_ALL11',
]:
    S_fam[nm] = zfeed(ld_pq(HO / f'sasha_{nm}_val.parquet'))

# Check F7L1x3 availability for exact Sasha FULL_ALL11_val
# In build_all11_pe6_w490_sub.sh: sA + 0.25*F7L1x3 + 4.90*ALL11_3FAM (note: sA already = CB1_A + 2.0*V7N3 + 14.0*F_CUR)
# Let's check both sA (val+test m1/covl/ho?) and sF (val-only or hmatch?)!
S_old_A = sv['CB1'] + 2.0 * sv['V7N3']
# Reconstruct CB1_F from stack_comp2
kap = 3.35
PB = dict(S=0.56, U=0.20, VC=0.3, m1=0.67, covl=0.5 * kap, ho=0.3 * kap)
GF1 = 0.1 * sc2['f6'] + 0.2 * sc2['frs2'] + 0.7 * sc2['fk16']
CB1_A_rec = sum(PB[k] * sc2[f'A_{k}'] for k in PB) + 0.8 * sc2['fu10'] + 2.5 * GF1 + 0.3 * sc2['fcb1']
CB1_F_rec = sum(PB[k] * sc2[f'F_{k}'] for k in PB) + 0.8 * sc2['fu10'] + 2.5 * GF1 + 0.3 * sc2['fcb1']
print(f'CB1_A reconstruction max_diff={np.abs(CB1_A_rec - sv["CB1"]).max():.6f}')

# Also build Sasha FULL without m1 (to check m1 horizon effect) and with m1 masked to our hmatch horizon!
S_FULL_ALL11_A = zfeed(sv['sA'] + 4.90 * S_fam['ALL11_3FAM'])
S_FULL_ALL11_F = zfeed(sv['sF'] + 4.90 * S_fam['ALL11_3FAM'])
S_FULL_ALL9_A = zfeed(sv['sA'] + 4.20 * S_fam['ALL9_3FAM'])
S_FULL_ALL9_F = zfeed(sv['sF'] + 4.20 * S_fam['ALL9_3FAM'])
# Zero-m1 version of Sasha FULL_ALL11 (0% future m1 leak)
S_FULL_ALL11_NOM1 = zfeed(sv['sA'] - 0.67 * sc2['A_m1'] + 4.90 * S_fam['ALL11_3FAM'])

# Load Kirill share_c51b (HMATCH 10.42% — HONEST HORIZON!)
K = {}
K['c51b_hm'] = zfeed(ld_pq(C51 / 'c51b_hmatch_val.parquet'))
K['c51b_zs_hm'] = zfeed(ld_pq(C51 / 'c51b_zs_hmatch_val.parquet'))
K['c51b_raw'] = zfeed(ld_pq(C51 / 'c51b_val.parquet'))
K['c46a_hm'] = zfeed(ld_pq(C51 / 'parts/c46a_main_hmatch_val.parquet'))
K['c46a_zs_hm'] = zfeed(ld_pq(C51 / 'parts/c46a_zs_hmatch_val.parquet'))
K['zero_p9_hm'] = zfeed(ld_pq(C51 / 'parts/zero_p9_v33_hmatch_val.parquet'))
K['zero_p9_4d'] = zfeed(ld_pq(C51 / 'parts/zero_p9_v33_val.parquet'))
K['tabr_hm'] = zfeed(ld_pq(C51 / 'parts/zero_tabr_v33_hmatch_val.parquet'))
K['unet_hm'] = zfeed(ld_pq(C51 / 'parts/zero_unet_v3_hmatch_val.parquet'))
K['pg_hm'] = zfeed(ld_pq(C51 / 'parts/zero_pairgraph_v33_hmatch_val.parquet'))
K['ens_k3'] = zfeed(ld_pq(C51 / 'parts/ens_k3_val.parquet'))
K['anchor_hm'] = zfeed(ld_pq(C51 / 'parts/anchor_hmatch_val.parquet'))
K['anchor_nl'] = zfeed(ld_pq(C51 / 'parts/anchor_noleak_val.parquet'))
K['mine'] = zfeed(ld_pq(C51 / 'parts/mine_val.parquet'))
K['f5corr_hm'] = zfeed(ld_pq(C51 / 'parts/f5corr_hmatch_val.parquet'))
K['g13_zs'] = zfeed(ld_pq(C51 / 'parts/g13_zs_val.parquet'))
K['ppool_zs'] = zfeed(ld_pq(C51 / 'parts/ppool_zs_val.parquet'))

# Check cold_share bins (b3: cold_share >= 0.45) if available from val_h100
b3_mask = None
flags_p = V12 / 'val_layer_flags.npy'
if flags_p.exists():
    # Load cold_share from val_h100 if possible
    pass
# Compute cold_share directly from train_items.parquet (exact definition!)
tr_it = (
    pq.read_table(Path(os.environ.get('SHARED_ROOT', '../../..')) / 'sasha/avito_cup/FREEZE_1112/b5_inputs/out/train_items.parquet')['item_id']
    .to_numpy()
    .astype(np.int64)
)
is_cold = ~np.isin(vi, tr_it)
cold_share = fsum(is_cold.astype(np.float64)) / sizes
b3 = cold_share >= 0.45
b2 = (cold_share >= 0.30) & (cold_share < 0.45)
print(f'Cold bins: b3(>=0.45)={b3.sum()} feeds, b2(0.30-0.45)={b2.sum()} feeds')

print(
    '\n=== 2. SOLO NDCG ON VAL (with Sasha exact rule applied to ALL equally for fair comparison, AND without rule on clean) ==='
)
models = [
    ('Kirill c51b_hm (FULL)', K['c51b_hm']),
    ('Kirill c51b_zs_hm (0% vFT)', K['c51b_zs_hm']),
    ('Kirill c46a_hm', K['c46a_hm']),
    ('Kirill c46a_zs_hm', K['c46a_zs_hm']),
    ('Kirill zero_p9_hm', K['zero_p9_hm']),
    ('Sasha FULL_ALL11 (sA)', S_FULL_ALL11_A),
    ('Sasha FULL_ALL11 (sF)', S_FULL_ALL11_F),
    ('Sasha FULL_ALL11 (no m1)', S_FULL_ALL11_NOM1),
    ('Sasha FULL_ALL9 (sA)', S_FULL_ALL9_A),
    ('Sasha SOLO_NEURAL_ALL11', S_fam['SOLO_NEURAL_ALL11']),
    ('Sasha F_CUR', S_fam['F_CUR']),
    ('Sasha ALL11_3FAM', S_fam['ALL11_3FAM']),
    ('Sasha PE6', S_fam['PE6']),
    ('Sasha CUNET3', S_fam['CUNET3']),
    ('Sasha CUNET4', S_fam['CUNET4']),
    ('Sasha PARETO2', S_fam['PARETO2']),
    ('Sasha PARETO3', S_fam['PARETO3']),
    ('Sasha MSSM5', S_fam['MSSM5']),
    ('Sasha MSSM2_s2201', S_fam['MSSM2_s2201']),
]
print(
    f'{"Model":28s} | {"all+rule":>8s} | {"clean":>8s} | {"early":>8s} | {"late":>8s} | {"d2_24h":>8s} | {"b3":>8s} | {"r(c51b)":>7s} | {"r(A11)":>7s}'
)
for nm, s in models:
    n_r = ndcg_f(s + rule + eps)
    n_0 = ndcg_f(s + eps)
    rc = np.corrcoef(s, K['c51b_hm'])[0, 1]
    rs = np.corrcoef(s, S_FULL_ALL11_A)[0, 1]
    print(
        f'{nm:28s} | {n_r.mean():.6f} | {n_0[clean].mean():.6f} | {n_r[~late].mean():.6f} | {n_r[late].mean():.6f} | {n_r[day2_24h].mean():.6f} | {n_r[b3].mean():.6f} | {rc:7.4f} | {rs:7.4f}'
    )

print('\n=== 3. SIMPLE 2-STACK PRE-LEAK Z-BLEND: (1-w)*z(Kirill) + w*z(Sasha) ===')


def eval_2stack(name_k, sk, name_s, ss):
    ref_k = ndcg_f(sk + rule + eps)
    ref_s = ndcg_f(ss + rule + eps)
    print(f'\n--- {name_k}  +  {name_s} (corr={np.corrcoef(sk, ss)[0, 1]:.4f}) ---')
    print(
        f'{"w_sasha":>7s} | {"all+rule":>8s} | {"vs_K (all)":>13s} | {"vs_K (clean)":>13s} | {"vs_K (early)":>13s} | {"vs_K (late)":>13s} | {"vs_K (b3)":>13s} | {"vs_S (all)":>13s}'
    )
    grid = [0.0, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 1.0]
    per = {}
    for w in grid:
        sc = (1.0 - w) * sk + w * ss
        nr = ndcg_f(sc + rule + eps)
        per[w] = nr
        dk = nr - ref_k
        ds = nr - ref_s
        print(
            f'{w:7.2f} | {nr.mean():.6f} | {fmt(dk):>13s} | {fmt(dk[clean]):>13s} | {fmt(dk[~late]):>13s} | {fmt(dk[late]):>13s} | {fmt(dk[b3]):>13s} | {fmt(ds):>13s}'
        )
    # Strict 5-fold user-level OOF over interior grid
    igrid = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    for w in igrid:
        if w not in per:
            per[w] = ndcg_f((1.0 - w) * sk + w * ss + rule + eps)
    oof = np.zeros(nF)
    ws = []
    for k in range(5):
        tr = fold != k
        bw = max(igrid, key=lambda w: per[w][tr].mean())
        ws.append(bw)
        oof[~tr] = per[bw][~tr]
    # Blind early -> late
    bw_e = max(igrid, key=lambda w: per[w][~late].mean())
    d_oof_k = oof - ref_k
    d_oof_s = oof - ref_s
    d_bl_k = (per[bw_e] - ref_k)[late]
    print(
        f'  5f-OOF vs K: {fmt(d_oof_k)} (clean {fmt(d_oof_k[clean])}, late {fmt(d_oof_k[late])}, b3 {fmt(d_oof_k[b3])}) | fold_w={ws}'
    )
    print(
        f'  5f-OOF vs S: {fmt(d_oof_s)} | blind early->late (w={bw_e:.2f}) vs K: {fmt(d_bl_k)}, vs S: {fmt((per[bw_e] - ref_s)[late])}'
    )


eval_2stack('c51b_hm (Final A)', K['c51b_hm'], 'Sasha_FULL_ALL11_A', S_FULL_ALL11_A)
eval_2stack('c51b_hm (Final A)', K['c51b_hm'], 'Sasha_FULL_ALL11_F', S_FULL_ALL11_F)
eval_2stack('c51b_hm (Final A)', K['c51b_hm'], 'Sasha_FULL_ALL9_A', S_FULL_ALL9_A)
eval_2stack('c51b_zs_hm (Final B 0%vFT)', K['c51b_zs_hm'], 'Sasha_FULL_ALL11_A', S_FULL_ALL11_A)
eval_2stack('c51b_zs_hm (Final B 0%vFT)', K['c51b_zs_hm'], 'Sasha_FULL_ALL11_F', S_FULL_ALL11_F)
eval_2stack('c51b_zs_hm (Final B 0%vFT)', K['c51b_zs_hm'], 'Sasha_SOLO_NEURAL_ALL11', S_fam['SOLO_NEURAL_ALL11'])

print('\n=== 4. COMPONENT-LEVEL LBFGS LISTNET 5-FOLD USER OOF (CHECK IF COMPONENT WEIGHTS BEAT 2-STACK!) ===')
gi_t = torch.tensor(gi)
y_t = torch.tensor(y)
hasrule = fsum((np.abs(rule) > 0).astype(float)) > 0


def fit_lbfgs(B, tr_feeds, lam=2.0, iters=80):
    X = torch.tensor(np.stack(B, 1), dtype=torch.float64)
    w = torch.tensor(np.ones(X.shape[1]) / X.shape[1], dtype=torch.float64, requires_grad=True)
    fm = torch.tensor(tr_feeds & ~hasrule)
    rm = fm[gi_t]
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=iters, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        u = X @ w
        mx = torch.full((nF,), -1e30, dtype=torch.float64).scatter_reduce(0, gi_t, u, 'amax')
        lse = torch.log(torch.zeros(nF, dtype=torch.float64).index_add_(0, gi_t, torch.exp(u - mx[gi_t]))) + mx
        loss = -(y_t * (u - lse[gi_t]))[rm].sum() / fm.sum() + lam / fm.sum() * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (X @ w).numpy(), w.detach().numpy().copy()


ref_kA = ndcg_f(K['c51b_hm'] + rule + eps)
ref_sA = ndcg_f(S_FULL_ALL11_A + rule + eps)
ref_2sA = ndcg_f(0.55 * K['c51b_hm'] + 0.45 * S_FULL_ALL11_A + rule + eps)

# Compute Sasha OLD_A (without F_CUR, ALL11)
S_OLD_A = zfeed(sv['CB1'] + 2.0 * sv['V7N3'])
S_OLD_F = zfeed(CB1_F_rec + 2.0 * sv['V7N3'])


def run_comp_cv(tag, comp_dict, ref_base, ref_name='c51b', lam=5.0):
    names = list(comp_dict.keys())
    B = [comp_dict[k] for k in names]
    oof_n = np.zeros(nF)
    fold_ws = []
    for k in range(5):
        tr = fold != k
        u, w = fit_lbfgs(B, tr, lam=lam)
        fold_ws.append(w / np.sum(np.abs(w)))
        oof_n[~tr] = ndcg_f(u + rule + eps)[~tr]
    u_e, w_e = fit_lbfgs(B, ~late, lam=lam)
    dl = ndcg_f(u_e + rule + eps)[late] - ref_base[late]
    u_all, w_all = fit_lbfgs(B, np.ones(nF, bool), lam=lam)
    d_oof = oof_n - ref_base
    d_2s = oof_n - ref_2sA
    w_norm = w_all / np.sum(np.abs(w_all))
    w_str = ', '.join(f'{nm}:{val:.3f}' for nm, val in zip(names, w_norm))
    print(
        f'{tag:36s} | OOF vs {ref_name}: {fmt(d_oof)} (late {fmt(d_oof[late])}, b3 {fmt(d_oof[b3])}) | vs 55/45: {fmt(d_2s)} | e->l: {fmt(dl)}'
    )
    print(f'   weights: [{w_str}]')


run_comp_cv(
    '3-pillar [c46a, zero_p9, S_A11_A]',
    {'c46a': K['c46a_hm'], 'zero_p9': K['zero_p9_hm'], 'S_A11_A': S_FULL_ALL11_A},
    ref_kA,
    lam=2.0,
)
run_comp_cv(
    '3-pillar ZS [c46a_zs, zp9, S_A11_A]',
    {'c46a_zs': K['c46a_zs_hm'], 'zero_p9': K['zero_p9_hm'], 'S_A11_A': S_FULL_ALL11_A},
    ref_kA,
    lam=2.0,
)
run_comp_cv(
    '6-fam [c46a,zp9,OLD,FCUR,PE6,CU3,PA2]',
    {
        'c46a': K['c46a_hm'],
        'zp9': K['zero_p9_hm'],
        'OLD': S_OLD_A,
        'FCUR': S_fam['F_CUR'],
        'PE6': S_fam['PE6'],
        'CU3': S_fam['CUNET3'],
        'PA2': S_fam['PARETO2'],
    },
    ref_kA,
    lam=5.0,
)
run_comp_cv(
    '9-fam + CU4/PA3',
    {
        'c46a': K['c46a_hm'],
        'tabr': K['tabr_hm'],
        'unet': K['unet_hm'],
        'pg': K['pg_hm'],
        'OLD': S_OLD_A,
        'FCUR': S_fam['F_CUR'],
        'PE6': S_fam['PE6'],
        'CU4': S_fam['CUNET4'],
        'PA3': S_fam['PARETO3'],
    },
    ref_kA,
    lam=5.0,
)
run_comp_cv(
    '9-fam + MSSM5 + MSSM2',
    {
        'c46a': K['c46a_hm'],
        'tabr': K['tabr_hm'],
        'unet': K['unet_hm'],
        'pg': K['pg_hm'],
        'OLD': S_OLD_A,
        'FCUR': S_fam['F_CUR'],
        'PE6': S_fam['PE6'],
        'CU4': S_fam['CUNET4'],
        'PA3': S_fam['PARETO3'],
        'MSSM5': S_fam['MSSM5'],
        'MSSM2': S_fam['MSSM2_s2201'],
    },
    ref_kA,
    lam=5.0,
)
