"""Group blend with separate decoder-group weights for the two feed kinds (A = prod order, B = random order; aux_sd < 0.08 -> B).
Groups as in v2_08 (joint models / decoders). Prints NDCG by kind and day for a grid of decoder weights; honest check: weight chosen
on the early days, applied to the late days (and back). usage: python explore28.py [extra decoder runs, comma-separated]"""

import sys
import numpy as np
from cupnp import ndcg_flat
from blend import znorm

D = './tmp/cup2/data'
R = './tmp/cup2/runs'
G1 = 'N3_joint_lm4cc_aux15_e6_s51,N4_joint_lm4cc_aux15_e6_s55,N7_joint_lm4cc_aux15_e6_s59,N6_joint_lm4cc_aux30_e6_s58,N1_joint_cl6_aux15_e4,N2_joint_d384_aux15_e4,M3_joint_lm4cc_e4_aux15,M2_joint_lm4cc_e4_aux5'.split(
    ','
)
G2 = 'D1_dec256_lm4_aux15_e6,D2_dec256_lm4_aux15_e6_s72'.split(',')
G2b = G2 + 'D3_dec256_cl4_lm4cc_aux15_e6_s73,D4_dec256_lm4_aux15_e6_s74,D5_dec256_lm4_aux15_e6_s75'.split(',')
off = np.load(f'{D}/val/c_off.npy')
y = np.load(f'{D}/val/c_target.npy').astype(np.float32)
ts = np.load(f'{D}/val/ts.npy').astype(np.int64)
day = (ts + 3 * 3600) // 86400
early = day <= day.min() + 1
kb = np.load(f'{D}/val/aux_sd.npy') < 0.08
print(f'val feeds {len(ts)}, kind B {kb.mean():.3f}', flush=True)
grp = lambda g: znorm(sum(znorm(np.load(f'{R}/{r}/val_zs.npy'), off) for r in g), off)
V1 = grp(G1)
W = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
X = sys.argv[1].split(',') if len(sys.argv) > 1 else []
for nm, g2 in (('D1-D2', G2), ('D1-D5', G2b)) if not X else (('D1-D2 + extra', G2 + X), ('D1-D5 + extra', G2b + X)):
    V2 = grp(g2)
    res = {w: ndcg_flat((V1 + w * V2).astype(np.float32), y, off) for w in W}
    print(f'--- decoder group {nm}')
    for w in W:
        nd = res[w]
        print(
            f'  w {w:4.2f}: all {nd.mean():.5f} | A {nd[~kb].mean():.5f} B {nd[kb].mean():.5f} | A early {nd[~kb & early].mean():.5f} late {nd[~kb & ~early].mean():.5f} '
            f'| B early {nd[kb & early].mean():.5f} late {nd[kb & ~early].mean():.5f}',
            flush=True,
        )
    # per-kind weights: best on early -> late and best on late -> early
    for src, dst, tag in ((early, ~early, 'early->late'), (~early, early, 'late->early')):
        wa = max(W, key=lambda w: res[w][~kb & src].mean())
        wb = max(W, key=lambda w: res[w][kb & src].mean())
        nd = np.where(kb, res[wb], res[wa])
        base = res[0.5]
        print(
            f'  per-kind {tag}: wA {wa} wB {wb} -> {nd[dst].mean():.5f} vs single w 0.5 {base[dst].mean():.5f} ({nd[dst].mean() - base[dst].mean():+.5f})',
            flush=True,
        )
