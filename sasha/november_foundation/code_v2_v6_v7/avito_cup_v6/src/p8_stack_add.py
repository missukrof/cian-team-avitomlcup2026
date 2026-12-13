"""v6 p8: новая сеть cup3 как добавка к стаку. Базы: K3; K3 + 0,15·E4 (κ 1,75); K3 + 0,8·E4 (κ по sd) — два лучших сданных файла.
Для кандидата c (val_oof.npy в порядке данных cup3):
  1) одна к K3: λ·z(c)
  2) вместо E4 в лучших файлах (тот же λ)
  3) пополам с E4: λ·(z(E4)+z(c))/sd — «семейство»
  4) добавкой к K3 + 0,8·E4: + μ·z(c)
Δ ×1e-4 ± sd бутстрепа: весь val | поздняя половина вперёд. κ поправок = 1,75 · sd смеси / sd K3 (правило сессии стака).
python p8_stack_add.py имя=путь/val_oof.npy [имя=путь ...]"""

import sys, os, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6lib import *  # noqa

S = os.environ.get('SASHA_STORE', './shared/sasha')
V = load('val')
R = V.raw
C = np.load('./tmp/cup3_stkc_1117/cache/comp_val.npz')
late = V.inc50.astype(bool)
eps = R['eps']
rule = R['rule']
Z = {k: zfeed(V, R[k]) for k in ('VC', 'V6')}


def comp(nm):
    d = {'lgb': C[f'{nm}_lgb'], 'm1': C['m1'], 'covl': C['covl'], 'ho': C['ho']}
    d['A'] = np.mean([C[f'{nm}_A{i}'] for i in range(5)], 0).astype(np.float64)
    d['S'] = np.mean([C[f'{nm}_S{i}'] for i in range(18)], 0).astype(np.float64)
    d['U'] = np.mean([C[f'{nm}_U{i}'] for i in range(2)], 0).astype(np.float64)
    d.update(Z)
    return d


CA, CF = comp('all'), comp('fwd50')
COR = ('m1', 'covl', 'ho')
mixA = sum(v * CA[k] for k, v in CUR.items() if k not in COR)
mixF = sum(v * CF[k] for k, v in CUR.items() if k not in COR)
corA = sum(CUR[k] * CA[k] for k in COR)
corF = sum(CUR[k] * CF[k] for k in COR)
nr = ~(fsum(V, (np.abs(rule) > 0).astype(float)) > 0) & (V.sizes >= 8)
sd0 = fstd(V, mixA)[nr].mean()


def score(add, kap=None):
    """NDCG по лентам: весь val и поздняя вперёд; kap=None — по правилу sd"""
    k = 1.75 * fstd(V, mixA + add)[nr].mean() / sd0 if kap is None else kap
    return ndcg(V, mixA + add + k * corA + rule + eps), ndcg(V, mixF + add + k * corF + rule + eps), k


# выравнивание порядка данных cup3 -> строки кэша
cl = np.asarray(LD('val', 'c_len')).astype(np.int64)
key = np.repeat(np.asarray(LD('val', 'feed_id')).astype(np.int64), cl) * (1 << 32) + np.asarray(
    LD('val', 'c_item')
).astype(np.int64)
ko = np.argsort(key)
kc = R['feed_id'].astype(np.int64) * (1 << 32) + R['item_id'].astype(np.int64)
ix = ko[np.searchsorted(key[ko], kc)]
assert np.array_equal(key[ix], kc)


def ldz(p):
    """один файл или несколько через запятую (тогда среднее z по лентам, снова нормированное)"""
    zs = []
    for q in p.split(','):
        s = np.load(q).astype(np.float64).ravel()
        assert len(s) == len(key) and np.isfinite(s).all(), q
        zs.append(zfeed(V, s[ix]))
    return zs[0] if len(zs) == 1 else zfeed(V, np.mean(zs, 0))


E4 = ldz(f'{S}/avito_cup_v3/runs/e4c_xdec256_lsf2_auxL5_4ep_fp16/val_oof.npy')
B0 = score(0.0, 1.75)
B15 = score(0.15 * E4, 1.75)
B80 = score(0.8 * E4)


def dl(a, b):
    d1 = a[0] - b[0]
    d2 = (a[1] - b[1])[late]
    x, y_ = boot(d1), boot(d2)
    return f'{x[0] * 1e4:+5.1f}±{x[2] * 1e4:.1f} | {y_[0] * 1e4:+5.1f}±{y_[2] * 1e4:.1f}'


print(
    f'K3: весь {B0[0].mean():.6f} поздняя {B0[1][late].mean():.6f} | +0,15·E4: {dl(B15, B0)} | +0,8·E4 (κ {B80[2]:.2f}): {dl(B80, B0)}',
    flush=True,
)
for arg in sys.argv[1:]:
    nm, p = arg.split('=', 1)
    z = ldz(p)
    zk = zfeed(V, mixA + 1.75 * corA)
    print(
        f'== {nm}: одна {ndcg(V, z + eps).mean():.5f} (поздняя {ndcg(V, z + eps)[late].mean():.5f}); E4 одна {ndcg(V, E4 + eps).mean():.5f}; корр. в ленте с K3 {fcorr(V, zk, z)[nr].mean():.3f}, с E4 {fcorr(V, E4, z)[nr].mean():.3f}',
        flush=True,
    )
    print(
        '  1) одна к K3:        '
        + '   '.join(f'λ {l}: {dl(score(l * z, 1.75 if l < 0.3 else None), B0)}' for l in (0.15, 0.5, 0.8)),
        flush=True,
    )
    print(
        '  2) вместо E4:        '
        + f'λ 0,15 к K3+0,15·E4: {dl(score(0.15 * z, 1.75), B15)}   λ 0,8 к K3+0,8·E4: {dl(score(0.8 * z), B80)}',
        flush=True,
    )
    fam = zfeed(V, E4 + z)
    print(
        '  3) пополам с E4:     '
        + f'λ 0,15 к K3+0,15·E4: {dl(score(0.15 * fam, 1.75), B15)}   λ 0,8 к K3+0,8·E4: {dl(score(0.8 * fam), B80)}   λ 1,0: {dl(score(1.0 * fam), B80)}',
        flush=True,
    )
    print(
        '  4) к K3+0,8·E4 ещё:  ' + '   '.join(f'μ {m}: {dl(score(0.8 * E4 + m * z), B80)}' for m in (0.15, 0.3, 0.5)),
        flush=True,
    )
    if os.environ.get('LAMCURVE'):
        print(
            '  5) кривая λ к K3:    '
            + '   '.join(f'λ {l}: {dl(score(l * z), B0)}' for l in (0.3, 0.5, 0.8, 1.0, 1.2, 1.6, 2.0)),
            flush=True,
        )
        print(
            '     то же для E4c:    '
            + '   '.join(f'λ {l}: {dl(score(l * E4), B0)}' for l in (0.3, 0.5, 0.8, 1.0, 1.2, 1.6, 2.0)),
            flush=True,
        )
print('P8_DONE')
