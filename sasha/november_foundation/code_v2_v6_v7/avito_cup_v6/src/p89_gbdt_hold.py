"""v6 21.11 p89: сколько признаки будущих показов дают сверх сети, если их использовать бустингом, а не линейной поправкой.
На отложенных лентах train (150 тыс. лент, сеть их не видела) учим LightGBM-переранжировщик (lambdarank по лентам) на признаках:
z сети внутри ленты, место строки по сети, длина ленты, доля покрытых строк ленты и 37 столбцов X2 (30 признаков M1, corr, 6 флагов).
Кросс-проверка по лентам (5 блоков): предсказание каждой ленты — моделью, не видевшей её. Сравнение по NDCG с сетью и с «сеть + линейная поправка corr с лучшим весом»,
по покрытию лент. Если бустинг заметно выше линейной поправки и выше сети с признаками на входе — это новый компонент стака (обучать так же, применять к val / test).
python p89_gbdt_hold.py <сеть-база ...> [-- <сети для сравнения ...>]   (база — среднее z перечисленных сетей)   Память: до 60 ГБ."""

import sys, os, time, resource, numpy as np

resource.setrlimit(resource.RLIMIT_AS, (60 << 30, 60 << 30))
import lightgbm as lgb

t0 = time.time()
P = lambda *a: print(*a, f'[{time.time() - t0:.0f} с]', flush=True)
args = sys.argv[1:]
sep = args.index('--') if '--' in args else len(args)
BASE = args[:sep]
CMP = args[sep + 1 :]
RUNS = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
D = os.path.expanduser('./cup3/data/train')
LO = 3000000
NT = int(os.environ.get('NT', '32'))
NF = int(os.environ.get('FOLDS', '5'))
cl_all = np.load(f'{D}/c_len.npy').astype(np.int64)
off_all = np.concatenate([[0], np.cumsum(cl_all)])
S = {n: np.load(f'{RUNS}/{n}/hold.npy').astype(np.float64).ravel() for n in BASE + CMP}
nrows = len(S[BASE[0]])
a = int(off_all[LO])
hi = int(np.searchsorted(off_all, a + nrows))
assert off_all[hi] - a == nrows
b = a + nrows
nf = hi - LO
cl = cl_all[LO:hi]
off = np.concatenate([[0], np.cumsum(cl)])
fid = np.repeat(np.arange(nf), cl)
y = np.asarray(np.load(f'{D}/c_y.npy', mmap_mode='r')[a:b]).astype(np.float64)
X2 = np.asarray(np.load('./tmp/v6_kek/x2/train_x2_all_i8.npy', mmap_mode='r')[a:b])
cov = X2[:, 36] > 0
cz = X2[:, 30].astype(np.float64) / 25.0
fsum = lambda v: np.add.reduceat(v, off[:-1])
fc = fsum(cov.astype(np.float64)) / cl
SEG = [
    ('все', np.ones(nf, bool)),
    ('< 20 %', fc < 0.2),
    ('20–45 %', (fc >= 0.2) & (fc < 0.45)),
    ('>= 45 %', fc >= 0.45),
]


def zf(s):
    m = fsum(s) / cl
    v = fsum(s * s) / cl - m * m
    sd = np.sqrt(np.maximum(v, 1e-12))
    return (s - m[fid]) / sd[fid]


rng = np.random.default_rng(0)
tie = rng.random(nrows)
disc_cum = np.concatenate([[0], np.cumsum(1.0 / np.log2(np.arange(int(cl.max())) + 2.0))])
npos = fsum(y).astype(np.int64)
idcg = disc_cum[npos]
rank0 = np.arange(nrows) - np.repeat(off[:-1], cl)
disc = 1.0 / np.log2(rank0 + 2.0)
fkey = fid.astype(np.float64) * 256.0
tie7 = tie * 1e-7


def nd(score):
    o = np.argsort(fkey - np.clip(score, -100.0, 100.0) + tie7, kind='stable')
    dcg = np.add.reduceat(y[o] * disc, off[:-1])
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


lev = lambda x: ' | '.join(f'{x[m].mean():.5f}' for _, m in SEG)
dif = lambda x, r: ' | '.join(
    '{0:+6.1f}±{1:3.1f}'.format((x - r)[m].mean() * 1e4, (x - r)[m].std(ddof=1) / np.sqrt(m.sum()) * 1e4)
    for _, m in SEG
)
zb = zf(np.mean([zf(S[n]) for n in BASE], 0))
nb = nd(zb)
P(f'лент {nf}, строк {nrows}; база ({len(BASE)}): {" ".join(BASE)}')
P('NDCG: ' + ' | '.join(nm for nm, _ in SEG))
P(f'  база                                   {lev(nb)}')
best = None
for aw in (0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2):
    x = nd(zb + aw * cz)
    if best is None or x.mean() > best[1].mean():
        best = (aw, x)
P(f'  база + линейная поправка (a {best[0]})       {lev(best[1])};  к базе: {dif(best[1], nb)}')
for n in CMP:
    x = nd(zf(S[n]))
    P(f'  сравнение {n:<28} {lev(x)};  к базе: {dif(x, nb)}')
# признаки: место строки по базе внутри ленты (0 — первая), длина ленты, доля покрытых строк, z базы, 37 столбцов X2
o = np.argsort(fkey - zb + tie7, kind='stable')
rk = np.empty(nrows, np.float32)
rk[o] = rank0.astype(np.float32)
F = np.empty((nrows, 4 + 37), np.float32)
F[:, 0] = zb
F[:, 1] = rk
F[:, 2] = np.repeat(cl, cl)
F[:, 3] = np.repeat(fc, cl)
F[:, 4:] = X2.astype(np.float32) / 25.0
names = ['z_net', 'rank_net', 'feed_len', 'feed_cov'] + [f'x{i}' for i in range(37)]
del X2
fold = np.random.default_rng(7).integers(0, NF, nf)
rfold = np.repeat(fold, cl)
oof = np.zeros(nrows)
P(f'признаков {F.shape[1]}, блоков {NF}, потоков {NT}')
PARAMS = dict(
    objective='lambdarank',
    metric='ndcg',
    eval_at=[1000],
    lambdarank_truncation_level=int(os.environ.get('TRUNC', '40')),
    learning_rate=0.05,
    num_leaves=int(os.environ.get('LEAVES', '63')),
    min_data_in_leaf=300,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10.0,
    num_threads=NT,
    verbose=-1,
    max_bin=255,
    seed=11,
)
ROUNDS = int(os.environ.get('ROUNDS', '400'))
imp = np.zeros(F.shape[1])
for k in range(NF):
    tr = rfold != k
    te = ~tr
    ftr = fold != k
    dtr = lgb.Dataset(F[tr], label=y[tr], group=cl[ftr], feature_name=names, free_raw_data=True)
    dte = lgb.Dataset(F[te], label=y[te], group=cl[~ftr], reference=dtr)
    m = lgb.train(
        PARAMS,
        dtr,
        num_boost_round=ROUNDS,
        valid_sets=[dte],
        callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)],
    )
    oof[te] = m.predict(F[te], num_iteration=m.best_iteration)
    imp += m.feature_importance('gain')
    P(f'  блок {k}: деревьев {m.best_iteration}, ndcg блока {m.best_score["valid_0"]["ndcg@1000"]:.5f}')
    del dtr, dte
ng = nd(zf(oof))
P(f'  бустинг (вне блока)                    {lev(ng)}')
P(f'    к базе:                    {dif(ng, nb)}')
P(f'    к базе + линейная поправка: {dif(ng, best[1])}')
for n in CMP:
    P(f'    к {n}: {dif(ng, nd(zf(S[n])))}')
for w in (0.3, 0.5, 0.7):
    x = nd(zf(w * zf(oof) + (1 - w) * zb))
    P(f'  смесь {w} · бустинг + {1 - w:.1f} · база: {lev(x)};  к базе + линейная поправка: {dif(x, best[1])}')
j = np.argsort(-imp)[:12]
P('важность (доля выигрыша): ' + ', '.join(f'{names[i]} {imp[i] / imp.sum():.3f}' for i in j))
np.save(os.environ.get('OOF', './tmp/v6_kek/x2/p89_oof.npy'), oof.astype(np.float32))
P('P89_DONE')
