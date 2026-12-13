"""v6 22.11 p118: способ сложения сетей в группу. Сейчас группа = среднее по сетям z-оценок внутри ленты (fam_test.py). Отложенные ленты train 3,0–3,15 млн.
Сравниваются на одной и той же группе честных сетей с X2: среднее сырых выходов; среднее рангов; среднее z (опора); медиана и усечённое среднее z;
среднее вероятностей softmax(z / τ) внутри ленты (арифметическое и геометрическое = среднее z при любой τ); среднее z с весами по качеству сети;
среднее «заострённых» z (знак · |z|^p). Разности — к среднему z, ×1e-4 ± ошибка (парная, по лентам).
Столбцы: все | поздние 70 % | последняя треть | ранние 30 % | покрытие < 20 %.
python p118_blend_how.py"""

import sys, os, glob, re, time, itertools, numpy as np

t0 = time.time()
P = lambda *a: print(*a, flush=True)
RUNS = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
D = os.path.expanduser('./cup3/data/train')
LO = 3000000
cl_all = np.load(f'{D}/c_len.npy').astype(np.int64)
off_all = np.concatenate([[0], np.cumsum(cl_all)])
ts_all = np.load(f'{D}/ts.npy').astype(np.int64)
a = int(off_all[LO])
hi = LO + 150000
b = int(off_all[hi])
nrows = b - a
nf = hi - LO
cl = cl_all[LO:hi]
off = np.concatenate([[0], np.cumsum(cl)])
fid = np.repeat(np.arange(nf), cl)
ts = ts_all[LO:hi]
y = np.asarray(np.load(f'{D}/c_y.npy', mmap_mode='r')[a:b]).astype(np.float64)
X = np.load('./tmp/v6_kek/x2/train_x2_all_i8.npy', mmap_mode='r')
cov = np.asarray(X[a:b, 36]) > 0
fsum = lambda v: np.add.reduceat(v, off[:-1])
fc = fsum(cov.astype(np.float64)) / cl
day_all = (ts_all + 3 * 3600) // 86400
d0 = int(day_all.min())
day = (ts + 3 * 3600) // 86400 - d0
bstart = np.where(day <= 3, 0, np.where(day <= 8, 4, 11))
blen = np.where(day <= 3, 4, np.where(day <= 8, 5, 3))
pos = ((ts + 3 * 3600) - (d0 + bstart) * 86400) / (blen * 86400.0)
SEG = [
    ('все', np.ones(nf, bool)),
    ('поздние 70 %', pos >= 0.30),
    ('последняя треть', pos >= 0.65),
    ('ранние 30 %', pos < 0.30),
    ('покрытие < 20 %', fc < 0.2),
]


def zf(s):
    m = fsum(s) / cl
    v = fsum(s * s) / cl - m * m
    sd = np.sqrt(np.maximum(v, 1e-12))
    return (s - m[fid]) / sd[fid]


rng = np.random.default_rng(0)
tie7 = rng.random(nrows) * 1e-7
disc_cum = np.concatenate([[0], np.cumsum(1.0 / np.log2(np.arange(int(cl.max())) + 2.0))])
npos = fsum(y).astype(np.int64)
idcg = disc_cum[npos]
rank0 = np.arange(nrows) - np.repeat(off[:-1], cl)
disc = 1.0 / np.log2(rank0 + 2.0)
fkey = fid.astype(np.float64) * 256.0


def nd(score):
    o = np.argsort(fkey - np.clip(score, -100.0, 100.0) + tie7, kind='stable')
    dcg = np.add.reduceat(y[o] * disc, off[:-1])
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


lev = lambda x: ' | '.join(f'{x[m].mean():.5f}' for _, m in SEG)
dif = lambda x, r: ' | '.join(
    '{0:+6.1f}±{1:3.1f}'.format((x - r)[m].mean() * 1e4, (x - r)[m].std(ddof=1) / np.sqrt(m.sum()) * 1e4)
    for _, m in SEG
)
PAT = re.compile(r'^v6k_(x2|nox2)_(?:(.+)_)?pd045_drop00_h_s(\d+)$')
BAD = re.compile(r'pop14|d384|xd0|le3|pd03|aux')
G = []
R = {}
for f in sorted(glob.glob(f'{RUNS}/v6k_x2_*_h_s*/hold.npy')):
    n = os.path.basename(os.path.dirname(f))
    m = PAT.match(n)
    if not m or BAD.search(m.group(2) or ''):
        continue
    v = np.load(f).astype(np.float64).ravel()
    if len(v) == nrows and np.isfinite(v).all():
        G.append(n)
        R[n] = v
P('столбцы: ' + ' | '.join(nm for nm, _ in SEG))
P(f'группа ({len(G)}): ' + ' '.join(q.replace('v6k_x2_', '').replace('pd045_drop00_h_', '') for q in G))
Z = np.stack([zf(R[n]) for n in G])
RAW = np.stack([R[n] for n in G])
K_ = len(G)
ref = nd(zf(Z.mean(0)))
P(f'среднее z (опора): {lev(ref)}')


def rank01(z):  # ранг внутри ленты, 0…1 (1 — лучший)
    o = np.argsort(fkey + z * 1e-3, kind='stable')
    r = np.empty(nrows)
    r[o] = rank0
    return r / np.maximum(np.repeat(cl, cl) - 1, 1)


def smax(z, tau):
    e = np.exp(np.clip(z / tau, -30, 30))
    return e / fsum(e)[fid]


show = lambda nm, sc: P(f'  {nm:<46} {dif(nd(sc), ref)}')
show('среднее сырых выходов', RAW.mean(0))
show('среднее рангов', np.mean([rank01(z) for z in Z], 0))
show('медиана z', np.median(Z, 0))
srt = np.sort(Z, 0)
show('усечённое среднее z (без min и max)', srt[1:-1].mean(0))
show('усечённое среднее z (без двух с каждой стороны)', srt[2:-2].mean(0))
for tau in (0.5, 1.0, 2.0):
    show(f'среднее вероятностей softmax(z / {tau})', np.mean([smax(z, tau) for z in Z], 0))
for p_ in (0.7, 1.3, 1.6):
    show(f'среднее знак · |z|^{p_}', np.mean(np.sign(Z) * np.abs(Z) ** p_, 0))
q = np.array([nd(z).mean() for z in Z])
w = np.exp((q - q.mean()) / 0.0005)
w /= w.sum()
show('веса по качеству сети (exp(ΔNDCG / 5e-4))', (w[:, None] * Z).sum(0))
show('среднее z, обрезанных на ± 2,5', np.clip(Z, -2.5, 2.5).mean(0))
show('среднее z + 0,3 · минимум z по сетям', Z.mean(0) + 0.3 * Z.min(0))
show('среднее z + 0,3 · максимум z по сетям', Z.mean(0) + 0.3 * Z.max(0))
sdz = Z.std(0)
show('среднее z − 0,5 · разброс между сетями', Z.mean(0) - 0.5 * sdz)
show('среднее z + 0,5 · разброс между сетями', Z.mean(0) + 0.5 * sdz)
P(f'P118_DONE ({time.time() - t0:.0f} с)')
