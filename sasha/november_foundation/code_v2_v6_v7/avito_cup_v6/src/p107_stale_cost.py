"""v6 22.11 p107: сколько стоит «быть в будущем» на одних и тех же лентах.
Ленты 3 000 000…3 149 999 — отложенные и для прежних сетей (v6k_*_h_*: учились на всех днях train среди первых 3,0 млн, счётчики по всему train),
и для сетей проверки «вперёд по времени» (v6l_fw_*: учились только на 06–14.09, счётчики только из прошлого). Для лент блока 17–19.09 первая сеть —
«внутри периода», вторая — «вперёд»; для лент 06–14.09 обе внутри периода (контроль: разница объёма обучения и счётчиков).
Цена сдвига во времени ≈ (разность на лентах блока) − (разность на лентах 06–14.09), ×1e-4 ± ошибка по лентам. По срезам блока: первые 30 % / поздние 70 % / покрытие.
python p107_stale_cost.py"""

import os, glob, time, numpy as np

t0 = time.time()
P = lambda *a: print(*a, flush=True)
RUNS = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
D = os.path.expanduser('./cup3/data/train')
LO = 3000000
NH = 150000
FLO = 2550000
B3 = 1789592448
cl_all = np.load(f'{D}/c_len.npy').astype(np.int64)
off_all = np.concatenate([[0], np.cumsum(cl_all)])
ts_all = np.load(f'{D}/ts.npy').astype(np.int64)
a, b = int(off_all[LO]), int(off_all[LO + NH])
nrows = b - a
fa = int(off_all[FLO])
cl = cl_all[LO : LO + NH]
off = np.concatenate([[0], np.cumsum(cl)])
fid = np.repeat(np.arange(NH), cl)
ts = ts_all[LO : LO + NH]
y = np.asarray(np.load(f'{D}/c_y.npy', mmap_mode='r')[a:b]).astype(np.float64)
X = np.load('./tmp/v6_kek/x2/train_x2_all_i8.npy', mmap_mode='r')
cov = np.asarray(X[a:b, 36]) > 0
fsum = lambda v: np.add.reduceat(v, off[:-1])
fc = fsum(cov.astype(np.float64)) / cl
ts3 = ts_all[ts_all >= B3]
q30 = np.quantile(
    ts3, 0.30
)  # граница «первые 30 %» — по всему блоку, как в p104 по своим отложенным (здесь по всем лентам блока)
fw = ts >= B3
SEG = [
    ('блок 17–19.09', fw),
    ('первые 30 %', fw & (ts < q30)),
    ('поздние 70 %', fw & (ts >= q30)),
    ('покрытие < 20 %', fw & (fc < 0.2)),
    ('покрытие >= 20 %', fw & (fc >= 0.2)),
    ('ленты 06–14.09', ~fw),
]
P('столбцы: ' + ' | '.join(nm for nm, _ in SEG))
P('лент: ' + ' | '.join(str(int(m.sum())) for _, m in SEG))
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


def zf(s):
    m = fsum(s) / cl
    v = fsum(s * s) / cl - m * m
    return (s - m[fid]) / np.sqrt(np.maximum(v, 1e-12))[fid]


lev = lambda x: ' | '.join(f'{x[m].mean():.5f}' for _, m in SEG)
dif = lambda x, r: ' | '.join(
    '{0:+6.1f}±{1:3.1f}'.format((x - r)[m].mean() * 1e4, (x - r)[m].std(ddof=1) / np.sqrt(m.sum()) * 1e4)
    for _, m in SEG
)


def old(n):
    v = np.load(f'{RUNS}/{n}/hold.npy').astype(np.float64).ravel()
    assert len(v) == nrows, (n, len(v), nrows)
    return nd(zf(v))


def new(n):
    v = np.load(f'{RUNS}/{n}/hold.npy', mmap_mode='r')
    return nd(zf(np.asarray(v[a - fa : b - fa]).astype(np.float64)))


PAIRS = [
    (
        'с X2',
        ['v6k_x2_pd045_drop00_h_s77', 'v6k_x2_pd045_drop00_h_s78'],
        sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f'{RUNS}/v6l_fw_x2_pd045_drop00_s*/hold.npy')),
    ),
    (
        'без X2',
        ['v6k_nox2_pd045_drop00_h_s79', 'v6k_nox2_pd045_drop00_h_s80'],
        sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f'{RUNS}/v6l_fw_nox2_pd045_drop00_s*/hold.npy')),
    ),
]
for lab, O, N in PAIRS:
    O = [n for n in O if os.path.exists(f'{RUNS}/{n}/hold.npy')]
    if not O or not N:
        P(f'{lab}: нет сетей ({O}, {N})')
        continue
    no = np.mean([old(n) for n in O], 0)
    nn = np.mean([new(n) for n in N], 0)
    P(f'\n{lab}: прежние сети (учились на всех днях) {O}')
    P(f'  уровень: {lev(no)}')
    P(f'{lab}: сети «вперёд» (учились на 06–14.09) {N}')
    P(f'  уровень: {lev(nn)}')
    P(f'  «вперёд» − прежние: {dif(nn, no)}')
    d = nn - no
    c = d[SEG[5][1]].mean()
    P(
        '  цена сдвига во времени (разность на блоке минус разность на лентах 06–14.09): '
        + ' | '.join(
            '{0:+6.1f}±{1:3.1f}'.format(
                (d[m].mean() - c) * 1e4,
                np.hypot(d[m].std(ddof=1) / np.sqrt(m.sum()), d[SEG[5][1]].std(ddof=1) / np.sqrt(SEG[5][1].sum()))
                * 1e4,
            )
            for _, m in SEG[:5]
        )
    )
P(f'\nP107_DONE ({time.time() - t0:.0f} с)')
