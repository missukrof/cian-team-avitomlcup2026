"""v6 p1: факты о данных, на которых строятся гипотезы (CPU, kek).
A) train: как лента обрезана относительно последнего клика, доля «хвостовых» кликов, чистая кривая CTR по рангу прода;
B) дни недели и длины лент: train / val / test (public = первые 30 % по времени);
C) val: порядок кандидатов в файле — нет ли одной перестановки на длину ленты или перестановки от feed_id;
D) эмбеддинг пользователя: один на пользователя или свой на ленту.
python p1_data_facts.py"""

import os, sys, numpy as np, resource

resource.setrlimit(resource.RLIMIT_AS, (40 << 30, 40 << 30))
D = os.path.expanduser(os.environ.get('CUP3_DATA', './cup3/data'))
L = lambda p, k: np.load(f'{D}/{p}/{k}.npy', mmap_mode='r')
P = lambda *a: print(*a, flush=True)

# ---------- A. train ----------
cl = np.asarray(L('train', 'c_len')).astype(np.int64)
n = len(cl)
off = np.concatenate([[0], np.cumsum(cl)])
y = np.asarray(L('train', 'c_y')).astype(np.int8)
pos = np.asarray(L('train', 'c_pos')).astype(np.int32)
ts = np.asarray(L('train', 'ts')).astype(np.int64)
uid = np.asarray(L('train', 'user_id')).astype(np.int64)
fid = np.repeat(np.arange(n), cl)
idx = np.arange(len(y)) - off[fid]  # место в файле
srt = np.all((np.diff(pos) > 0) | (np.diff(fid) > 0))
P(
    'A. train лент',
    n,
    'кандидатов',
    len(y),
    'клики',
    int(y.sum()),
    'CTR',
    round(float(y.mean()), 4),
    '| порядок файла = порядок pos:',
    bool(srt),
)
if not srt:
    o = np.lexsort((pos, fid))
    y = y[o]
    pos = pos[o]
nclk = np.add.reduceat(y.astype(np.int64), off[:-1])
P(
    '  кликов на ленту: 0 —',
    round(float((nclk == 0).mean()), 4),
    '1 —',
    round(float((nclk == 1).mean()), 4),
    '2 —',
    round(float((nclk == 2).mean()), 4),
    '3+ —',
    round(float((nclk >= 3).mean()), 4),
    'среднее',
    round(float(nclk.mean()), 3),
)
lastc = np.full(n, -1, np.int64)
w = np.flatnonzero(y > 0)
lastc[fid[w]] = idx[w]  # возрастающий idx -> остаётся последний
k = cl - 1 - lastc
has = nclk > 0
P(
    '  кандидатов после последнего клика (k): ' + ' '.join(f'{j}:{float((k[has] == j).mean()):.3f}' for j in range(8)),
    '| >=8:',
    round(float((k[has] >= 8).mean()), 3),
    '| медиана',
    float(np.median(k[has])),
    'среднее',
    round(float(k[has].mean()), 2),
)
for lo, hi in ((1, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 10**6)):
    m = has & (cl >= lo) & (cl < hi)
    P(
        f'    длина {lo}-{hi}: лент {int(m.sum())} k=0 {float((k[m] == 0).mean()):.3f} k<=2 {float((k[m] <= 2).mean()):.3f} k<=5 {float((k[m] <= 5).mean()):.3f} медиана k {float(np.median(k[m])):.0f} кликов/ленту {float(nclk[m].mean()):.2f}'
    )
P(
    '  доля кликов, которые последние в своей ленте:',
    round(float(has.sum() / y.sum()), 4),
    '| лент с одним кликом среди лент с кликами:',
    round(float((nclk[has] == 1).mean()), 4),
)
# CTR по месту от конца ленты и по рангу от начала (чистая — без последнего клика ленты)
e = cl[fid] - 1 - idx
P(
    '  CTR по расстоянию до конца ленты: ' + ' '.join(f'{j}:{float(y[e == j].mean()):.3f}' for j in range(10)),
    '| 10-19:',
    round(float(y[(e >= 10) & (e < 20)].mean()), 4),
    '20+:',
    round(float(y[e >= 20].mean()), 4),
)
islast = idx == lastc[fid]
bk = [0, 1, 2, 3, 5, 8, 13, 20, 30, 50, 80, 130, 200, 300, 10**6]
b = np.digitize(idx, bk) - 1
P('  CTR по рангу в ленте: все клики / без последнего клика ленты (знаменатель — кандидаты до последнего клика)')
bef = idx < lastc[fid]
for j in range(len(bk) - 1):
    m = b == j
    P(
        f'    ранг {bk[j]}-{bk[j + 1] - 1}: {float(y[m].mean()):.4f} / {float(y[m & bef].mean()) if (m & bef).any() else float("nan"):.4f}  (кандидатов {int(m.sum())})'
    )
P(
    '  pos: первый в ленте = 0 у',
    round(float((pos[off[:-1]] == 0).mean()), 3),
    'лент; средний шаг pos',
    round(float((pos[off[1:] - 1] - pos[off[:-1]]).sum() / np.maximum(cl - 1, 1).sum()), 3),
)
del fid, idx, e, b, bef, islast


# ---------- B. дни ----------
def days(name):
    t = np.asarray(L(name, 'ts')).astype(np.int64)
    c = np.asarray(L(name, 'c_len')).astype(np.int64)
    d = (t + 3 * 3600) // 86400
    wd = (d + 3) % 7  # 1970-01-01 — четверг; 0 = понедельник
    return t, c, d, wd


WD = 'пн вт ср чт пт сб вс'.split()
t, c, d, wd = days('train')
P('B. train по дням (МСК): день недели, лент, средняя/медиана длины, кликов на ленту')
for dd in np.unique(d):
    m = d == dd
    P(
        f'    {dd} {WD[int(wd[m][0])]}: {int(m.sum())} {float(c[m].mean()):.1f}/{float(np.median(c[m])):.0f} {float(nclk[m].mean()):.2f}'
    )
tv, cv, dv, wv = days('val')
yv = np.asarray(L('val', 'c_y')).astype(np.int64)
offv = np.concatenate([[0], np.cumsum(cv)])
nv = np.add.reduceat(yv, offv[:-1])
P(
    '  val: кликов на ленту 0/1/2/3+',
    [round(float(x), 3) for x in ((nv == 0).mean(), (nv == 1).mean(), (nv == 2).mean(), (nv >= 3).mean())],
    'среднее',
    round(float(nv.mean()), 3),
    'CTR',
    round(float(yv.mean()), 4),
)
for dd in np.unique(dv):
    m = dv == dd
    P(
        f'    val {dd} {WD[int(wv[m][0])]}: {int(m.sum())} {float(cv[m].mean()):.1f}/{float(np.median(cv[m])):.0f} кликов/ленту {float(nv[m].mean()):.2f}'
    )
tt, ct, dt, wt = days('test')
o = np.argsort(tt, kind='stable')
pub = np.zeros(len(tt), bool)
pub[o[: int(round(0.3 * len(tt)))]] = True
P('  test: граница public по времени (МСК):', (tt[pub].max() + 3 * 3600) % 86400 / 3600, 'час дня', int(dt[pub].max()))
for dd in np.unique(dt):
    m = dt == dd
    P(
        f'    test {dd} {WD[int(wt[m][0])]}: {int(m.sum())} {float(ct[m].mean()):.1f}/{float(np.median(ct[m])):.0f} | public {int((m & pub).sum())} private {int((m & ~pub).sum())}'
    )
P(
    '  длина ленты: val',
    round(float(cv.mean()), 1),
    'public',
    round(float(ct[pub].mean()), 1),
    'private',
    round(float(ct[~pub].mean()), 1),
    '| train',
    round(float(c.mean()), 1),
)
P(
    '  train по дню недели: средняя длина / кликов на ленту:',
    {WD[j]: (round(float(c[wd == j].mean()), 1), round(float(nclk[wd == j].mean()), 2)) for j in range(7)},
)
hr = ((t + 3 * 3600) % 86400) // 3600
P('  train по часу: длина', [round(float(c[hr == h].mean())) for h in range(24)])

# ---------- C. порядок файла val ----------
fidv = np.repeat(np.arange(len(cv)), cv)
iv = np.arange(len(yv)) - offv[fidv]
rel = iv / np.maximum(cv[fidv] - 1, 1)
P(
    'C. val CTR по месту в файле: первые 5',
    [round(float(yv[iv == j].mean()), 4) for j in range(5)],
    '| последние 5',
    [round(float(yv[(cv[fidv] - 1 - iv) == j].mean()), 4) for j in range(5)],
    '| по децилям относительного места',
    [round(float(yv[(rel >= q / 10) & (rel < (q + 1) / 10 + (q == 9))].mean()), 4) for q in range(10)],
)
# одна перестановка на длину ленты: на половине лент каждой длины находим место с максимумом кликов, на другой половине меряем CTR на нём
hit = tot = 0
base = float(yv.mean())
nM = 0
for M in np.unique(cv):
    f = np.flatnonzero(cv == M)
    if len(f) < 12 or M < 5:
        continue
    Y = np.stack([yv[offv[i] : offv[i] + M] for i in f])
    a, bq = Y[::2], Y[1::2]
    j = int(a.sum(0).argmax())
    hit += int(bq[:, j].sum())
    tot += len(bq)
    nM += 1
    j = int(bq.sum(0).argmax())
    hit += int(a[:, j].sum())
    tot += len(a)
P(
    f'  перестановка на длину: CTR на «лучшем месте другой половины» {hit / max(tot, 1):.4f} при среднем {base:.4f} (длин {nM}, проверок {tot})'
)
# перестановка от feed_id (numpy новая/старая): где оказался исходно последний и исходно первый кандидат
fidn = np.asarray(L('val', 'feed_id')).astype(np.int64)
res = {}
for nm, mk in (
    ('default_rng(feed_id)', lambda s, M: np.random.default_rng(int(s)).permutation(M)),
    ('RandomState(feed_id)', lambda s, M: np.random.RandomState(int(s) % (2**32)).permutation(M)),
):
    h = np.zeros(4)
    cnt = 0
    for i in range(len(cv)):
        M = int(cv[i])
        p = mk(fidn[i], M)
        yy = yv[offv[i] : offv[i] + M]
        h += [yy[np.flatnonzero(p == M - 1)[0]], yy[np.flatnonzero(p == 0)[0]], yy[p[M - 1]], yy[p[0]]]
        cnt += 1
    res[nm] = [round(float(x), 4) for x in h / cnt]
P(
    '  перестановка от feed_id: CTR на месте [исх. последнего, исх. первого, обратная: последнего, первого]',
    res,
    'при среднем',
    round(base, 4),
)

# ---------- D. эмбеддинг пользователя ----------
ue = np.asarray(L('train', 'uemb'))
o = np.lexsort((ts, uid))
same = (uid[o][1:] == uid[o][:-1]) & (uid[o][1:] > 0)
a_, b_ = ue[o][1:][same][:300000], ue[o][:-1][same][:300000]
eq = (a_ == b_).all(1)
P(
    'D. train: соседние по времени ленты одного пользователя — пар',
    int(same.sum()),
    'эмбеддинг пользователя совпал у',
    round(float(eq.mean()), 4),
    '| пользователей',
    len(np.unique(uid)),
    'анонимных лент',
    int((uid == 0).sum()),
)
uv = np.asarray(L('val', 'user_id')).astype(np.int64)
ut = np.asarray(L('test', 'user_id')).astype(np.int64)
tru = np.unique(uid[uid > 0])
P(
    '  val: анонимных',
    round(float((uv == 0).mean()), 3),
    'лент пользователей, у которых есть ленты train:',
    round(float(np.isin(uv[uv > 0], tru).mean()), 3),
    '| test: анонимных',
    round(float((ut == 0).mean()), 3),
    'с лентами train',
    round(float(np.isin(ut[ut > 0], tru).mean()), 3),
)
P('DONE')
