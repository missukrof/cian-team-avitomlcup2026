"""v6 p20: насколько межленточные признаки связаны с кликом в train и в val (внутри ленты). Если в train связь заметно сильнее —
сеть учится опираться на «свежую» статистику, которой на val/test нет.
python p20_train_vs_val_corr.py <папка счётчиков товара> <папка счётчиков по группам>"""

import os, sys, numpy as np

sys.path.insert(0, './tmp/v6_kek/cup3src')
from lib import load

POP, CLU = sys.argv[1], sys.argv[2]
NF = 800000
d = load('train', ['c_len', 'c_y', 'c_pos', 'ts'])
cl = np.asarray(d['c_len'][:NF]).astype(np.int64)
m = int(cl.sum())
y = np.asarray(d['c_y'][:m]).astype(np.float64)
fid = np.repeat(np.arange(NF), cl)
day = (np.asarray(d['ts'][:NF]).astype(np.int64) + 3 * 3600) // 86400
dv = load('val', ['c_len', 'c_y'])
clv = np.asarray(dv['c_len']).astype(np.int64)
yv = np.asarray(dv['c_y']).astype(np.float64)
fv = np.repeat(np.arange(len(clv)), clv)


def ic(x, yy, g, msk=None):
    if msk is not None:
        x, yy, g = x[msk], yy[msk], g[msk]
    n = np.maximum(np.bincount(g), 1)
    xc = x - (np.bincount(g, weights=x) / n)[g]
    yc = yy - (np.bincount(g, weights=yy) / n)[g]
    return float((xc * yc).sum() / np.sqrt((xc * xc).sum() * (yc * yc).sum() + 1e-12))


def show(nm, tr, va):
    print(
        f'{nm:<34} train {tr:+.4f}   val {va:+.4f}   отношение {tr / va if abs(va) > 1e-4 else float("nan"):.1f}',
        flush=True,
    )


T = np.load(f'{POP}/train_cnt.npy', mmap_mode='r')[:m].astype(np.float64)
VA = (np.load(f'{POP}/val_cntA.npy').astype(np.float64) + np.load(f'{POP}/val_cntB.npy').astype(np.float64)) / 2
print('корреляция с кликом внутри ленты; train — первые 800 тыс. лент')
for k, nm in enumerate(
    (
        'товар: показы',
        'товар: клики',
        'товар: истории все',
        'товар: истории тип 1',
        'товар: истории типы 2–4',
        'товар: истории типы 5+',
    )
):
    show(nm, ic(T[:, k], y, fid), ic(VA[:, k], yv, fv))
ctr_t = T[:, 1] - T[:, 0]
ctr_v = VA[:, 1] - VA[:, 0]
show('товар: log клики − log показы', ic(ctr_t, y, fid), ic(ctr_v, yv, fv))
show('доля пустых счётчиков', float((T[:, 0] == 0).mean()), float((VA[:, 0] == 0).mean()))
print(
    'товар: клики — по дням train:',
    ' '.join(
        f'{dd}:{ic(T[:, 1], y, fid, np.repeat(day == dd, cl)):+.3f}'
        for dd in np.unique(day)
        if (day == dd).sum() > 5000
    ),
)
if os.path.exists(f'{CLU}/train_cv.npy'):
    C = np.load(f'{CLU}/train_cv.npy', mmap_mode='r')[:m].astype(np.float64)
    CV = (np.load(f'{CLU}/val_cvA.npy').astype(np.float64) + np.load(f'{CLU}/val_cvB.npy').astype(np.float64)) / 2
    for k, nm in enumerate(('группа: показы', 'группа: CTR', 'группа: истории', 'группа: сильные события')):
        show(nm, ic(C[:, k], y, fid), ic(CV[:, k], yv, fv))
