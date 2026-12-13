"""v6 p6 (H9): выходные против будней. Public = сб + утро вс, private на 76 % будни, val — будни.
Отложенные ленты train (3,0–3,15 млн; сеть стенда их не видела): NDCG по дню недели и длине ленты.
python p6_weekday.py <hold.npy> [<hold.npy> ...]"""

import os, sys, numpy as np

sys.path.insert(0, './tmp/v6_kek/cup3src')
from lib import load, ndcg_feeds

d = load('train', ['c_len', 'c_y', 'ts', 'h_len'])
LO, HI = 3000000, 3150000
co = d['c_off']
a, b = int(co[LO]), int(co[HI])
cl = np.asarray(d['c_len'][LO:HI]).astype(np.int64)
off = np.concatenate([[0], np.cumsum(cl)])
y = np.asarray(d['c_y'][a:b])
ts = np.asarray(d['ts'][LO:HI]).astype(np.int64) + 3 * 3600
day = ts // 86400
wd = (day + 3) % 7
hr = (ts % 86400) // 3600
hl = np.asarray(d['h_len'][LO:HI])
we = wd >= 5
WD = 'пн вт ср чт пт сб вс'.split()
bk = [0, 20, 40, 80, 160, 10**6]
lb = np.digitize(cl, bk) - 1
print(
    'отложенных лент',
    len(cl),
    'выходных',
    int(we.sum()),
    '| длина: будни',
    round(float(cl[~we].mean()), 1),
    'выходные',
    round(float(cl[we].mean()), 1),
    '| история на пределе 256: будни',
    round(float((hl[~we] >= 256).mean()), 3),
    'выходные',
    round(float((hl[we] >= 256).mean()), 3),
)
for f in sys.argv[1:]:
    s = np.load(f)
    assert len(s) == b - a, (len(s), b - a)
    nd = ndcg_feeds(s, y, off)
    print('==', f.split('/')[-2], 'NDCG всего', round(float(nd.mean()), 4))
    print(
        '   по дням недели:', ' '.join(f'{WD[j]} {nd[wd == j].mean():.4f} ({int((wd == j).sum())})' for j in range(7))
    )
    se = lambda m: nd[m].std() / np.sqrt(m.sum())
    print(
        f'   будни {nd[~we].mean():.4f} ± {se(~we):.4f} | выходные {nd[we].mean():.4f} ± {se(we):.4f} | разница {nd[we].mean() - nd[~we].mean():+.4f} ± {np.hypot(se(we), se(~we)):.4f}'
    )
    # при одинаковом составе по длине ленты (веса будней)
    w = np.array([(lb[~we] == j).mean() for j in range(5)])
    dd = np.array([nd[we & (lb == j)].mean() - nd[~we & (lb == j)].mean() for j in range(5)])
    print(
        '   по длине ленты (выходные − будни):',
        ' '.join(f'{bk[j]}-{bk[j + 1]}: {dd[j]:+.4f}' for j in range(5)),
        f'| при составе будней {float((w * dd).sum()):+.4f}',
    )
    sun_am = (wd == 6) & (hr < 12)
    sun_pm = (wd == 6) & (hr >= 12)
    print(
        f'   сб {nd[wd == 5].mean():.4f} | вс до 12 {nd[sun_am].mean():.4f} | вс после 12 {nd[sun_pm].mean():.4f} | пн–вт {nd[(wd <= 1)].mean():.4f} | вт,чт {nd[(wd == 1) | (wd == 3)].mean():.4f}'
    )
