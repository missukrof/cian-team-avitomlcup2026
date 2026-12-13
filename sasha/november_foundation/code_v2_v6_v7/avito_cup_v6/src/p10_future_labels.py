"""v6 p10 (H10): «будущее взаимодействие» как дополнительная разметка train.
Для ленты train, у чьего человека есть более поздняя лента (train/val/test): какие кандидаты попали в историю более поздней ленты.
Считаем: сколько таких кандидатов, сколько из них не были кликнуты в самой ленте, типы событий, связь с рангом прода.
python p10_future_labels.py"""

import os, sys, numpy as np, resource

resource.setrlimit(resource.RLIMIT_AS, (60 << 30, 60 << 30))
sys.path.insert(0, './tmp/v6_kek/cup3src')
from lib import load

P = lambda *a: print(*a, flush=True)
d = load('train', ['c_item', 'c_len', 'c_y', 'c_pos', 'h_item', 'h_len', 'h_et', 'user_id', 'ts'])
u = np.asarray(d['user_id']).astype(np.int64)
ts = np.asarray(d['ts']).astype(np.int64)
co, ho = d['c_off'], d['h_off']
# более поздние ленты того же человека: из train, val, test — ищем ближайшую следующую
parts = [('train', d)] + [(p, load(p, ['h_item', 'h_len', 'h_et', 'user_id', 'ts'])) for p in ('val', 'test')]
U = np.concatenate([np.asarray(x['user_id']).astype(np.int64) for _, x in parts])
T = np.concatenate([np.asarray(x['ts']).astype(np.int64) for _, x in parts])
PI = np.concatenate([np.full(len(x['user_id']), i) for i, (_, x) in enumerate(parts)])
LI = np.concatenate([np.arange(len(x['user_id'])) for _, x in parts])
o = np.lexsort((T, U))
nxt = np.full(len(U), -1, np.int64)
same = (U[o][1:] == U[o][:-1]) & (U[o][1:] > 0)
nxt[o[:-1][same]] = o[1:][same]
ntr = len(u)
has = np.flatnonzero(nxt[:ntr] >= 0)
P(
    f'лент train {ntr}; с более поздней лентой того же человека: {len(has)} ({len(has) / ntr:.3f}); из них следующая в val/test: {int((PI[nxt[has]] > 0).sum())}'
)
gap = T[nxt[has]] - ts[has]
P(
    'разрыв до следующей ленты, часы: квантили 10/50/90 %',
    [round(float(np.quantile(gap, q)) / 3600, 1) for q in (0.1, 0.5, 0.9)],
)
rng = np.random.default_rng(0)
smp = rng.choice(has, min(len(has), 120000), replace=False)
st = dict(feeds=0, cands=0, clicks=0, fut=0, fut_clicked=0, fut_new=0, clk_in_fut=0, newev=0)
et_new = np.zeros(11, np.int64)
et_clk = np.zeros(11, np.int64)
rk_new = []
rk_all = []
nnew = []
for f in smp:
    j = nxt[f]
    hp = parts[PI[j]][1]
    lj = LI[j]
    a, b = hp['h_off'][lj], hp['h_off'][lj + 1]
    hi2 = np.asarray(hp['h_item'][a:b]).astype(np.int64)
    e2 = np.asarray(hp['h_et'][a:b]).astype(np.int64)
    h1 = np.asarray(d['h_item'][ho[f] : ho[f + 1]]).astype(np.int64)
    # новые события: голова более поздней истории до первого совпадения со старой (история от новых к старым)
    k = len(hi2)
    if len(h1):
        w = np.flatnonzero((hi2 == h1[0]))
        k = int(w[0]) if len(w) else len(hi2)
    new_items = hi2[:k]
    new_et = e2[:k]
    st['newev'] += k
    c = np.asarray(d['c_item'][co[f] : co[f + 1]]).astype(np.int64)
    y = np.asarray(d['c_y'][co[f] : co[f + 1]]) > 0
    pos = np.asarray(d['c_pos'][co[f] : co[f + 1]]).astype(np.int64)
    r = np.argsort(np.argsort(pos))
    m = np.isin(c, new_items)
    st['feeds'] += 1
    st['cands'] += len(c)
    st['clicks'] += int(y.sum())
    st['fut'] += int(m.sum())
    st['fut_clicked'] += int((m & y).sum())
    st['fut_new'] += int((m & ~y).sum())
    st['clk_in_fut'] += int((y & m).sum())
    nnew.append(int((m & ~y).sum()))
    for it in c[m & ~y]:
        et_new[new_et[np.flatnonzero(new_items == it)[-1]]] += 1  # самое раннее событие с этим товаром
    for it in c[m & y]:
        et_clk[new_et[np.flatnonzero(new_items == it)[-1]]] += 1
    rk_new += list(r[m & ~y] / max(len(c) - 1, 1))
    rk_all += list(r[y] / max(len(c) - 1, 1))
n = st['feeds']
P(
    f'выборка лент {n}: кандидатов на ленту {st["cands"] / n:.1f}, кликов {st["clicks"] / n:.2f}, новых событий в следующей истории {st["newev"] / n:.1f}'
)
P(
    f'кандидатов в будущей истории на ленту {st["fut"] / n:.3f}: из них кликнуты в ленте {st["fut_clicked"] / n:.3f}, НЕ кликнуты {st["fut_new"] / n:.3f}'
)
P(
    f'доля кликов ленты, попавших в следующую историю: {st["clk_in_fut"] / max(st["clicks"], 1):.3f}; лент с хотя бы одним «новым» положительным: {np.mean(np.array(nnew) > 0):.3f}'
)
P('типы первого события: некликнутые-но-будущие', et_new.tolist(), '| кликнутые', et_clk.tolist())
P(f'относительный ранг прода: некликнутые-будущие медиана {np.median(rk_new):.3f}, кликнутые {np.median(rk_all):.3f}')
P('DONE')
