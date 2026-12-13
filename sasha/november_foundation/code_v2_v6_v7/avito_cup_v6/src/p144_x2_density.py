"""v6 24.11 p144 (kek): плотность входа X2 в val, test и train при одном «времени до конца данных» (tte_h).
Покрытые строки (covered) и среднее log1p(n_fut), n_past1d, n_0_30m по корзинам tte_h. Вопрос: занижена ли плотность в val так же, как в test (тогда val судит сети,
обученные на прореженном входе), и насколько train плотнее. train — первые ~29 млн строк (части 00–01, блок дней 1–4) и последние 2 части (блок дней 11–13)."""

import json, os, numpy as np

X = os.path.expanduser(os.path.expandvars('$SASHA_STORE/avito_cup_v6/x2'))
st = json.load(open(f'{X}/stats.json'))
C = st['cols']
mu = np.array(st['mu'])
sd = np.array(st['sd'])
print('столбцов', len(C), '| счётчики log1p:', st['counts_log1p'])
print('mu/sd заданы для', len(mu), 'столбцов')


def raw(x, c):
    i = C.index(c)
    z = x[:, i].astype(np.float32) / 25.0
    return z * sd[i] + mu[i] if i < len(mu) else z


def load_parts(ids):
    return np.concatenate(
        [np.frombuffer(open(f'{X}/train_x2_all_i8.npy.part.{k:02d}', 'rb').read(), np.int8) for k in ids]
    )


def rep(nm, x):
    t = raw(x, 'tte_h')
    cov = x[:, C.index('covered')].astype(np.float32) / 25.0
    nf = raw(x, 'n_fut')
    np1 = raw(x, 'n_past1d')
    n0 = raw(x, 'n_0_30m')
    lg = raw(x, 'b1_lgap')
    print(
        f'{nm}: строк {len(x)}; covered: уникальные значения {np.unique(cov)[:6]}; доля covered>0 {np.mean(cov > 0):.3f}; tte_h квантили {np.round(np.quantile(t, [0, 0.1, 0.5, 0.9, 1]), 2)}'
    )
    edges = np.quantile(t, np.linspace(0, 1, 7))
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t <= b)
        cm = m & (cov > 0)
        print(
            f'   tte {a:7.2f}…{b:7.2f}: доля {m.mean():.3f} covered {np.mean(cov[m] > 0):.3f} | log1p n_fut {nf[m].mean():.3f} (у покрытых {nf[cm].mean():.3f}) | n_past1d {np1[m].mean():.3f} | n_0_30m {n0[m].mean():.3f} | b1_lgap у покрытых {np.nanmean(lg[cm]):.3f}'
        )
    return t, cov, nf


print('mu tte_h, n_fut:', mu[C.index('tte_h')], sd[C.index('tte_h')], mu[C.index('n_fut')], sd[C.index('n_fut')])
for nm in ('val', 'test'):
    x = np.load(f'{X}/{nm}_x2_i8.npy', mmap_mode='r')
    rep(nm, np.asarray(x))
nparts = len([f for f in os.listdir(X) if f.startswith('train_x2_all_i8.npy.part.')])
print('частей train', nparts)
# части режут файл по байтам; заголовок .npy в части 00. Берём целые строки из середины: части 05–06 (блок 1–2) и две последние (блок дней 11–13)
for lab, ids in (
    ('train середина (части 05–06)', [5, 6]),
    ('train конец (последние 2 части, дни 11–13)', [nparts - 3, nparts - 2]),
):
    b = load_parts(ids)
    off = (-sum(os.path.getsize(f'{X}/train_x2_all_i8.npy.part.{k:02d}') for k in range(ids[0])) + 128) % 37
    b = b[off:]
    b = b[: len(b) // 37 * 37].reshape(-1, 37)
    rep(lab, b)
print('P144_DONE')
