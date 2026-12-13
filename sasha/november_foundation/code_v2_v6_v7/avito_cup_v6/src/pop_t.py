"""v6 22.11 pop_t.py = sessions/v3/src/pop.py + отсечка по времени: TS_MAX=<ts> — в таблицы идут только ленты train с ts < TS_MAX
(показы, клики и истории «последней ленты до отсечки»); NOPAIRS=1 — не строить пары совместной встречаемости. Для проверки «вперёд по времени»:
сети учатся на днях 06–14.09, отложенные ленты — блок 17–19.09, счётчики у них только из прошлого, как у test.
Исходное описание: межленточные признаки кандидата для сети: счётчики товара и совместные встречаемости по train — без утечки.
Пользователи train делятся на половины A и B (хеш user_id). Таблицы строятся по каждой половине отдельно.
Лента train пользователя из A получает признаки по таблицам B (и наоборот): собственных событий и кликов в них нет.
Ленты val/test получают два набора (по A и по B) — та же плотность таблиц, что в train; предсказания усредняются.

python pop.py tables            — таблицы половин: счётчики товаров и пары совместной встречаемости (окно W)
python pop.py cnt <part...>     — 6 счётчиков на кандидата (быстро)
python pop.py cv <part...>      — 8 признаков совместной встречаемости на кандидата (долго для train)
Выход: ./tmp/cup3/pop/<part>_cnt[A|B].npy, <part>_cv[A|B].npy (float16, уже log1p)."""

import sys, os, time, resource, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import load
from multiprocessing import Pool

D = os.environ.get('CUP3_POP', './tmp/cup3/pop')
W = int(os.environ.get('W', '6'))
SH = 1 << 31
HN = 'AB'
V2 = (
    os.environ.get('POPV', '1') == '2'
)  # версия 2: истории и кандидаты из train+val+test; любая лента берёт таблицы чужой половины


def half(u):
    return ((u.astype(np.int64) * 2654435761) >> 13) & 1


def tables():
    cap = int(os.environ.get('CAP_GB', '100'))
    resource.setrlimit(resource.RLIMIT_AS, (cap << 30, cap << 30))
    os.makedirs(D, exist_ok=True)
    t0 = time.time()
    parts = ['train', 'val', 'test'] if V2 else ['train']
    ds = [
        load(p_, ['h_item', 'h_et', 'h_len', 'c_item', 'c_len', 'user_id', 'ts'] + (['c_y'] if p_ == 'train' else []))
        for p_ in parts
    ]
    cat = lambda k: np.concatenate([np.asarray(d_[k]) for d_ in ds])
    u = cat('user_id')
    ts = cat('ts')
    hf = half(u)
    cl = cat('c_len').astype(np.int64)
    hl = cat('h_len').astype(np.int64)
    ho = np.concatenate([[0], np.cumsum(hl)])
    ci = cat('c_item')
    ch = np.repeat(hf, cl)
    TS_MAX = int(os.environ.get('TS_MAX', '0'))
    fm = (ts < TS_MAX) if TS_MAX else np.ones(len(ts), bool)
    rm = np.repeat(fm, cl)
    print('отсечка по времени', TS_MAX, 'лент в таблицах', int(fm.sum()), 'из', len(fm), flush=True)
    y = np.zeros(len(ci), np.int8)
    y[: len(ds[0]['c_y'])] = np.asarray(ds[0]['c_y'])  # клики — только train
    ci = ci[rm]
    ch = ch[rm]
    y = y[rm]  # показы и клики — только из лент до отсечки
    tr = {'h_item': cat('h_item'), 'h_et': cat('h_et')}
    # одна история на пользователя — из его последней ленты train
    ix = np.flatnonzero(fm)
    o = ix[np.lexsort((ts[ix], u[ix]))]
    last = np.r_[u[o][1:] != u[o][:-1], True]
    sel = np.sort(o[last])  # последняя лента до отсечки
    L = hl[sel]
    tot = int(L.sum())
    idx = np.repeat(ho[sel] - np.r_[0, np.cumsum(L)[:-1]], L) + np.arange(tot)
    x = np.asarray(tr['h_item'])[idx].astype(np.int64)
    et = np.asarray(tr['h_et'])[idx]
    s = np.repeat(np.arange(len(sel)), L)
    sh = np.repeat(hf[sel], L)
    del idx
    print('истории собраны', len(sel), tot, round(time.time() - t0), flush=True)
    for X in (0, 1):
        cols = []
        m = ch == X
        cols.append(np.unique(ci[m], return_counts=True))
        iu = cols[0][0]
        inv = np.searchsorted(iu, ci[m])
        cols.append((iu, np.bincount(inv, weights=y[m], minlength=len(iu))))
        mh = (sh == X) & (x > 0)
        for mm in (mh, mh & (et == 1), mh & (et >= 2) & (et <= 4), mh & (et >= 5)):
            cols.append(np.unique(x[mm], return_counts=True))
        items = np.unique(np.concatenate([c[0] for c in cols]))
        T = np.zeros((len(items), 6), np.float32)
        for j, (k, c) in enumerate(cols):
            T[np.searchsorted(items, k), j] = c
        np.save(f'{D}/items{HN[X]}.npy', items.astype(np.int64))
        np.save(f'{D}/tab{HN[X]}.npy', T)
        print('счётчики половины', HN[X], len(items), round(time.time() - t0), flush=True)
        if os.environ.get('NOPAIRS'):
            continue
        ks = []
        for d in range(1, W + 1):
            mp = (s[:-d] == s[d:]) & (x[:-d] != x[d:]) & (x[:-d] > 0) & (x[d:] > 0) & (sh[:-d] == X)
            a, b = x[:-d][mp], x[d:][mp]
            ks.append(np.minimum(a, b) * SH + np.maximum(a, b))
        k = np.concatenate(ks)
        del ks, mp, a, b
        k.sort()
        st = np.r_[True, k[1:] != k[:-1]]
        pos = np.flatnonzero(st)
        np.save(f'{D}/keys{HN[X]}.npy', k[st])
        np.save(f'{D}/kcnt{HN[X]}.npy', np.diff(np.r_[pos, len(k)]).astype(np.int32))
        # сколько раз товар встречается в историях половины (для нормировки связи)
        hu, hc = np.unique(x[mh], return_counts=True)
        np.save(f'{D}/hitem{HN[X]}.npy', hu)
        np.save(f'{D}/hcnt{HN[X]}.npy', hc.astype(np.int32))
        print('пары половины', HN[X], int(st.sum()), round(time.time() - t0), flush=True)
        del k, st, pos
    print('ТАБЛИЦЫ ГОТОВЫ', round(time.time() - t0))


def cnt(parts):
    for part in parts:
        t0 = time.time()
        d = load(part, ['c_item', 'c_len', 'user_id'])
        ci = np.asarray(d['c_item']).astype(np.int64)
        tabs = [(np.load(f'{D}/items{h}.npy'), np.load(f'{D}/tab{h}.npy')) for h in HN]

        def look(X, q):
            items, T = tabs[X]
            i = np.minimum(np.searchsorted(items, q), len(items) - 1)
            return np.where((items[i] == q)[:, None], T[i], 0)

        if part == 'train' or V2:
            fh = np.repeat(half(np.asarray(d['user_id'])), np.asarray(d['c_len']).astype(np.int64))
            out = np.zeros((len(ci), 6), np.float16)
            for X in (0, 1):
                m = fh == X  # лента половины X берёт таблицы половины 1-X
                out[m] = np.log1p(look(1 - X, ci[m])).astype(np.float16)
            np.save(f'{D}/{part}_cnt.npy', out)
            print(
                part,
                out.shape,
                'доля нулей c_cnt',
                round(float((out[:, 0] == 0).mean()), 3),
                round(time.time() - t0),
                flush=True,
            )
        else:
            for X in (0, 1):
                out = np.log1p(look(X, ci)).astype(np.float16)
                np.save(f'{D}/{part}_cnt{HN[X]}.npy', out)
                print(
                    part,
                    HN[X],
                    out.shape,
                    'доля нулей c_cnt',
                    round(float((out[:, 0] == 0).mean()), 3),
                    round(time.time() - t0),
                    flush=True,
                )


G = {}


def init():
    for h in HN:
        G['k' + h] = np.load(f'{D}/keys{h}.npy', mmap_mode='r')
        G['c' + h] = np.load(f'{D}/kcnt{h}.npy', mmap_mode='r')
        G['hi' + h] = np.load(f'{D}/hitem{h}.npy')
        G['hc' + h] = np.load(f'{D}/hcnt{h}.npy')


def icount(h, q):
    it = G['hi' + h]
    i = np.minimum(np.searchsorted(it, q), len(it) - 1)
    return np.where(it[i] == q, G['hc' + h][i], 0).astype(np.float64)


def cv_feed(c, hh, h):
    """8 признаков связи кандидатов c с историей hh по таблице половины h."""
    keys, kc = G['k' + h], G['c' + h]
    k = np.minimum(c[:, None], hh[None, :]) * SH + np.maximum(c[:, None], hh[None, :])
    i = np.minimum(np.searchsorted(keys, k.ravel()), len(keys) - 1)
    m = (keys[i] == k.ravel()) & np.broadcast_to(hh[None, :] > 0, k.shape).ravel()
    cm = np.where(m, kc[i], 0).reshape(k.shape).astype(np.float64)
    lift = cm / np.sqrt((icount(h, c)[:, None] + 1.0) * (icount(h, hh)[None, :] + 1.0))
    j = np.arange(len(hh))
    return np.stack(
        [
            cm.sum(1),
            lift.sum(1),
            (lift * np.exp(-j / 20.0)).sum(1),
            lift.max(1),
            (cm > 0).sum(1),
            lift[:, :10].sum(1),
            cm.max(1),
            (lift * np.exp(-j / 5.0)).sum(1),
        ],
        1,
    )


SCALE = np.array(
    [1, 8, 8, 8, 1, 8, 1, 8], np.float64
)  # множители перед log1p, чтобы малые «лифты» не терялись в float16


def work(a):
    part, lo, hi = a
    d = load(part, ['c_item', 'h_item', 'c_len', 'h_len', 'user_id'])
    co, ho = d['c_off'], d['h_off']
    n = int(co[hi] - co[lo])
    hfs = half(np.asarray(d['user_id'][lo:hi]))
    one = part == 'train' or V2
    outs = [np.zeros((n, 8), np.float16)] if one else [np.zeros((n, 8), np.float16), np.zeros((n, 8), np.float16)]
    for f in range(lo, hi):
        c = np.asarray(d['c_item'][co[f] : co[f + 1]]).astype(np.int64)
        hh = np.asarray(d['h_item'][ho[f] : ho[f + 1]]).astype(np.int64)
        if len(hh) == 0:
            continue
        sl = slice(int(co[f] - co[lo]), int(co[f + 1] - co[lo]))
        if one:
            outs[0][sl] = np.log1p(cv_feed(c, hh, HN[1 - hfs[f - lo]]) * SCALE)
        else:
            for X in (0, 1):
                outs[X][sl] = np.log1p(cv_feed(c, hh, HN[X]) * SCALE)
    return lo, outs


def cv(parts):
    for part in parts:
        t0 = time.time()
        d = load(part, ['c_len'])
        n = len(d['c_len'])
        nc = int(d['c_off'][-1])
        step = 500
        jobs = [(part, i, min(i + step, n)) for i in range(0, n, step)]
        names = [f'{D}/{part}_cv.npy'] if (part == 'train' or V2) else [f'{D}/{part}_cvA.npy', f'{D}/{part}_cvB.npy']
        outs = [np.lib.format.open_memmap(nm, 'w+', np.float16, (nc, 8)) for nm in names]
        with Pool(int(os.environ.get('NP', '14')), initializer=init) as p:
            for j, (lo, res) in enumerate(p.imap(work, jobs)):
                a = int(d['c_off'][lo])
                for o, r in zip(outs, res):
                    o[a : a + len(r)] = r
                if j % 200 == 0:
                    print(f'  {part} {j}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
        for o in outs:
            o.flush()
        print(
            part,
            'cv готово; доля кандидатов со связью',
            round(float((np.asarray(outs[0][:2000000, 4]) > 0).mean()), 3),
            round(time.time() - t0),
            flush=True,
        )


if __name__ == '__main__':
    {'tables': lambda p: tables(), 'cnt': cnt, 'cv': cv}[sys.argv[1]](sys.argv[2:])
