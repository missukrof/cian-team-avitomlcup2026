"""v6 24.11 p140 (kek): что выдаёт СЛЕДУЮЩАЯ лента того же человека о кликах в текущей (val; следующая — в val или test).
Правило LINK (основная сессия) берёт только точное совпадение: кандидат X ленты A есть в истории более поздней ленты B. Оно срабатывает в 0,8 % лент val,
а следующая лента того же user_id есть у 5,4 % лент. Здесь — неточные сигналы перехода A → B для строк вне LINK:
  df3   — изменение интереса к категории: средний f3 кандидатов категории X в B минус f3 X в A (f3 одинаков у всех кандидатов категории в ленте);
  gone  — категории X нет среди кандидатов B;
  dcos  — cos(эмбеддинг X, эмбеддинг пользователя B) − cos(…, A): сдвиг эмбеддинга пользователя к товару;
  nsh   — доля новых событий истории B (товаров, которых нет в истории A) в категории X; nmax — max cos X к новым событиям (до 64 последних по порядку).
Для каждой — средний по лентам AUC «клик против не клика» внутри ленты (ленты с кликом вне LINK); для сравнения — f3 и f1 текущей ленты.
python p140_next_feed.py"""

import os, time, numpy as np

t0 = time.time()
P = lambda *a: print(*a, f'[{time.time() - t0:.0f} с]', flush=True)
D = os.path.expanduser('./cup3/data')
N_TR, N_VA, N_TE = 81557944, 2516711, 4710948
E = np.memmap(f'{D}/emb_all.i8', np.int8, 'r', shape=(N_TR + N_VA + N_TE, 128))


def ld(s):
    d = {
        k: np.load(f'{D}/{s}/{k}.npy')
        for k in ('user_id', 'ts', 'c_len', 'c_cat', 'c_eidx', 'c_item', 'uemb', 'h_len', 'h_item', 'h_cat', 'h_eidx')
    }
    d['c_f'] = np.load(f'{D}/{s}/c_f.npy')
    d['c_y'] = np.load(f'{D}/{s}/c_y.npy') if s == 'val' else np.zeros(int(d['c_len'].sum()), np.int8)
    d['c_off'] = np.r_[0, np.cumsum(d['c_len'].astype(np.int64))]
    d['h_off'] = np.r_[0, np.cumsum(d['h_len'].astype(np.int64))]
    return d


V, T = ld('val'), ld('test')
S = (V, T)
nV = len(V['ts'])
U = np.r_[V['user_id'], T['user_id']].astype(np.int64)
TS = np.r_[V['ts'], T['ts']].astype(np.int64)
SP = np.r_[np.zeros(nV, int), np.ones(len(T['ts']), int)]
LOC = np.r_[np.arange(nV), np.arange(len(T['ts']))]
P(f'val лент {nV}, user_id > 0: {float((V["user_id"] > 0).mean()):.4f}; test {len(T["ts"])}')
o = np.lexsort((TS, U))
nxt = {}
for i in range(len(o) - 1):
    a, b = o[i], o[i + 1]
    if SP[a] == 0 and U[a] > 0 and U[a] == U[b]:
        j = i + 1
        while j < len(o) and U[o[j]] == U[a] and TS[o[j]] <= TS[a]:
            j += 1  # строго позже
        if j < len(o) and U[o[j]] == U[a]:
            nxt[LOC[a]] = (SP[o[j]], LOC[o[j]], TS[o[j]] - TS[a])
P(f'лент val со строго более поздней лентой того же user_id: {len(nxt)} ({len(nxt) / nV:.4f})')
nrm = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def ce(d, i):
    a, b = d['c_off'][i], d['c_off'][i + 1]
    return a, b


def he(d, i):
    a, b = d['h_off'][i], d['h_off'][i + 1]
    return a, b


rows = {k: [] for k in ('feed', 'y', 'link', 'df3', 'gone', 'dcos', 'nsh', 'nmax', 'f3', 'f1', 'gap')}
nlink_clk = nclk = 0
for ia, (sb, ib, gap) in nxt.items():
    B = S[sb]
    a0, a1 = ce(V, ia)
    b0, b1 = ce(B, ib)
    ha0, ha1 = he(V, ia)
    hb0, hb1 = he(B, ib)
    cat = V['c_cat'][a0:a1].astype(np.int64)
    f3 = V['c_f'][a0:a1, 2].astype(np.float64)
    y = V['c_y'][a0:a1]
    catB = B['c_cat'][b0:b1].astype(np.int64)
    f3B = B['c_f'][b0:b1, 2].astype(np.float64)
    mB = np.full(256, np.nan)
    cnt = np.bincount(catB, minlength=256)
    sm = np.bincount(catB, f3B, minlength=256)
    ok = cnt > 0
    mB[ok] = sm[ok] / cnt[ok]
    df3 = mB[cat] - f3
    gone = (cnt[cat] == 0).astype(np.float64)
    eX = nrm(E[V['c_eidx'][a0:a1]].astype(np.float32))
    uA = nrm(V['uemb'][ia].astype(np.float32))
    uB = nrm(B['uemb'][ib].astype(np.float32))
    dcos = eX @ uB - eX @ uA
    hA = set(V['h_item'][ha0:ha1].tolist())
    hbi = B['h_item'][hb0:hb1]
    new = np.array([k for k, x in enumerate(hbi.tolist()) if x not in hA], np.int64)
    link = np.isin(V['c_item'][a0:a1], hbi[new]) if len(new) else np.zeros(a1 - a0, bool)
    if len(new):
        nc = B['h_cat'][hb0:hb1][new].astype(np.int64)
        nsh = np.bincount(nc, minlength=256)[cat] / len(new)
        ne = nrm(E[B['h_eidx'][hb0:hb1][new[-64:]]].astype(np.float32))
        nmax = (eX @ ne.T).max(1)
    else:
        nsh = np.full(a1 - a0, np.nan)
        nmax = np.full(a1 - a0, np.nan)
    nclk += int(y.sum())
    nlink_clk += int((y[link] > 0).sum())
    for k, v in (
        ('feed', np.full(a1 - a0, ia)),
        ('y', y),
        ('link', link),
        ('df3', df3),
        ('gone', gone),
        ('dcos', dcos),
        ('nsh', nsh),
        ('nmax', nmax),
        ('f3', f3),
        ('f1', V['c_f'][a0:a1, 0]),
        ('gap', np.full(a1 - a0, gap)),
    ):
        rows[k].append(np.asarray(v))
R = {k: np.concatenate(v) for k, v in rows.items()}
P(
    f'строк {len(R["y"])}, кликов {nclk}, из них в LINK {nlink_clk}; строк LINK {int(R["link"].sum())}, CTR в LINK {R["y"][R["link"]].mean():.3f}, вне {R["y"][~R["link"]].mean():.4f}'
)
P(
    f'новых событий в истории B: есть у {float(np.isfinite(R["nsh"]).mean()):.3f} строк; категория X пропала из B у {R["gone"].mean():.3f} строк, CTR у них {R["y"][R["gone"] > 0].mean():.4f} против {R["y"][R["gone"] == 0].mean():.4f}'
)


def auc_in(sig, m):
    """средний по лентам AUC внутри ленты (ленты с >= 1 кликом и >= 1 не кликом среди строк m); NaN сигнала → медиана"""
    s = sig.copy()
    s[~np.isfinite(s)] = np.nanmedian(s[m]) if np.isfinite(s[m]).any() else 0.0
    out = []
    f = R['feed'][m]
    yy = R['y'][m]
    ss = s[m]
    st = np.flatnonzero(np.r_[True, f[1:] != f[:-1]])
    en = np.r_[st[1:], len(f)]
    for a, b in zip(st, en):
        y_ = yy[a:b]
        p = y_ > 0
        if p.sum() == 0 or p.sum() == len(y_):
            continue
        r = np.argsort(np.argsort(ss[a:b] + np.random.default_rng(a).random(b - a) * 1e-9))
        out.append((r[p].sum() - p.sum() * (p.sum() - 1) / 2) / (p.sum() * (~p).sum()))
    out = np.array(out)
    return out.mean(), out.std(ddof=1) / np.sqrt(len(out)), len(out)


for nm, msk in (
    ('все пары, вне LINK', ~R['link']),
    ('разрыв <= 1 ч, вне LINK', ~R['link'] & (R['gap'] <= 3600)),
    ('разрыв > 1 ч, вне LINK', ~R['link'] & (R['gap'] > 3600)),
):
    P(f'-- {nm}: строк {int(msk.sum())}')
    for k in ('df3', 'gone', 'dcos', 'nsh', 'nmax', 'f3', 'f1'):
        sg = -R[k] if k == 'gone' else R[k]
        a, e, n = auc_in(sg, msk)
        P(f'   {k:<5} AUC внутри ленты {a:.4f} ± {e:.4f} (лент {n})')
P('P140_DONE')
