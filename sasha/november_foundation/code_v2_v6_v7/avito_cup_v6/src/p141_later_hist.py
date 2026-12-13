"""v6 24.11 p141 (kek): «чужие клики после ленты» — кандидат X ленты A (время t, человек u) в историях лент ДРУГИХ людей val/test.
X2 (основная сессия) видит только будущие ПОКАЗЫ X в чужих лентах и сдвиг f1–f5; правило CF-LATER — только 20 ближайших людей; cpop в ко-визитах
не различает время. Здесь — направленно по времени в симметричных окнах: ленты B другого человека с t < ts_B <= t + W («позже») и t − W <= ts_B < t («раньше»),
число таких лент с X в истории, отдельно — X среди последних 20 событий истории B (событие почти наверняка близко к ts_B) и по типам событий.
Если «позже» сильнее «раньше» — в историях есть след кликов после t, которого нет в X2. Оценка на val: CTR по корзинам и AUC внутри ленты.
python p141_later_hist.py [W часов = 24]"""

import os, sys, time, numpy as np, polars as pl

t0 = time.time()
P = lambda *a: print(*a, f'[{time.time() - t0:.0f} с]', flush=True)
W = int(float(sys.argv[1]) * 3600) if len(sys.argv) > 1 else 86400
D = os.path.expanduser('./cup3/data')


def ld(s):
    cl = np.load(f'{D}/{s}/c_len.npy').astype(np.int64)
    hl = np.load(f'{D}/{s}/h_len.npy').astype(np.int64)
    n = len(cl)
    ts = np.load(f'{D}/{s}/ts.npy').astype(np.int64)
    u = np.load(f'{D}/{s}/user_id.npy').astype(np.int64)
    u = np.where(u > 0, u, -(np.arange(n) + (0 if s == 'val' else 10**7)) - 1)
    hoff = np.r_[0, np.cumsum(hl)]
    rpos = np.arange(int(hl.sum())) - np.repeat(hoff[:-1], hl)
    rfe = np.repeat(hl, hl) - 1 - rpos  # 0 — последнее событие (порядок истории проверяется ниже)
    H = pl.DataFrame(
        {
            'item': np.load(f'{D}/{s}/h_item.npy').astype(np.int64),
            'tsB': np.repeat(ts, hl),
            'uB': np.repeat(u, hl),
            'rfe': rfe.astype(np.int32),
            'rbeg': rpos.astype(np.int32),
            'et': np.load(f'{D}/{s}/h_et.npy').astype(np.int8),
        }
    )
    C = pl.DataFrame(
        {
            'item': np.load(f'{D}/{s}/c_item.npy').astype(np.int64),
            't': np.repeat(ts, cl),
            'u': np.repeat(u, cl),
            'feed': np.repeat(np.arange(n), cl),
        }
    )
    if s == 'val':
        C = C.with_columns(pl.Series('y', np.load(f'{D}/{s}/c_y.npy').astype(np.int8)))
    return C, H


CV, HV = ld('val')
CT, HT = ld('test')
H = pl.concat([HV, HT]).unique(['item', 'tsB', 'uB'], keep='first')  # одно событие на (товар, лента B)
P(
    f'строк кандидатов val {CV.height}, событий историй val+test {HV.height + HT.height}, уникальных (товар, лента) {H.height}'
)
# порядок истории: какой конец — свежий? У соседних лент одного человека новые события должны быть с одного конца
C = CV.with_row_index('rid')
J = C.join(H, on='item', how='inner').filter(pl.col('u') != pl.col('uB'))
J = J.with_columns((pl.col('tsB') - pl.col('t')).alias('dt'))
J = J.filter(pl.col('dt').abs() <= W)
P(f'пар (строка val, лента B другого человека в окне ±{W // 3600} ч, X в истории B): {J.height}')


def agg(m, nm):
    g = J.filter(m).group_by('rid').agg(pl.len().alias(nm))
    return g


feats = {}
for side, m in (('later', pl.col('dt') > 0), ('earlier', pl.col('dt') < 0)):
    feats[f'{side}_any'] = agg(m, f'{side}_any')
    feats[f'{side}_r20'] = agg(m & (pl.col('rfe') < 20), f'{side}_r20')
    feats[f'{side}_b20'] = agg(m & (pl.col('rbeg') < 20), f'{side}_b20')
    for et in (1, 2, 3, 5, 6):
        feats[f'{side}_et{et}'] = agg(m & (pl.col('et') == et), f'{side}_et{et}')
R = C.select('rid', 'feed', 'y')
for k, g in feats.items():
    R = R.join(g, on='rid', how='left')
R = R.fill_null(0).sort('rid')
y = R['y'].to_numpy().astype(np.float64)
feed = R['feed'].to_numpy()
P(f'CTR всего {y.mean():.4f}')


def auc_in(s):
    s = s.astype(np.float64) + np.random.default_rng(0).random(len(s)) * 1e-6
    st = np.flatnonzero(np.r_[True, feed[1:] != feed[:-1]])
    en = np.r_[st[1:], len(feed)]
    out = []
    for a, b in zip(st, en):
        p = y[a:b] > 0
        if p.sum() == 0 or p.all():
            continue
        r = np.argsort(np.argsort(s[a:b]))
        out.append((r[p].sum() - p.sum() * (p.sum() - 1) / 2) / (p.sum() * (~p).sum()))
    o = np.array(out)
    return o.mean(), o.std(ddof=1) / np.sqrt(len(o))


P('признак: доля строк > 0 | CTR при > 0 | CTR при 0 | AUC внутри ленты')
for k in feats:
    x = R[k].to_numpy()
    m = x > 0
    a, e = auc_in(x)
    P(
        f'  {k:<14} {m.mean():.4f} | {y[m].mean() if m.any() else float("nan"):.4f} | {y[~m].mean():.4f} | {a:.4f} ± {e:.4f}'
    )
for k in ('any', 'r20', 'b20'):
    d = R[f'later_{k}'].to_numpy().astype(np.float64) - R[f'earlier_{k}'].to_numpy()
    a, e = auc_in(d)
    P(
        f'  позже − раньше ({k}): AUC {a:.4f} ± {e:.4f}; log1p(позже) − log1p(раньше): {auc_in(np.log1p(R[f"later_{k}"].to_numpy()) - np.log1p(R[f"earlier_{k}"].to_numpy()))[0]:.4f}'
    )
R.write_parquet(f'./tmp/v6_kek/recheck/main/p141_feats_W{W // 3600}.parquet')
P('P141_DONE')
