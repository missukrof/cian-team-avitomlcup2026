"""Динамика f5 к следующему показу товара (вторая утечка аудита 02.11) поверх OOF смеси final_daym: CV на val и поправка для test.
f5 — CTR товара в реальном времени (обновляется с задержкой 10–30 мин): после клика он чаще растёт к следующему показу товара в другой ленте.
Для строки (лента A, товар X) берётся ближайший более поздний показ X в другой ленте ТОЙ ЖЕ части (val → val, test → test — как будет на test);
бакет = интервал (30 мин–6 ч / 6–24 ч) × знак f5(B) − f5(A) (+ / − / 0); вне окна 30 мин–24 ч бакет 0 и поправки нет.
Лифт бакета = log((Σy+k)/(Σp+k)), p — логистическая калибровка OOF (y ~ a·s + c); поправка = w·лифт/a.
Калибровка, лифты и w подбираются на 4 фолдах feed_id % 5 и применяются к 5-му; ДИ — бутстрап по лентам.
База — смесь final_daym (z-логиты: lgb 0.05 / artF 0.15 / sF 0.8) + правило поздних лент (наверх) и обратное (вниз), как в сабмите.
python cup/f5fut_blend.py val                 → out/f5fut/val.json
python cup/f5fut_blend.py test --w 0.75       → out/f5fut/test_term.parquet (feed_id, item_id, bucket, term) по лифтам со всего val
"""

import argparse, itertools, json, os, sys
from pathlib import Path
import numpy as np, polars as pl

R = Path.home() / 'avito_cup'
RAW = Path(os.environ.get('AVITO_RAW', str(Path.home() / 'shared/sasha/avito_cup/data/competition')))
XF = Path(os.environ.get('AVITO_XFER', str(Path.home() / 'shared/sasha/avito_cup/xfer')))
OUT = R / 'out/f5fut'
sys.path.insert(0, str(R / 'cup'))
from metric import ndcg_per_feed  # noqa: E402

W_GRID = (0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3)


def load(split, cols):
    return pl.concat(
        [pl.read_parquet(p, columns=cols) for p in sorted((RAW / split / 'impressions').glob('*.parquet'))]
    )


def cand(split):
    cols = ['feed_id', 'timestamp', 'item_id', 'f5'] + (['target'] if split == 'val' else [])
    return load(split, cols).explode([c for c in cols if c not in ('feed_id', 'timestamp')]).rename({'timestamp': 'ts'})


def next_show(C, lag):
    """ближайший показ того же товара в другой ленте той же части с ts_B >= ts_A + lag (lag ≥ 1 → другая лента);
    при равном ts_B берётся f5 ленты с минимальным feed_id. Возвращает gap, d5 = f5(B) − f5(A) по строкам C."""
    T = C.sort('feed_id').group_by('item_id', 'ts').agg(pl.col('f5').first().alias('f5b')).sort('item_id', 'ts')
    q = (
        C.select('feed_id', 'item_id', 'ts', 'f5')
        .with_row_index('r')
        .with_columns((pl.col('ts') + lag).alias('tq'))
        .sort('tq')
    )
    j = q.join_asof(
        T.rename({'ts': 'tb'}).sort('tb'), left_on='tq', right_on='tb', by='item_id', strategy='forward'
    ).sort('r')
    return (j['tb'] - j['ts']).to_numpy().astype(float), (j['f5b'] - j['f5']).to_numpy().astype(float)


def prev_show(C):
    """зеркало-плацебо: ближайший более ранний показ товара в той же части; d5 = f5(A) − f5(prev)"""
    T = C.sort('feed_id').group_by('item_id', 'ts').agg(pl.col('f5').first().alias('f5b')).sort('item_id', 'ts')
    q = (
        C.select('feed_id', 'item_id', 'ts', 'f5')
        .with_row_index('r')
        .with_columns((pl.col('ts') - 1).alias('tq'))
        .sort('tq')
    )
    j = q.join_asof(
        T.rename({'ts': 'tb'}).sort('tb'), left_on='tq', right_on='tb', by='item_id', strategy='backward'
    ).sort('r')
    return (j['ts'] - j['tb']).to_numpy().astype(float), (j['f5'] - j['f5b']).to_numpy().astype(float)


def bucket(gap, d, lo=1800, hi=86400, split=6 * 3600, sign=True):
    has = ~np.isnan(gap) & (gap > lo) & (gap <= hi)
    gi = (gap > split).astype(int)
    s = np.where(np.nan_to_num(d) > 0, 0, np.where(np.nan_to_num(d) < 0, 1, 2)) if sign else np.zeros(len(gap), int)
    return np.where(has, 1 + gi * 3 + s, 0)


def leak_flags(keys):
    """правило поздних лент (fp, наверх) и обратное (fn, вниз) — тот же код, что cup/leak_sub.py"""
    F = pl.concat(
        [load(s, ['feed_id', 'user_id', 'timestamp', 'item_id', 'history__item_id']) for s in ('val', 'test')]
    )
    fe = F.select('feed_id', 'user_id', 'timestamp').filter(pl.col('user_id') > 0)
    pairs = (
        fe.join(fe, on='user_id', suffix='_b')
        .filter(pl.col('timestamp_b') > pl.col('timestamp'))
        .select('feed_id', 'feed_id_b')
    )
    cd = F.select('feed_id', pl.col('item_id').alias('x')).explode('x')
    hist = (
        F.select(pl.col('feed_id').alias('feed_id_b'), pl.col('history__item_id').alias('x'))
        .explode('x')
        .filter(pl.col('x') > 0)
        .unique()
    )
    own = (
        F.select('feed_id', pl.col('history__item_id').alias('x'))
        .explode('x')
        .filter(pl.col('x') > 0)
        .unique()
        .with_columns(pl.lit(1).alias('own'))
    )
    pos = (
        pairs.join(hist, on='feed_id_b')
        .join(cd, on=['feed_id', 'x'])
        .join(own, on=['feed_id', 'x'], how='left')
        .filter(pl.col('own').is_null())
        .select('feed_id', 'x')
        .unique()
        .with_columns(pl.lit(1, pl.Int8).alias('fp'))
    )
    neg = (
        pairs.join(cd.rename({'feed_id': 'feed_id_b'}), on='feed_id_b')
        .join(cd, on=['feed_id', 'x'])
        .select('feed_id', 'x')
        .unique()
        .with_columns(pl.lit(1, pl.Int8).alias('fn'))
    )
    j = (
        keys.with_row_index('r')
        .join(pos.rename({'x': 'item_id'}), on=['feed_id', 'item_id'], how='left')
        .join(neg.rename({'x': 'item_id'}), on=['feed_id', 'item_id'], how='left')
        .sort('r')
    )
    fp = j['fp'].fill_null(0).to_numpy()
    fn = j['fn'].fill_null(0).to_numpy()
    return 1e4 * fp - 1e4 * ((fn == 1) & (fp == 0))


def zfeed(g, s):
    d = pl.DataFrame({'g': g, 's': s})
    return (
        d.select((pl.col('s') - pl.col('s').mean().over('g')) / (pl.col('s').std().over('g').fill_null(0.0) + 1e-6))
        .to_series()
        .to_numpy()
    )


def oof(rn, n):
    o = np.full(n, np.nan)
    for k in range(5):
        rows, s = np.load(R / 'runs' / rn / 'ft5' / f'oof_fold{k}.npy')
        o[rows.astype(np.int64)] = s
    assert not np.isnan(o).any(), rn
    return o


SF = ('settf9F_e1', 'settf9F_e2', 'settf9F_e5', 'settf9F_e6', 'dX_flip', 'dX_item')
LGB_OOF = 'lgb_oof/valfinal/oof_lgb_big_bi__rf0.7_lr0.02_l31_K25.npy'


def calib(x, t):
    a, c = 1.0, -4.0
    for _ in range(30):
        p = 1 / (1 + np.exp(-(a * x + c)))
        w = p * (1 - p)
        gr = np.array([((p - t) * x).sum(), (p - t).sum()])
        H = np.array([[(w * x * x).sum(), (w * x).sum()], [(w * x).sum(), w.sum()]])
        a, c = np.array([a, c]) - np.linalg.solve(H + 1e-9 * np.eye(2), gr)
    return a, c


def lift(b, y, p, nb, k=5.0):
    return np.log((np.bincount(b, weights=y, minlength=nb) + k) / (np.bincount(b, weights=p, minlength=nb) + k))


def boot(d, n=1000):
    bs = np.random.default_rng(0).integers(0, len(d), (n, len(d)))
    q = np.quantile(d[bs].mean(1), [0.025, 0.975])
    return [round(float(d.mean()), 6), round(float(q[0]), 6), round(float(q[1]), 6)]


def val_mode():
    OUT.mkdir(parents=True, exist_ok=True)
    keys = pl.concat(
        [pl.read_parquet(q, columns=['feed_id', 'item_id']) for q in sorted((XF / 'feats_v1/val').glob('*.parquet'))]
    )
    y = np.load(R / 'lgb_oof/corr/val_y.npy').astype(np.float64)
    g = np.load(R / 'lgb_oof/corr/val_g.npy')
    C = cand('val')
    # порядок строк OOF = ключи feats_v1; метки сверяются с сырыми
    kj = (
        keys.with_row_index('r')
        .join(C.select('feed_id', 'item_id', 'target'), on=['feed_id', 'item_id'], how='left')
        .sort('r')
    )
    assert kj.height == len(y) == C.height and (keys['feed_id'].to_numpy() == g).all()
    assert ((kj['target'].to_numpy() > 0) == (y > 0)).all(), 'метки сырых != val_y'
    C = keys.with_row_index('r').join(C, on=['feed_id', 'item_id'], how='left').sort('r')
    n = len(y)
    lgb = zfeed(g, np.load(R / LGB_OOF).astype(np.float64))
    art = np.mean([zfeed(g, oof(f'artF_{i}', n)) for i in (1, 2, 3)], 0)
    sf = np.mean([zfeed(g, oof(r, n)) for r in SF], 0)
    bases = {'blend': 0.05 * lgb + 0.15 * art + 0.8 * sf, 'lgb': lgb}
    rule = leak_flags(keys)
    gap0, d0 = next_show(C, 1)
    gap30, d30 = next_show(C, 1800)
    gapp, dp = prev_show(C)
    variants = {
        'next 30m-24h x sign (основной)': bucket(gap0, d0),
        'first >=30m, <=24h x sign': bucket(gap30, d30),
        'next 30m-24h без знака (контроль)': bucket(gap0, d0, sign=False),
        'prev 30m-24h x sign (плацебо)': bucket(gapp, dp),
    }
    eps = 1e-9 * np.random.default_rng(0).random(n)
    res = {
        'rows': n,
        'feeds': int(len(np.unique(g))),
        'rows_by_bucket_main': np.bincount(variants['next 30m-24h x sign (основной)'], minlength=7).tolist(),
    }
    for bn, s_raw in bases.items():
        s0 = s_raw + eps
        s1 = s0 + rule
        gid, d = ndcg_per_feed(g, y, s0, cutoffs=(None,))
        n0 = d['ndcg']
        n1 = ndcg_per_feed(g, y, s1, cutoffs=(None,))[1]['ndcg']
        fold = gid % 5
        frow = g % 5
        r = {
            'ndcg_base': round(float(n0.mean()), 6),
            'ndcg_base_rule': round(float(n1.mean()), 6),
            'rule_gain': boot(n1 - n0),
        }
        for vn, b in variants.items():
            nb = int(b.max()) + 1
            out = np.empty(len(gid))
            picks = []
            tabs = []
            per_fold = {}
            for kf in range(5):
                tr = frow != kf
                a, c = calib(s0[tr], y[tr])
                p = 1 / (1 + np.exp(-(a * s0 + c)))
                L = lift(b[tr], y[tr], p[tr], nb)
                tabs.append(L.round(3).tolist())
                per = np.stack([ndcg_per_feed(g, y, s1 + w * L[b] / a, cutoffs=(None,))[1]['ndcg'] for w in W_GRID])
                wi = int(np.argmax(per[:, fold != kf].mean(1)))
                picks.append(W_GRID[wi])
                out[fold == kf] = per[wi, fold == kf]
                per_fold[kf] = per
            # вес, зафиксированный заранее (0.75 — выбор на OOF LightGBM 02.11), без подбора
            fixed = np.empty(len(gid))
            for kf in range(5):
                fixed[fold == kf] = per_fold[kf][W_GRID.index(0.75), fold == kf]
            r[vn] = {
                'cv_gain_over_rule': boot(out - n1),
                'w_picks': picks,
                'w0.75_gain_over_rule': boot(fixed - n1),
                'lift_fold0': tabs[0],
            }
            print(bn, vn, r[vn]['cv_gain_over_rule'], picks, 'w0.75', r[vn]['w0.75_gain_over_rule'], flush=True)
        res[bn] = r
    # по всему val — таблица лифтов для test (смесь)
    s0 = bases['blend'] + eps
    b = variants['next 30m-24h x sign (основной)']
    a, c = calib(s0, y)
    L = lift(b, y, 1 / (1 + np.exp(-(a * s0 + c))), 7)
    res['full_val_blend'] = {
        'a': float(a),
        'c': float(c),
        'lift': L.round(4).tolist(),
        'labels': ['none'] + [f'{gw}|{sg}' for gw in ('30m-6h', '6-24h') for sg in '+-0'],
    }
    print(json.dumps(res['full_val_blend']), flush=True)
    json.dump(res, open(OUT / 'val.json', 'w'), indent=1, ensure_ascii=False)


def test_mode(w):
    v = json.load(open(OUT / 'val.json'))['full_val_blend']
    a = v['a']
    L = np.array(v['lift'])
    C = cand('test')
    gap, d = next_show(C, 1)
    b = bucket(gap, d)
    out = C.select('feed_id', 'item_id').with_columns(
        pl.Series('bucket', b.astype(np.int8)), pl.Series('term', (w * L[b] / a).astype(np.float64))
    )
    out.write_parquet(OUT / 'test_term.parquet')
    ts = load('test', ['feed_id', 'timestamp']).sort('timestamp')
    pub = ts['feed_id'][: int(round(0.3 * ts.height))]
    x = out.with_columns(pl.col('feed_id').is_in(pub.implode()).alias('pub'), (pl.col('bucket') > 0).alias('has'))
    print(
        x.group_by('pub').agg(
            pl.len().alias('rows'),
            pl.col('has').mean().alias('rows_share'),
            pl.col('feed_id').filter(pl.col('has')).n_unique().alias('feeds_with'),
            pl.col('feed_id').n_unique().alias('feeds'),
        )
    )
    print(out.group_by('bucket').len().sort('bucket'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['val', 'test'])
    ap.add_argument('--w', type=float, default=0.75)
    a = ap.parse_args()
    val_mode() if a.mode == 'val' else test_mode(a.w)
