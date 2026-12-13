from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'deliveries/pgbdt'
D0, DL = 20702, 20716
ANCHOR_DAYS = (20712, 20713, 20714, 20715)
GAP = 8
WORLD_FRAC = 0.22
ND = DL - D0 + 1
HEAVY = [
    'feed_id',
    'user_id',
    'timestamp',
    'item_id',
    'category_id',
    'f1',
    'f2',
    'f3',
    'f4',
    'f5',
    'history__item_id',
    'history__category_id',
    'history__event_type',
]
FEATS = (
    ['imp', 'clk', 'ctr', 'imp_r', 'clk_r', 'ctr_r', 'imp3', 'since_last', 'first_ago', 'ndays']
    + ['wc_before', 'wc_after', 'wc_same_t']
    + [f'dn_f{i}' for i in range(1, 6)]
    + [f'dp_f{i}' for i in range(1, 6)]
    + [f'dl_f{i}' for i in range(1, 6)]
    + ['dt_next', 'dt_prev', 'wh_before', 'wh_after', 'wh_after_recent', 'wh_after_minpos', 'wh_feeds_after']
    + [
        'f1',
        'f2',
        'f3',
        'f4',
        'f5',
        'zf1',
        'zf2',
        'zf3',
        'zf4',
        'zf5',
        'cat',
        'catshare',
        'hcat',
        'hcat10',
        'logM',
        'logH',
        'anon',
        'in_own_hist',
    ]
)


def day_of(ts):
    return (np.asarray(ts, dtype=np.int64) + 3 * 3600) // 86400


def explode_feeds(d: pl.DataFrame, with_target: bool):
    """Candidate rows and history rows (numpy) of a feeds frame."""
    M = d['item_id'].list.len().to_numpy()
    H = d['history__item_id'].list.len().to_numpy()
    cand = {
        'feed': np.repeat(d['feed_id'].to_numpy().astype(np.int64), M),
        'user': np.repeat(d['user_id'].to_numpy().astype(np.int64), M),
        't': np.repeat(d['timestamp'].to_numpy().astype(np.int64), M),
        'item': d.select(pl.col('item_id').explode())['item_id'].to_numpy().astype(np.int64),
        'cat': d.select(pl.col('category_id').explode())['category_id'].to_numpy().astype(np.int64),
        'f': np.column_stack([d.select(pl.col(f'f{i}').explode())[f'f{i}'].to_numpy() for i in range(1, 6)]).astype(
            np.float32
        ),
        'M': M,
        'H': H,
    }
    if with_target:
        cand['y'] = d.select(pl.col('target').explode())['target'].to_numpy().astype(np.float32)
    hpos = np.concatenate([np.arange(h) for h in H]) if H.sum() else np.zeros(0, np.int64)
    dh = d.filter(pl.col('history__item_id').list.len() > 0)
    hist = {
        'feed': np.repeat(d['feed_id'].to_numpy().astype(np.int64), H),
        'user': np.repeat(d['user_id'].to_numpy().astype(np.int64), H),
        't': np.repeat(d['timestamp'].to_numpy().astype(np.int64), H),
        'item': dh.select(pl.col('history__item_id').explode())['history__item_id'].to_numpy().astype(np.int64),
        'cat': dh.select(pl.col('history__category_id').explode())['history__category_id'].to_numpy().astype(np.int64),
        'pos': hpos,
    }
    assert len(hist['item']) == len(hist['feed']) == len(hist['cat']), 'history explode mismatch'
    return cand, hist


def key(item, t):
    return (np.asarray(item, np.int64) << 32) | np.asarray(t, np.int64)


def count_range(sorted_keys, lo_keys, hi_keys):
    return np.searchsorted(sorted_keys, hi_keys, 'left') - np.searchsorted(sorted_keys, lo_keys, 'left')


def same_user_counts(q, w):
    """# rows of world w with the same named user and item as the query, before / after the query time."""
    pq = (q['user'] << 31) | q['item']
    pw = (w['user'] << 31) | w['item']
    allp, inv = np.unique(np.concatenate([pq, pw]), return_inverse=True)
    iq, iw = inv[: len(pq)], inv[len(pq) :]
    wk = np.sort(key(iw, w['t']))
    sb = count_range(wk, key(iq, 0), key(iq, q['t']))
    sa = count_range(wk, key(iq, q['t'] + 1), key(iq, (1 << 31) - 1))
    named = q['user'] > 0
    return np.where(named, sb, 0), np.where(named, sa, 0)


def world_features(q, wc, wh, exclude_same_user: bool):
    """q: query cand dict; wc / wh: world cand / hist dicts. Returns (n, k) features."""
    n = len(q['item'])
    X = np.zeros((n, 25), np.float32)
    o = np.lexsort((wc['t'], wc['item']))
    ck = key(wc['item'][o], wc['t'][o])
    cf = wc['f'][o]
    ct = wc['t'][o]
    qlo, qt, qhi = key(q['item'], 0), key(q['item'], q['t']), key(q['item'], (1 << 31) - 1)
    before = count_range(ck, qlo, qt)
    after = count_range(ck, key(q['item'], q['t'] + 1), qhi)
    same_t = count_range(ck, qt, key(q['item'], q['t'] + 1)) - 1
    if exclude_same_user:
        sb, sa = same_user_counts(q, wc)
        before, after = before - sb, after - sa
    X[:, 0], X[:, 1], X[:, 2] = np.log1p(before.clip(0)), np.log1p(after.clip(0)), np.log1p(same_t.clip(0))
    i_next = np.searchsorted(ck, key(q['item'], q['t'] + 1), 'left')
    i_prev = np.searchsorted(ck, qt, 'left') - 1
    i_last = np.searchsorted(ck, qhi, 'left') - 1
    L = len(ck)
    for col, idx, cond in ((3, i_next, None), (8, i_prev, None), (13, i_last, None)):
        ok = (idx >= 0) & (idx < L)
        idc = idx.clip(0, L - 1)
        ok &= (ck[idc] >> 32) == q['item']
        if col == 3:
            ok &= ct[idc] > q['t']
            X[:, 18] = np.where(ok, np.log1p((ct[idc] - q['t']).clip(0) / 3600), -1)
        elif col == 8:
            ok &= ct[idc] < q['t']
            X[:, 19] = np.where(ok, np.log1p((q['t'] - ct[idc]).clip(0) / 3600), -1)
        else:
            ok &= ct[idc] > q['t']
        X[:, col : col + 5] = np.where(ok[:, None], cf[idc] - q['f'], 0.0)

    oh = np.lexsort((wh['t'], wh['item']))
    hk = key(wh['item'][oh], wh['t'][oh])
    hpos = wh['pos'][oh]
    hb = count_range(hk, qlo, qt)
    ha = count_range(hk, key(q['item'], q['t'] + 1), qhi)
    if exclude_same_user:
        sb, sa = same_user_counts(q, wh)
        hb, ha = hb - sb, ha - sa
    X[:, 20], X[:, 21] = np.log1p(hb.clip(0)), np.log1p(ha.clip(0))

    recent = (hpos < 5).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(recent)])
    a_lo = np.searchsorted(hk, key(q['item'], q['t'] + 1), 'left')
    a_hi = np.searchsorted(hk, qhi, 'left')
    X[:, 22] = np.log1p(cs[a_hi] - cs[a_lo])
    minpos = np.full(n, 300, np.int64)
    has = a_hi > a_lo
    if has.any():
        idx = np.flatnonzero(has)
        starts = a_lo[idx]
        mins = np.minimum.reduceat(np.append(hpos, 300), np.stack([starts, a_hi[idx]], 1).ravel())[::2]
        minpos[idx] = mins
    X[:, 23] = np.log1p(minpos)
    X[:, 24] = np.log1p(count_range(ck, qlo, qhi))
    return X


class Stats:
    """Daily (imp, clk, imp_rand, clk_rand) of needed items over train days, cumulative."""

    def __init__(self, items: np.ndarray, rand_ids: pl.Series):
        self.items = items
        cnt = np.zeros((len(items), ND, 4), np.int32)
        t0 = time.time()
        for i, fp in enumerate(sorted(glob.glob(str(DATA / 'train/impressions/part-*.parquet')))):
            d = pl.read_parquet(fp, columns=['feed_id', 'timestamp', 'item_id', 'target'])
            isr = d['feed_id'].is_in(rand_ids).to_numpy()
            M = d['item_id'].list.len().to_numpy()
            it = d.select(pl.col('item_id').explode())['item_id'].to_numpy().astype(np.int64)
            tg = d.select(pl.col('target').explode())['target'].to_numpy().astype(np.int64)
            dd = np.repeat(day_of(d['timestamp'].to_numpy()) - D0, M)
            rr = np.repeat(isr, M)
            p = np.searchsorted(items, it).clip(0, len(items) - 1)
            hit = items[p] == it
            p, dd, tg, rr = p[hit], dd[hit], tg[hit], rr[hit]
            np.add.at(cnt, (p, dd, 0), 1)
            np.add.at(cnt, (p, dd, 1), tg)
            np.add.at(cnt, (p[rr], dd[rr], 2), 1)
            np.add.at(cnt, (p[rr], dd[rr], 3), tg[rr])
            if i % 64 == 0:
                print(f'  stats part {i} {time.time() - t0:.0f}s', flush=True)
        self.cum = np.cumsum(cnt, axis=1, dtype=np.int32)
        seen = cnt[:, :, 0] > 0
        del cnt
        dayidx = np.where(seen, np.arange(ND, dtype=np.int16)[None, :], np.int16(-1))
        self.last = np.maximum.accumulate(dayidx, axis=1).astype(np.int16)
        del dayidx
        first = np.where(seen.any(1), seen.argmax(1), 99)
        self.first = first.astype(np.int16)
        tot = self.cum[:, -1].sum(0)
        self.p0 = tot[1] / max(tot[0], 1)

    def feats(self, item, feed_day, last_day):
        p = np.searchsorted(self.items, item)
        L = (np.asarray(last_day) - D0).astype(np.int64)
        X = np.zeros((len(item), 10), np.float32)
        ok = L >= 0
        Lc = L.clip(0, ND - 1)
        c = np.where(ok[:, None], self.cum[p, Lc], 0)
        L3 = Lc - 3
        c3 = np.where((L3 >= 0)[:, None], self.cum[p, L3.clip(0)], 0)
        nd = (Lc + 1).astype(np.float32)
        X[:, 0] = np.log1p(c[:, 0] / nd)
        X[:, 1] = np.log1p(c[:, 1] / nd)
        X[:, 2] = np.log((c[:, 1] + 20 * self.p0) / (c[:, 0] + 20))
        X[:, 3] = np.log1p(c[:, 2] / nd)
        X[:, 4] = np.log1p(c[:, 3] / nd)
        X[:, 5] = np.log((c[:, 3] + 20 * self.p0) / (c[:, 2] + 20))
        X[:, 6] = np.log1p((c[:, 0] - c3[:, 0]) / 3.0)
        last = np.where(ok, self.last[p, Lc], -1)
        X[:, 7] = np.where(last >= 0, feed_day - (D0 + last), 99)
        fst = self.first[p].astype(np.int64)
        X[:, 8] = np.where((fst <= Lc) & ok, feed_day - (D0 + fst), -1)
        X[:, 9] = nd
        return X


def content_feats(q, hist):
    n = len(q['item'])
    X = np.zeros((n, 18), np.float32)
    M = q['M']
    code = np.repeat(np.arange(len(M)), M)
    X[:, 0:5] = q['f']
    cnt = np.bincount(code).astype(np.float64)
    for j in range(5):
        x = q['f'][:, j].astype(np.float64)
        mu = np.bincount(code, x) / cnt
        sd = np.sqrt(np.maximum(np.bincount(code, x * x) / cnt - mu * mu, 1e-12))
        X[:, 5 + j] = (x - mu[code]) / sd[code]
    X[:, 10] = q['cat']
    fc = code * 64 + q['cat']
    u, inv, c = np.unique(fc, return_inverse=True, return_counts=True)
    X[:, 11] = c[inv] / M[code]

    H = q['H']
    hcode = np.repeat(np.arange(len(H)), H)
    hk = hcode * 64 + hist['cat']
    uh, ch = np.unique(hk, return_counts=True)
    qk = code * 64 + q['cat']
    pidx = np.searchsorted(uh, qk).clip(0, max(len(uh) - 1, 0))
    X[:, 12] = np.where(uh[pidx] == qk, ch[pidx], 0) / np.maximum(H[code], 1) if len(uh) else 0
    r10 = hist['pos'] < 10
    uh10, ch10 = np.unique(hk[r10], return_counts=True)
    pidx = np.searchsorted(uh10, qk).clip(0, max(len(uh10) - 1, 0))
    X[:, 13] = np.where(uh10[pidx] == qk, ch10[pidx], 0) / np.maximum(np.minimum(H[code], 10), 1) if len(uh10) else 0
    X[:, 14] = np.log1p(M[code])
    X[:, 15] = np.log1p(H[code])
    X[:, 16] = q['user'] == 0
    hik = np.unique(hcode * 0 + hist['feed'] * 0 + (hist['feed'].astype(np.int64) << 32 | hist['item']))
    qik = q['feed'].astype(np.int64) << 32 | q['item']
    pidx = np.searchsorted(hik, qik).clip(0, max(len(hik) - 1, 0))
    X[:, 17] = (hik[pidx] == qik) if len(hik) else 0
    return X


def build_X(q, hist_own, wc, wh, stats, last_day, exclude_same_user):
    fd = day_of(q['t'])
    S = stats.feats(q['item'], fd, last_day if np.ndim(last_day) else np.full(len(fd), last_day))
    W = world_features(q, wc, wh, exclude_same_user)
    C = content_feats(q, hist_own)
    return np.nan_to_num(np.concatenate([S, W[:, :3], W[:, 3:18], W[:, 18:25], C], 1), nan=0.0, posinf=0.0, neginf=0.0)


def read_part(part):
    files = sorted(glob.glob(str(DATA / f'{part}/impressions/part-*.parquet')))
    cols = HEAVY + (['target'] if part == 'val' else [])
    return pl.concat([pl.read_parquet(fp, columns=cols) for fp in files])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-anchor', type=int, default=90000)
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rand = pl.read_parquet(ROOT / 'analysis/cache/train_rand_p.parquet').filter(pl.col('p') > 0.5)['feed_id']
    rng = np.random.default_rng(89)

    anc, wor = [], []
    for fp in sorted(glob.glob(str(DATA / 'train/impressions/part-*.parquet'))):
        d = pl.read_parquet(fp, columns=HEAVY + ['target']).filter(pl.col('feed_id').is_in(rand))
        d = d.filter(((pl.col('timestamp').cast(pl.Int64) + 3 * 3600) // 86400).is_in(list(ANCHOR_DAYS)))
        if d.height == 0:
            continue
        u = rng.random(d.height)
        wor.append(d.filter(pl.Series(u < WORLD_FRAC)))
        anc.append(d.filter(pl.col('target').list.sum() > 0))
    anc, wor = pl.concat(anc), pl.concat(wor)
    if anc.height > args.n_anchor:
        anc = anc.sample(args.n_anchor, seed=89)
    print(f'anchors {anc.height} world {wor.height} {time.time() - t0:.0f}s', flush=True)

    val, test = read_part('val'), read_part('test')
    aq, ah = explode_feeds(anc, True)
    wc, wh = explode_feeds(wor, False)
    vq, vh = explode_feeds(val, True)
    tq, th = explode_feeds(test, False)
    need = np.unique(np.concatenate([aq['item'], vq['item'], tq['item']]))
    print(f'needed items {len(need)} {time.time() - t0:.0f}s', flush=True)
    sc = OUT / 'stats_cache.npz'
    if sc.exists():
        stats = Stats.__new__(Stats)
        z = np.load(sc)
        assert np.array_equal(z['items'], need)
        stats.items, stats.cum, stats.last, stats.first, stats.p0 = (
            z['items'],
            z['cum'],
            z['last'],
            z['first'],
            float(z['p0']),
        )
    else:
        stats = Stats(need, rand)
        np.savez(sc, items=stats.items, cum=stats.cum, last=stats.last, first=stats.first, p0=stats.p0)
    print(f'stats done {time.time() - t0:.0f}s', flush=True)

    Xa = build_X(aq, ah, wc, wh, stats, day_of(aq['t']) - GAP, True)
    ya, ga = aq['y'], aq['M']
    print(f'anchor X {Xa.shape} {time.time() - t0:.0f}s; mean {np.round(Xa.mean(0)[:25], 2)}', flush=True)
    hold = rng.random(len(ga)) < 0.1
    hr = np.repeat(hold, ga)
    dtr = lgb.Dataset(Xa[~hr], ya[~hr], group=ga[~hold], feature_name=FEATS)
    dho = lgb.Dataset(Xa[hr], ya[hr], group=ga[hold], reference=dtr)
    params = dict(
        objective='lambdarank',
        metric='ndcg',
        eval_at=[200],
        learning_rate=0.03,
        num_leaves=31,
        min_data_in_leaf=400,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=20.0,
        lambdarank_truncation_level=200,
        verbose=-1,
        num_threads=8,
        seed=89,
    )
    bst = lgb.train(params, dtr, 4000, valid_sets=[dho], callbacks=[lgb.early_stopping(150), lgb.log_evaluation(100)])
    bst.save_model(str(OUT / 'pgbdt.txt'))
    imp = sorted(zip(bst.feature_importance('gain'), FEATS), reverse=True)[:20]
    print('top gain:', [(n, round(g / 1e3)) for g, n in imp], flush=True)

    for suf, last in (('val', DL), ('val_k4', DL - 4), ('val_k7', DL - 7)):
        Xv = build_X(vq, vh, vq, vh, stats, last, False)
        s = bst.predict(Xv, num_iteration=bst.best_iteration)
        pl.DataFrame({'feed_id': vq['feed'], 'item_id': vq['item'], 'score': s}).write_parquet(
            OUT / f'pgbdt_{suf}.parquet'
        )
        print(f'  {suf} written {time.time() - t0:.0f}s', flush=True)
    Xt = build_X(tq, th, tq, th, stats, DL, False)
    s = bst.predict(Xt, num_iteration=bst.best_iteration)
    pl.DataFrame({'feed_id': tq['feed'], 'item_id': tq['item'], 'score': s}).write_parquet(OUT / 'pgbdt_test.parquet')
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
