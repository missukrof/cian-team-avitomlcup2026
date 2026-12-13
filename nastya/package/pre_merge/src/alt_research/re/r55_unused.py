import os
import sys, glob, json, time, numpy as np, polars as pl
from pathlib import Path
from multiprocessing import get_context

D = os.environ.get('AVITO_RAW', 'data/competition')
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


COLS = [
    'feed_id',
    'timestamp',
    'user_id',
    'item_id',
    'item_id__embedding_idx',
    'history__item_id',
    'history__item_id__embedding_idx',
    'history__event_type',
]
PUB_TS = 1790497920


def load(part):
    cols = COLS + (['target'] if part == 'val' else [])
    d = pl.concat([pl.read_parquet(f, columns=cols) for f in sorted(glob.glob(f'{D}/{part}/impressions/*.parquet'))])
    d = d.with_columns(
        pl.col('feed_id').cast(pl.Int64),
        pl.col('timestamp').cast(pl.Int64),
        pl.when(pl.col('user_id') == 0)
        .then(-pl.col('feed_id').cast(pl.Int64))
        .otherwise(pl.col('user_id').cast(pl.Int64))
        .alias('uk'),
    )
    cc = ['item_id', 'item_id__embedding_idx'] + (['target'] if part == 'val' else [])
    cand = (
        d.select('feed_id', 'timestamp', 'uk', *cc)
        .explode(cc)
        .rename({'item_id': 'it', 'item_id__embedding_idx': 'e'})
        .with_columns(pl.col('it').cast(pl.Int64), pl.col('e').cast(pl.Int64))
        .with_row_index('row')
    )
    hc = ['history__item_id', 'history__item_id__embedding_idx', 'history__event_type']
    hist = (
        d.select('feed_id', 'timestamp', 'uk', *hc)
        .explode(hc)
        .drop_nulls('history__item_id')
        .rename({'history__item_id': 'it', 'history__item_id__embedding_idx': 'e', 'history__event_type': 'typ'})
        .with_columns(pl.col('it').cast(pl.Int64), pl.col('e').cast(pl.Int64))
        .with_row_index('hrow')
    )
    return cand, hist


def scan_train(args):
    f, miss_path = args
    miss = pl.Series(np.load(miss_path))
    d = pl.read_parquet(
        f,
        columns=[
            'timestamp',
            'item_id',
            'item_id__embedding_idx',
            'history__item_id',
            'history__item_id__embedding_idx',
        ],
    )
    c = d.select('timestamp', pl.col('item_id').alias('it'), pl.col('item_id__embedding_idx').alias('e')).explode(
        ['it', 'e']
    )
    g = c.group_by('it').agg(pl.col('timestamp').min().alias('t0'), pl.len().alias('n'), pl.col('e').max().alias('e'))
    h = (
        d.select(pl.col('history__item_id').alias('it'), pl.col('history__item_id__embedding_idx').alias('e'))
        .explode(['it', 'e'])
        .filter((pl.col('e') >= 0) & pl.col('it').is_in(miss))
        .unique('it')
    )
    return g, h


def open_emb_memmap(part):
    emb_dir = Path(D) / part / 'item_embeddings'
    with (emb_dir / 'data.meta').open('r', encoding='utf-8') as fh:
        shape = tuple(json.load(fh)['shape'])
    return np.memmap(str(emb_dir / 'data.memmap'), dtype=np.int8, mode='r', shape=shape)


def unit(x):
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def main():
    BUNDLE, W_DIR = sys.argv[1], Path(sys.argv[2])
    W_DIR.mkdir(parents=True, exist_ok=True)
    P = {p: load(p) for p in ('val', 'test')}
    for p, (c, h) in P.items():
        log(
            f'{p}: cand {c.height} hist events {h.height}, hist eidx -1 share {(h["e"] < 0).mean():.4f}, cand eidx -1 share {(c["e"] < 0).mean():.5f}'
        )
    miss = np.unique(
        np.concatenate(
            [P[p][1].filter(pl.col('e') < 0)['it'].to_numpy() for p in P]
            + [P[p][0].filter(pl.col('e') < 0)['it'].to_numpy() for p in P]
        )
    )
    np.save(W_DIR / 'miss.npy', miss)
    log(f'distinct item ids without embedding in val/test events: {len(miss)}')

    tp = W_DIR / 'train_items.parquet'
    th = W_DIR / 'train_miss_eidx.parquet'
    if not tp.exists():
        files = sorted(glob.glob(f'{D}/train/impressions/*.parquet'))
        with get_context('spawn').Pool(20) as pool:
            res = pool.map(scan_train, [(f, str(W_DIR / 'miss.npy')) for f in files], chunksize=4)
        g = pl.concat([r[0] for r in res]).group_by('it').agg(pl.col('t0').min(), pl.col('n').sum(), pl.col('e').max())
        h = pl.concat([r[1] for r in res]).unique('it')
        g.write_parquet(tp)
        h.write_parquet(th)
        del res
    g = pl.read_parquet(tp).with_columns(pl.col('it').cast(pl.Int64), pl.col('e').cast(pl.Int64))
    h = pl.read_parquet(th).with_columns(pl.col('it').cast(pl.Int64), pl.col('e').cast(pl.Int64))
    log(f'train items shown {g.height}')

    it = g['it'].to_numpy()
    t0 = g['t0'].to_numpy()

    def rk(x):
        ord_i = np.argsort(x, kind='mergesort')
        res = np.empty(len(ord_i), dtype=np.float64)
        res[ord_i] = np.arange(len(ord_i), dtype=np.float64)
        return res

    day0 = t0.min() // 86400
    late = (t0 // 86400) >= day0 + 3
    log(
        f'6: Spearman(item_id, first shown ts) all {np.corrcoef(rk(it), rk(t0))[0, 1]:.3f} | first shown >= day 3 {np.corrcoef(rk(it[late]), rk(t0[late]))[0, 1]:.3f}'
        f' | Spearman(item_id, train eidx) {np.corrcoef(rk(it[g["e"].to_numpy() >= 0]), rk(g["e"].to_numpy()[g["e"].to_numpy() >= 0]))[0, 1]:.3f}'
    )
    for q in (0.1, 0.5, 0.9):
        pass
    qs = np.quantile(it, [0.1, 0.5, 0.9])
    log('6: item_id deciles 10/50/90 % ' + ' '.join(f'{q:.0f}' for q in qs))
    for p in P:
        c = P[p][0]
        log(
            f'6: {p} candidate item_id 10/50/90 % '
            + ' '.join(f'{q:.0f}' for q in np.quantile(c['it'].to_numpy(), [0.1, 0.5, 0.9]))
        )
    shown = set()
    SIG = {}

    vc = P['val'][0].with_columns(((pl.col('timestamp') + 10800) // 86400).alias('day'))
    ctr = float(vc['target'].mean())
    A = 20.0

    def s1(n, c):
        return np.log((c + A * ctr) / (n + A)) - np.log(ctr)

    tot = vc.group_by('it').agg(pl.len().alias('n'), pl.col('target').sum().alias('c'))
    own = vc.group_by('it', 'uk').agg(pl.len().alias('no'), pl.col('target').sum().alias('co'))
    days = sorted(vc['day'].unique().to_list())
    byday = vc.group_by('it', 'day').agg(pl.len().alias('n'), pl.col('target').sum().alias('c'))
    ownday = vc.group_by('it', 'uk', 'day').agg(pl.len().alias('n'), pl.col('target').sum().alias('c'))
    v = vc.join(tot, on='it', how='left').join(own, on=['it', 'uk'], how='left').sort('row')
    nL = (v['n'] - v['no']).to_numpy().astype(float)
    cL = (v['c'] - v['co']).to_numpy().astype(float)
    nP = np.zeros(v.height)
    cP = np.zeros(v.height)
    vday = v['day'].to_numpy()
    for dd in days:
        a = byday.filter(pl.col('day') == dd).select('it', pl.col('n').alias('nd'), pl.col('c').alias('cd'))
        b = ownday.filter(pl.col('day') == dd).select('it', 'uk', pl.col('n').alias('od'), pl.col('c').alias('oc'))
        j = (
            v.select('row', 'it', 'uk')
            .join(a, on='it', how='left')
            .join(b, on=['it', 'uk'], how='left')
            .sort('row')
            .fill_null(0)
        )
        m = vday > dd
        nP += m * (j['nd'] - j['od']).to_numpy()
        cP += m * (j['cd'] - j['oc']).to_numpy()
    SIG['val'] = {'s1L': s1(nL, cL), 's1P': s1(nP, cP)}
    tc = P['test'][0].join(tot, on='it', how='left').sort('row').fill_null(0)
    SIG['test'] = {'s1L': s1(tc['n'].to_numpy().astype(float), tc['c'].to_numpy().astype(float))}
    SIG['test']['s1P'] = SIG['test']['s1L']
    log(
        f'1: val CTR {ctr:.4f}; covered rows val L {np.mean(nL > 0):.4f} P {np.mean(nP > 0):.4f} | test {np.mean(tc["n"].to_numpy() > 0):.4f}'
    )

    for p in P:
        c, hh = P[p]
        for tag, flt in (('any', None), ('t1', pl.col('typ') == 1)):
            e = hh if flt is None else hh.filter(flt)
            fu = e.group_by('it', 'uk').agg(pl.col('timestamp').min().alias('ft'))
            U = fu.group_by('it').agg(pl.len().alias('U'))
            keys = np.sort((fu['it'].to_numpy().astype(np.int64) << 31) | fu['ft'].to_numpy().astype(np.int64))
            j = (
                c.select('row', 'it', 'uk', 'timestamp')
                .join(U, on='it', how='left')
                .join(fu, on=['it', 'uk'], how='left')
                .sort('row')
            )
            itn = j['it'].to_numpy().astype(np.int64)
            ts = j['timestamp'].to_numpy().astype(np.int64)
            cnt_c = np.searchsorted(keys, (itn << 31) | ts, 'right') - np.searchsorted(keys, itn << 31, 'left')
            ftown = j['ft'].fill_null(1 << 40).to_numpy()
            ownm = (j['ft'].is_not_null()).to_numpy()
            cnt_a = j['U'].fill_null(0).to_numpy() - ownm
            cnt_c = cnt_c - (ftown <= ts)
            SIG[p][f's2_{tag}_all'] = np.log1p(np.maximum(cnt_a, 0))
            SIG[p][f's2_{tag}_c'] = np.log1p(np.maximum(cnt_c, 0))
        log(
            f'2: {p} covered rows any/all {np.mean(SIG[p]["s2_any_all"] > 0):.4f} any/causal {np.mean(SIG[p]["s2_any_c"] > 0):.4f} '
            f't1/all {np.mean(SIG[p]["s2_t1_all"] > 0):.4f} t1/causal {np.mean(SIG[p]["s2_t1_c"] > 0):.4f}'
        )

    MM = {p: open_emb_memmap(p) for p in ('train', 'val', 'test')}
    tmap = pl.concat([g.filter(pl.col('e') >= 0).select('it', 'e'), h.select('it', 'e')]).unique('it')
    for p in P:
        c, hh = P[p]
        other = 'test' if p == 'val' else 'val'
        own_map = pl.concat(
            [c.filter(pl.col('e') >= 0).select('it', 'e'), hh.filter(pl.col('e') >= 0).select('it', 'e')]
        ).unique('it')
        oc, oh = P[other]
        oth_map = pl.concat(
            [oc.filter(pl.col('e') >= 0).select('it', 'e'), oh.filter(pl.col('e') >= 0).select('it', 'e')]
        ).unique('it')
        mi = (
            hh.filter(pl.col('e') < 0)
            .select('hrow', 'feed_id', 'it')
            .join(own_map.rename({'e': 'e_own'}), on='it', how='left')
            .join(oth_map.rename({'e': 'e_oth'}), on='it', how='left')
            .join(tmap.rename({'e': 'e_tr'}), on='it', how='left')
        )
        src = np.where(
            mi['e_own'].is_not_null(),
            0,
            np.where(mi['e_oth'].is_not_null(), 1, np.where(mi['e_tr'].is_not_null(), 2, 3)),
        )
        log(
            f'4: {p} missing events {mi.height}: recovered own part {np.mean(src == 0):.3f} other part {np.mean(src == 1):.3f} train {np.mean(src == 2):.3f} none {np.mean(src == 3):.3f}'
        )
        vec = np.zeros((mi.height, 128), np.float32)
        ok = src < 3
        for k, (col, tab) in enumerate((('e_own', p), ('e_oth', other), ('e_tr', 'train'))):
            m = src == k
            if m.any():
                idx = mi[col].to_numpy()[m].astype(np.int64)
                o = np.argsort(idx)
                vv = np.empty((m.sum(), 128), np.float32)
                vv[o] = unit(np.asarray(MM[tab][idx[o]]))
                vec[m] = vv
        rec_feed = mi['feed_id'].to_numpy()[ok]
        rec_vec = vec[ok]
        ordr = np.argsort(rec_feed, kind='stable')
        rec_feed = rec_feed[ordr]
        rec_vec = rec_vec[ordr]
        ufe, st = np.unique(rec_feed, return_index=True)
        en = np.r_[st[1:], len(rec_feed)]
        hv = (
            hh.filter(pl.col('e') >= 0).select('feed_id', 'e').sort('feed_id', maintain_order=True)
            if False
            else hh.filter(pl.col('e') >= 0).select('feed_id', 'e')
        )
        hf = hv['feed_id'].to_numpy()
        he = hv['e'].to_numpy()
        oh_ = np.argsort(hf, kind='stable')
        hf = hf[oh_]
        he = he[oh_]
        cf = c['feed_id'].to_numpy()
        ce = c['e'].to_numpy()
        oc_ = np.argsort(cf, kind='stable')
        d4 = np.zeros(c.height)
        mr = np.zeros(c.height)
        cfs = cf[oc_]
        mm = MM[p]
        for f, a, b in zip(ufe, st, en):
            ca, cb = np.searchsorted(cfs, f, 'left'), np.searchsorted(cfs, f, 'right')
            rows = oc_[ca:cb]
            cev = ce[rows]
            good = cev >= 0
            if not good.any():
                continue
            cv = unit(np.asarray(mm[np.sort(cev[good])]))[np.argsort(np.argsort(cev[good]))]
            r = (cv @ rec_vec[a:b].T).max(1)
            ha, hb = np.searchsorted(hf, f, 'left'), np.searchsorted(hf, f, 'right')
            av = (cv @ unit(np.asarray(mm[np.sort(he[ha:hb])])).T).max(1) if hb > ha else np.full(len(r), -1.0)
            d4[rows[good]] = np.maximum(r - av, 0)
            mr[rows[good]] = r
        SIG[p]['s4'] = d4
        log(
            f'4: {p} feeds with recovered events {len(ufe)}, rows d > 0 {np.mean(d4 > 0):.4f}, mean d | d > 0 {d4[d4 > 0].mean() if (d4 > 0).any() else 0:.4f}'
        )

    trained = g['it']
    for p in P:
        c = P[p][0]
        j = (
            c.select('row', 'feed_id', 'it')
            .with_columns(
                (
                    (pl.col('it').rank('average').over('feed_id') - 1) / (pl.len().over('feed_id') - 1).clip(1) - 0.5
                ).alias('r'),
                pl.col('it').is_in(trained).not_().alias('cold'),
            )
            .sort('row')
        )
        SIG[p]['s6'] = j['r'].to_numpy()
        SIG[p]['cold'] = j['cold'].to_numpy().astype(float)
        log(f'6: {p} train-cold rows {SIG[p]["cold"].mean():.3f}')
    for p in P:
        c = P[p][0]
        out = pl.DataFrame(
            {
                'feed_id': c['feed_id'],
                'item_id': c['it'],
                'timestamp': c['timestamp'],
                **{k: np.asarray(v, np.float32) for k, v in SIG[p].items()},
            }
        )
        out.write_parquet(W_DIR / f'sig_{p}.parquet')
    log('signals written')
    judge(BUNDLE, W_DIR)


def judge(BUNDLE, W_DIR, mode='all'):
    Z = np.load(BUNDLE)
    code = Z['code'].astype(np.int64)
    t = Z['t'].astype(float)
    keep = Z['keep']
    Mf = Z['M']
    n = len(Z['fid'])
    cnt = np.bincount(code, minlength=n)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    npos = np.bincount(code, t, minlength=n).astype(int)
    cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
    tie = np.random.default_rng(0).random(len(code))
    RG = ('fresh', 'pub', 'priv')
    W = {rg: Z[f'W_{rg}'] for rg in RG}
    halves = [Z['h0'], Z['h1'], Z['h2']]
    SIDES = [hh for x in halves for hh in (x, ~x)]
    K = pl.DataFrame(
        {'feed_id': Z['ek_feed'].astype(np.int64), 'item_id': Z['ek_item'].astype(np.int64)}
    ).with_row_index('_r')
    sv = pl.read_parquet(W_DIR / 'sig_val.parquet').unique(['feed_id', 'item_id'], keep='first')
    J = K.join(sv, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert J['s1L'].null_count() == 0
    st = pl.read_parquet(W_DIR / 'sig_test.parquet')
    pub = (st['timestamp'] <= PUB_TS).to_numpy()

    def ndcg(x):
        o = np.lexsort((tie, -x, code))
        r = np.arange(len(code)) - start[code[o]]
        return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]

    def zf(x):
        x = x.astype(float)
        mu = np.bincount(code, x, minlength=n) / cnt
        sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
        return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)

    def wm(x, rg, m=None):
        w = W[rg] if m is None else W[rg] * m
        return float((x * w).sum() / w.sum())

    def wse(d, rg):
        w = W[rg]
        m = keep
        ww = w[m] / w[m].sum()
        mu = (d[m] * ww).sum()
        return float(np.sqrt(((d[m] - mu) ** 2 * ww**2).sum()))

    LONG = (Mf[code] > 120).astype(float)
    LAY = np.maximum(Z['f5'].astype(float), 0)
    S10 = {
        rg: zf(Z[f'b96_{rg}']) + 0.3 * LAY + 0.05 * zf(Z[f'e10j_{rg}']) + 0.2 * LONG * zf(Z[f'e11j_{rg}']) for rg in RG
    }
    N10 = {rg: ndcg(S10[rg]) for rg in RG}
    log('alt10 levels: ' + ' '.join(f'{rg} {wm(N10[rg], rg):.5f}' for rg in RG))
    col = lambda k: J[k].to_numpy().astype(float)

    def fam(name, layers, tcov):
        opts = {'nothing': {rg: np.zeros(n) for rg in RG}}
        for k, x in layers.items():
            opts[k] = {rg: ndcg(S10[rg] + x) - N10[rg] for rg in RG}
        for k in layers:
            d = opts[k]
            print(
                f'    {k:22s} '
                + ' | '.join(
                    f'{rg} {wm(d[rg], rg):+.5f}±{wse(d[rg], rg):.5f} ({sum(wm(d[rg], rg, hh) > 0 for hh in SIDES)}/6)'
                    for rg in RG
                ),
                flush=True,
            )
        reads = {rg: [] for rg in RG}
        picks = []
        for i, sd in enumerate(SIDES):
            k = max(opts, key=lambda o: 0.3 * wm(opts[o]['pub'], 'pub', sd) + 0.7 * wm(opts[o]['priv'], 'priv', sd))
            picks.append(k)
            for rg in RG:
                reads[rg].append(wm(opts[k][rg], rg, SIDES[i ^ 1]))
        kb = max(opts, key=lambda o: 0.3 * wm(opts[o]['pub'], 'pub') + 0.7 * wm(opts[o]['priv'], 'priv'))
        d = opts[kb]
        zs = {rg: (wm(d[rg], rg) / wse(d[rg], rg) if kb != 'nothing' else 0.0) for rg in ('pub', 'priv')}
        ok = all(np.mean(reads[rg]) > 0 and sum(r > 0 for r in reads[rg]) >= 4 for rg in ('pub', 'priv')) and all(
            zs[rg] >= 2 for rg in zs
        )
        print(
            f'  HONEST {name}: '
            + ' | '.join(f'{rg} {np.mean(reads[rg]):+.5f} ({sum(r > 0 for r in reads[rg])}/6)' for rg in RG)
            + f' | picks {picks} | all-data pick {kb} z pub {zs["pub"]:.2f} priv {zs["priv"]:.2f} | {tcov} -> {"PASS (check fidelity)" if ok else "not passed"}',
            flush=True,
        )

    def cov(kv, kt):
        a = np.mean(col(kv) != 0)
        b = st[kt].to_numpy()
        return f'coverage val {a:.4f} test Public {np.mean(b[pub] != 0):.4f} Private {np.mean(b[~pub] != 0):.4f}'

    if mode == 'raw2':
        print("== 2b (post-hoc form, R55b): other users' histories, RAW layer lam * log1p(count)")
        fam(
            '2b',
            {
                f'{v}@{l}': l * col(v)
                for v in ('s2_any_all', 's2_any_c', 's2_t1_all', 's2_t1_c')
                for l in (0.05, 0.1, 0.2, 0.3)
            },
            cov('s2_any_all', 's2_any_all'),
        )
        for v in ('s2_t1_all', 's2_any_all'):
            x = col(v)
            m = x > 0
            print(
                f'  {v}: val CTR of rows with count > 0 {t[m].mean():.4f} vs 0 {t[~m].mean():.4f}; mean alt10 within-feed z (pub) of covered rows {zf(S10["pub"])[m].mean():+.3f}',
                flush=True,
            )
        log('done')
        return
    print('== 1: val labels as item stats (raw log-odds layer)')
    fam('1', {f'{v}@{l}': l * col(v) for v in ('s1L', 's1P') for l in (0.1, 0.2, 0.3, 0.5)}, cov('s1P', 's1P'))
    print("== 2: other users' histories (z of log1p count)")
    fam(
        '2',
        {
            f'{v}@{l}': l * zf(col(v))
            for v in ('s2_any_all', 's2_any_c', 's2_t1_all', 's2_t1_c')
            for l in (0.05, 0.1, 0.2)
        },
        cov('s2_any_all', 's2_any_all'),
    )
    print('== 4: recovered history embeddings (d = max(0, maxcos rec - maxcos visible))')
    fam('4', {f's4@{l}': l * col('s4') for l in (-1, -0.5, 0.5, 1, 2)}, cov('s4', 's4'))
    print('== 6: item_id rank within feed')
    cold = col('cold')
    fam(
        '6',
        {
            f'{g}@{l}': l * col('s6') * (cold if g == 'cold' else 1.0)
            for g in ('all', 'cold')
            for l in (-0.2, -0.1, 0.1, 0.2)
        },
        cov('s6', 's6'),
    )
    log('done')


if __name__ == '__main__':
    if len(sys.argv) > 3:
        judge(sys.argv[1], Path(sys.argv[2]), 'raw2' if sys.argv[3] == 'raw2' else 'all')
    else:
        main()
