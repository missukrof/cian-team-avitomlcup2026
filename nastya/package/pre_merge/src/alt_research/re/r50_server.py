import glob, sys, time, json, numpy as np, polars as pl
from multiprocessing import get_context

DATA, B1, B2, OUT = sys.argv[1:5]
T0 = time.time()
log = lambda s: print(f'[{time.time() - T0:6.0f}s] {s}', flush=True)
COLS = [
    'feed_id',
    'category_id',
    'f3',
    'f5',
    'item_id',
    'item_id__embedding_idx',
    'history__category_id',
    'history__item_id__embedding_idx',
]


def feats(args):
    part, path = args
    E = np.memmap(f'{DATA}/{part}/item_embeddings/data.memmap', dtype=np.int8, mode='r').reshape(-1, 128)
    df = pl.read_parquet(path, columns=COLS)
    R = {k: [] for k in ('feed_id', 'item_id', 'sim', 'simq', 'catn', 'hl', 'noemb', 'f3', 'f5')}
    for r in df.iter_rows(named=True):
        cat = np.asarray(r['category_id'], np.int64)
        ci = np.asarray(r['item_id__embedding_idx'], np.int64)
        M = len(cat)
        hi = np.asarray(r['history__item_id__embedding_idx'], np.int64)
        hc = np.asarray(r['history__category_id'], np.int64)
        sim = np.zeros(M, np.float32)
        if len(hi) and (hi >= 0).any():
            ce = E[np.maximum(ci, 0)].astype(np.float32) / 256.0
            he = E[hi[hi >= 0]].astype(np.float32) / 256.0
            sim = (ce @ he.T).max(1)
        simq = (np.argsort(np.argsort(sim)) + 0.5) / M
        catn = (cat[:, None] == hc[None, :]).sum(1) if len(hc) else np.zeros(M, np.int64)
        R['feed_id'].append(np.full(M, r['feed_id'], np.int64))
        R['item_id'].append(np.asarray(r['item_id'], np.int64))
        R['sim'].append(sim)
        R['simq'].append(simq.astype(np.float32))
        R['catn'].append(catn.astype(np.int32))
        R['hl'].append(np.full(M, len(hi), np.int32))
        R['noemb'].append((ci < 0).astype(np.int8))
        R['f3'].append(np.asarray(r['f3'], np.float32))
        R['f5'].append(np.asarray(r['f5'], np.float32))
    return {k: np.concatenate(v) for k, v in R.items()}


def table(part):
    with get_context('spawn').Pool(24) as p:
        res = p.map(feats, [(part, f) for f in sorted(glob.glob(f'{DATA}/{part}/impressions/*.parquet'))])
    return pl.DataFrame({k: np.concatenate([r[k] for r in res]) for k in res[0]})


if __name__ == '__main__':
    Z = np.load(B1)
    Zm = np.load(B2)
    K = pl.DataFrame({'feed_id': Z['ek_feed'], 'item_id': Z['ek_item']}).with_row_index('_r')
    fv = K.join(table('val'), on=['feed_id', 'item_id'], how='left').sort('_r')
    assert fv['sim'].null_count() == 0
    log('val features')
    ft = table('test')
    ft.write_parquet(f'{OUT}/r50_test_feats.parquet')
    log(f'test features {ft.height}')
    code = Z['code'].astype(np.int64)
    t = Z['t'].astype(float)
    keep = Z['keep']
    dayA = Z['dayA']
    Mf = Z['M']
    n = len(Z['fid'])
    cnt = np.bincount(code, minlength=n)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    npos = np.bincount(code, t, minlength=n).astype(int)
    cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]
    tie = np.random.default_rng(0).random(len(code))
    RG = ('fresh', 'pub', 'priv')
    W = {rg: Z[f'W_{rg}'] for rg in RG}
    SIDES = [h for hh in (Z['h0'], Z['h1'], Z['h2']) for h in (hh, ~hh)]
    P_ = np.flatnonzero(t > 0)
    pr = np.repeat(np.arange(len(P_)), cnt[code[P_]])
    rr = np.concatenate([np.arange(start[code[p]], start[code[p]] + cnt[code[p]]) for p in P_])
    pp = P_[pr]
    fp = code[P_]

    def ndcg(x):
        a, b = x[rr], x[pp]
        ahead = (a > b) | ((a == b) & (tie[rr] < tie[pp]))
        return np.bincount(fp, 1 / np.log2(np.bincount(pr, ahead, minlength=len(P_)) + 2), minlength=n) / cs[npos]

    def zf(x):
        x = x.astype(float)
        mu = np.bincount(code, x, minlength=n) / cnt
        sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
        return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)

    def wm(x, rg, m=None):
        w = W[rg] if m is None else W[rg] * m
        return float((x * w).sum() / max(w.sum(), 1e-12))

    def wse(d, rg, m=None):
        w = W[rg] * keep * (1 if m is None else m)
        ww = w / max(w.sum(), 1e-12)
        mu = (d * ww).sum()
        return float(np.sqrt(((d - mu) ** 2 * ww**2).sum()))

    def show(name, d):
        log(
            f'  {name:26s} '
            + ' | '.join(
                f'{rg} {wm(d[rg], rg):+.5f}±{wse(d[rg], rg):.5f} (A {wm(d[rg], rg, dayA):+.5f} B {wm(d[rg], rg, ~dayA):+.5f}; '
                f'{sum(wm(d[rg], rg, h) > 0 for h in SIDES)}/6)'
                for rg in RG
            )
        )

    LONG = (Mf[code] > 120).astype(float)
    LAY = Z['f5'].astype(float)
    S10 = {
        rg: zf(Z[f'b96_{rg}'])
        + 0.3 * np.maximum(LAY, 0)
        + 0.05 * zf(Z[f'e10j_{rg}'])
        + 0.2 * LONG * zf(Z[f'e11j_{rg}'])
        for rg in RG
    }
    N10 = {rg: ndcg(S10[rg]) for rg in RG}
    log('alt10 ' + ' '.join(f'{rg} {wm(N10[rg], rg):.5f}' for rg in RG))

    hl = fv['hl'].to_numpy()
    f3 = fv['f3'].to_numpy()
    f5 = fv['f5'].to_numpy()
    log(
        f'f5 layer: share < 0 {np.mean(LAY < 0):.4f}, quantiles of negatives {np.quantile(LAY[LAY < 0], [0.01, 0.1, 0.5, 0.9]).round(3).tolist()}'
    )
    SIG = {
        'skipmem': Z['skip'] < 0,
        'f5neg<=-1': LAY <= -1.0,
        'f5neg<=-0.5': LAY <= -0.5,
        'newcat_h100': (fv['catn'].to_numpy() == 0) & (hl >= 100),
        'farsim10_h50': (fv['simq'].to_numpy() <= 0.10) & (hl >= 50),
        'f3floor': f3 <= f3.min() + 1e-6,
        'noemb': fv['noemb'].to_numpy() > 0,
        'f5floor': f5 <= f5.min() + 1e-6,
    }
    rk = np.empty(len(code))
    o = np.lexsort((tie, -S10['pub'], code))
    rk[o] = (np.arange(len(code)) - start[code[o]]) / cnt[code[o]]
    dec = np.minimum((rk * 10).astype(int), 9)
    m = keep[code]
    log('== DEM: CTR of rows with the signal vs others, overall and in alt10 rank deciles 1-3 (pub order)')
    for k, s in SIG.items():
        row = [
            f'share {s[m].mean():.4f}',
            f'CTR {t[m & s].mean() if (m & s).any() else 0:.4f} vs {t[m & ~s].mean():.4f}',
        ]
        for d_ in range(3):
            a = m & s & (dec == d_)
            b = m & ~s & (dec == d_)
            row.append(f'dec{d_ + 1} {t[a].mean() if a.any() else float("nan"):.4f} (n {a.sum()}) vs {t[b].mean():.4f}')
        log(f'  {k:14s} ' + ' | '.join(row))
    log(
        f'  reference: CTR of alt10 bottom half {t[m & (dec >= 5)].mean():.4f}, deciles 9-10 {t[m & (dec >= 8)].mean():.4f}'
    )
    DEM = {}
    for k, s in SIG.items():
        DEM[k] = d = {rg: ndcg(S10[rg] - 1000.0 * s) - N10[rg] for rg in RG}
        show(f'HARD {k}', d)
    for k in ('skipmem', 'f5neg<=-1', 'newcat_h100'):
        d = {rg: ndcg(S10[rg] - 1.0 * SIG[k]) - N10[rg] for rg in RG}
        show(f'soft-1z {k}', d)

    def obj(d, sd):
        return 0.3 * wm(d['pub'], 'pub', sd) + 0.7 * wm(d['priv'], 'priv', sd)

    def recipe_dem(sd):
        chosen = []
        while True:
            cur = sum((SIG[k] for k in chosen), np.zeros(len(code), bool))
            base = {rg: ndcg(S10[rg] - 1000.0 * cur) - N10[rg] for rg in ('pub', 'priv')}
            b0 = obj(base, sd)
            best = max(
                (k for k in SIG if k not in chosen),
                key=lambda k: obj(
                    {rg: ndcg(S10[rg] - 1000.0 * (cur | SIG[k])) - N10[rg] for rg in ('pub', 'priv')}, sd
                ),
                default=None,
            )
            if best is None:
                return chosen
            cur2 = cur | SIG[best]
            if obj({rg: ndcg(S10[rg] - 1000.0 * cur2) - N10[rg] for rg in ('pub', 'priv')}, sd) - b0 <= 0:
                return chosen
            chosen.append(best)

    reads = {rg: [] for rg in RG}
    picks = []
    for i, sd in enumerate(SIDES):
        ch = recipe_dem(sd)
        picks.append(ch)
        cur = sum((SIG[k] for k in ch), np.zeros(len(code), bool))
        for rg in RG:
            reads[rg].append(wm(ndcg(S10[rg] - 1000.0 * cur) - N10[rg], rg, SIDES[i ^ 1]))
    log(
        'HONEST DEM: '
        + ' | '.join(f'{rg} {np.mean(reads[rg]):+.5f} ({sum(r > 0 for r in reads[rg])}/6)' for rg in RG)
        + f' | picks {picks}'
    )
    full_dem = recipe_dem(np.ones(n, bool))
    log(f'DEM recipe on all data: {full_dem}')

    MEMS = sorted({k.rsplit('_', 1)[0] for k in Zm.files if k != 'cold'})
    WS = (-0.1, 0.05, 0.1, 0.2, 0.35)
    hlf = np.bincount(code, hl, minlength=n) / cnt
    mb = np.digitize(Mf, [30.5, 60.5, 120.5, 200.5])
    seg = mb * 2 + (hlf >= 50)
    SEGN = [
        f'M{a}|h{"<" if b == 0 else ">="}50' for a in ('<=30', '31-60', '61-120', '121-200', '>200') for b in (0, 1)
    ]
    ZM = {mm: {rg: Zm[f'{mm}_{rg}'].astype(float) for rg in RG} for mm in MEMS}
    segr = seg[code]

    def gainmat(base):
        out = {}
        bn = {rg: ndcg(base[rg]) for rg in RG}
        for mm in MEMS:
            for w in WS:
                out[(mm, w)] = {rg: ndcg(base[rg] + w * ZM[mm][rg]) - bn[rg] for rg in RG}
        return out

    G1 = gainmat(S10)
    log(f'SEG step-1 matrix done ({len(G1)} moves)')

    def segobj(d, sd, s):
        mk = sd & (seg == s)
        return obj(d, mk), 0.3 * wse(d['pub'], 'pub', mk) + 0.7 * wse(d['priv'], 'priv', mk)

    def recipe_seg(sd, G2cache):
        rec = {}
        for s in range(10):
            g, se = max(((segobj(G1[mv], sd, s), mv) for mv in G1), key=lambda z: z[0][0])[0], None
            mv1 = max(G1, key=lambda mv: segobj(G1[mv], sd, s)[0])
            g1, se1 = segobj(G1[mv1], sd, s)
            if g1 > se1:
                rec[s] = [mv1]
        return rec

    def apply(rec, rgs=RG):
        x = {rg: S10[rg].copy() for rg in rgs}
        for s, mvs in rec.items():
            g = (segr == s).astype(float)
            for mm, w in mvs:
                for rg in rgs:
                    x[rg] += w * g * ZM[mm][rg]
        return x

    def step2(rec, sd):
        base = apply(rec)
        G2 = gainmat(base)
        for s in list(rec):
            mv2 = max((mv for mv in G2 if mv[0] != rec[s][0][0]), key=lambda mv: segobj(G2[mv], sd, s)[0])
            g2, se2 = segobj(G2[mv2], sd, s)
            if g2 > se2:
                rec[s] = rec[s] + [mv2]
        return rec

    reads = {rg: [] for rg in RG}
    recs = []
    for i, sd in enumerate(SIDES):
        rec = step2(recipe_seg(sd, None), sd)
        recs.append({SEGN[s]: v for s, v in rec.items()})
        x = apply(rec)
        for rg in RG:
            reads[rg].append(wm(ndcg(x[rg]) - N10[rg], rg, SIDES[i ^ 1]))
        log(f'  half {i}: {recs[-1]} -> read pub {reads["pub"][-1]:+.5f} priv {reads["priv"][-1]:+.5f}')
    log('HONEST SEG: ' + ' | '.join(f'{rg} {np.mean(reads[rg]):+.5f} ({sum(r > 0 for r in reads[rg])}/6)' for rg in RG))
    full = step2(recipe_seg(np.ones(n, bool), None), np.ones(n, bool))
    xf = apply(full)
    show('SEG full recipe in-sample', {rg: ndcg(xf[rg]) - N10[rg] for rg in RG})
    log(f'SEG recipe on all data: { {SEGN[s]: v for s, v in full.items()} }')
    for s in range(10):
        log(f'  segment {SEGN[s]:14s} feeds {int((keep & (seg == s)).sum())}')
    json.dump(
        {'dem': full_dem, 'seg': {str(s): [[mm, w] for mm, w in v] for s, v in full.items()}, 'segn': SEGN},
        open(f'{OUT}/r50_recipe.json', 'w'),
    )
    log('done')
