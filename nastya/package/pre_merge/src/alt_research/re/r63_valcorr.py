import json, sys, time

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np, polars as pl, lightgbm as lgb
import stackjudge as sj
from stackjudge import *
import wrake_alt, fastndcg

FR, OUT = Path(sys.argv[1]), Path(sys.argv[2])
THR = int(sys.argv[3]) if len(sys.argv) > 3 else 10
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def say(*s):
    line = f'[{time.time() - t0:6.0f}s] ' + ' '.join(str(x) for x in s)
    print(line, flush=True)
    with open(OUT / 'log.txt', 'a') as fh:
        fh.write(line + '\n')


KISH = wrake_alt.install(sj)
fn = fastndcg.use(sj)
meta = json.loads((FR / 'meta.json').read_text())
COLS, NC, NOBS = meta['cols'], meta['n_ctx'], meta['n_obs']
CTX = [i for i, c in enumerate(COLS) if c in ('f1', 'f2', 'f3', 'f4', 'f5', 'cat', 'M')]
X2C = list(range(NC, len(COLS)))
say(f'columns: context {[COLS[i] for i in CTX]}, X2 {len(X2C)}')


j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(float)
S10 = {rg: zf(B[rg] + 0.3 * LAY + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg]) for rg in RG}
N10 = {rg: fn(S10[rg]) for rg in RG}

rv = np.load(FR.parent / 'rows_val.npz')
kv = pl.DataFrame(
    {'feed_id': rv['feed_id'].astype(np.int64), 'item_id': rv['item_id'].astype(np.int64)}
).with_row_index('_s')
mp = K.join(kv, on=['feed_id', 'item_id'], how='left').sort('_r')['_s']
assert mp.null_count() == 0 and mp.n_unique() == len(mp), 'val keys of the frames and of the judge differ'
mp = mp.to_numpy()
FILE = {'fresh': 'val_fresh', 'pub': 'val_k4', 'priv': 'val_k7'}
X = {rg: np.load(FR / f'{FILE[rg]}.npy', mmap_mode='r')[mp] for rg in RG}
for rg in RG:
    say(f'{rg}: X2 covered {X[rg][:, COLS.index("x2_covered")].mean():.4f}, alt10 fresh NDCG {wm(N10[rg], rg):.5f}')
y = t.astype(np.float32)

with np.errstate(over='ignore'):
    fold_f = ((ukey.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(33)) % np.uint64(5)
fold_f = fold_f.astype(np.int64)
FOLD = fold_f[code]
inner_f = (((ukey.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)) >> np.uint64(29)) % np.uint64(5)).astype(np.int64)[
    code
] == 0


def kappa_of(s, rows):
    c = code[rows]
    yy = y[rows]
    ss = s[rows]
    has = np.bincount(c, yy, minlength=n) > 0
    mx = np.full(n, -np.inf)
    np.maximum.at(mx, c, ss)

    def ll(k):
        m = k * mx
        lse = m + np.log(np.bincount(c, np.exp(k * ss - m[c]), minlength=n) + 1e-300)
        return float(((k * ss - lse[c]) * yy).sum() / max(has.sum(), 1))

    a, b = 0.1, 20.0
    g = (np.sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a)
    f1, f2 = ll(x1), ll(x2)
    for _ in range(40):
        if f1 < f2:
            a, x1, f1 = x1, x2, f2
            x2 = a + g * (b - a)
            f2 = ll(x2)
        else:
            b, x2, f2 = x2, x1, f1
            x1 = b - g * (b - a)
            f1 = ll(x1)
    return (a + b) / 2


def groups(rows):
    c = code[rows]
    cut = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    return np.diff(np.r_[cut, len(c)])


PAR = dict(
    objective='rank_xendcg',
    learning_rate=0.03,
    num_leaves=15,
    min_data_in_leaf=400,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=20.0,
    max_bin=127,
    num_threads=THR,
    verbose=-1,
    eval_at=[1000],
    metric='ndcg',
)


def fit_one(Xr, base, rows_fit, rows_stop, cols, k, rounds=None, seed=0):
    p = dict(PAR, seed=seed)
    ds = lgb.Dataset(
        Xr[rows_fit][:, cols], y[rows_fit], group=groups(rows_fit), init_score=k * base[rows_fit], free_raw_data=True
    )
    if rounds:
        return lgb.train(p, ds, rounds)
    dv = lgb.Dataset(
        Xr[rows_stop][:, cols], y[rows_stop], group=groups(rows_stop), init_score=k * base[rows_stop], reference=ds
    )
    return lgb.train(p, ds, 1500, valid_sets=[dv], callbacks=[lgb.early_stopping(100, verbose=False)])


ARMS = {'x2': CTX + X2C, 'ctx': CTX}
corr = {arm: {rg: np.zeros(len(y)) for rg in RG} for arm in ARMS}
info = {arm: {rg: [] for rg in RG} for arm in ARMS}
for rg in RG:
    base = S10[rg]
    for f in range(5):
        hold = FOLD == f
        fit_rows = np.flatnonzero(~hold & ~inner_f)
        stop_rows = np.flatnonzero(~hold & inner_f)
        hold_rows = np.flatnonzero(hold)
        k = kappa_of(base, np.flatnonzero(~hold))
        for arm, cols in ARMS.items():
            m = fit_one(X[rg], base, fit_rows, stop_rows, cols, k)
            corr[arm][rg][hold_rows] = m.predict(X[rg][hold_rows][:, cols], raw_score=True) / k
            info[arm][rg].append(dict(kappa=round(k, 3), rounds=int(m.best_iteration)))
        say(
            f'{rg} fold {f}: kappa {k:.3f}, rounds x2 {info["x2"][rg][-1]["rounds"]} / ctx {info["ctx"][rg][-1]["rounds"]}'
        )
    for arm in ARMS:
        assert np.isfinite(corr[arm][rg]).all()
np.savez(OUT / 'oof_corr.npz', **{f'{arm}_{rg}': corr[arm][rg].astype(np.float32) for arm in ARMS for rg in RG})


LAMS = (0.25, 0.5, 0.75, 1.0, 1.5)
SIDES = [h for hh in halves for h in (hh, ~hh)]
res = {}
for arm in ARMS:
    opts = {'nothing': {rg: np.zeros(n) for rg in RG}}
    for lam in LAMS:
        opts[f'{arm}@{lam}'] = {rg: fn(S10[rg] + lam * corr[arm][rg]) - N10[rg] for rg in RG}
    for o, d in opts.items():
        if o != 'nothing':
            say(
                f'  {o:10s} '
                + ' | '.join(
                    f'{rg} {wm(d[rg], rg):+.5f}±{wse(d[rg], rg):.5f} (A {wm(d[rg], rg, dayA):+.5f} / B {wm(d[rg], rg, ~dayA):+.5f}; '
                    f'{sum(wm(d[rg], rg, h) > 0 for h in SIDES)}/6)'
                    for rg in RG
                )
            )
    reads = {rg: [] for rg in RG}
    picks = []
    for i, sd in enumerate(SIDES):
        kk = max(opts, key=lambda o: 0.3 * wm(opts[o]['pub'], 'pub', sd) + 0.7 * wm(opts[o]['priv'], 'priv', sd))
        picks.append(kk)
        for rg in RG:
            reads[rg].append(wm(opts[kk][rg], rg, SIDES[i ^ 1]))
    res[arm] = {rg: (float(np.mean(reads[rg])), int(sum(r > 0 for r in reads[rg]))) for rg in RG}
    say(
        f'HONEST {arm}: '
        + ' | '.join(f'{rg} {res[arm][rg][0]:+.5f} ({res[arm][rg][1]}/6)' for rg in RG)
        + f' | picks {picks}'
    )
ok = all(
    res['x2'][rg][0] > 0.0002 and res['x2'][rg][1] >= 4 and res['x2'][rg][0] > res['ctx'][rg][0]
    for rg in ('pub', 'priv')
)
say(f'RULE: {"PASS" if ok else "not passed"}')

cov = {rg: np.bincount(code, X[rg][:, COLS.index('x2_covered')], minlength=n) > 0 for rg in RG}
for rg in RG:
    d = fn(S10[rg] + corr['x2'][rg]) - N10[rg]
    say(
        f'  {rg} lam 1: feeds with a covered row {wm(d, rg, cov[rg]):+.5f} ({cov[rg][keep].mean():.3f} of feeds), without {wm(d, rg, ~cov[rg]):+.5f}'
    )


import os

if ok or os.environ.get('FORCE_TEST') == '1':
    TP = Path('test_parts')
    rt = np.load(FR.parent / 'rows_test.npz')
    kt = pl.DataFrame({'feed_id': rt['feed_id'].astype(np.int64), 'item_id': rt['item_id'].astype(np.int64)})

    def tcol(p):
        b = pl.read_parquet(p).select(
            pl.col('feed_id').cast(pl.Int64),
            pl.col('item_id').cast(pl.Int64),
            pl.col('score').cast(pl.Float64).alias('x'),
        )
        j = kt.with_row_index('_r').join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
        assert j['x'].null_count() == 0, p
        return j['x'].to_numpy()

    fidt = rt['feed_id'].astype(np.int64)
    cut = np.flatnonzero(np.r_[True, fidt[1:] != fidt[:-1]])
    cnt = np.diff(np.r_[cut, len(fidt)])
    assert (np.diff(fidt[cut]) > 0).all() or len(np.unique(fidt[cut])) == len(cut), 'test rows are not grouped by feed'
    ct = np.repeat(np.arange(len(cut)), cnt)

    def zt(x):
        mu = np.bincount(ct, x) / cnt
        sd = np.sqrt(np.maximum(np.bincount(ct, (x - mu[ct]) ** 2) / cnt, 0))
        return (x - mu[ct]) / np.where(sd[ct] > 0, sd[ct], 1)

    Mt = cnt[ct]
    alt = zt(
        zt(tcol(TP / 'interface/base96_test.parquet'))
        + 0.3 * np.maximum(tcol(TP / 'deliveries/f5t2/f5t2_test.parquet'), 0)
        + 0.05 * zt(tcol(TP / 'e10_results/x/e5j_e10_s80_test.parquet'))
        + 0.2 * (Mt > 120) * zt(tcol(TP / 'e11_results/x/e5j_e11_s82_test.parquet'))
    )
    sent = tcol(TP / 'submissions/alt10_alt09_e11jlong20.parquet')
    rk = lambda s: pl.DataFrame({'c': ct, 's': s}).with_columns(pl.col('s').rank().over('c'))['s'].to_numpy()
    agree = np.mean(rk(alt) == sent)
    say(f"test: rebuilt alt10 equals the sent file's ranks on {agree:.5f} of rows")
    Xt = np.load(FR / 'test.npy', mmap_mode='r')
    tsf = pl.read_parquet(
        sorted(Path('data/test/impressions').glob('*.parquet')), columns=['feed_id', 'timestamp']
    ).select(pl.col('feed_id').cast(pl.Int64), 'timestamp')
    pub_feed = set(tsf.filter(pl.col('timestamp') <= 1790497920)['feed_id'].to_list())
    pubr = np.isin(fidt, np.fromiter(pub_feed, np.int64))
    ct_ = np.zeros(len(fidt))
    for rg, part in (('pub', pubr), ('priv', ~pubr)):
        k = kappa_of(S10[rg], np.arange(len(y)))
        rounds = int(np.median([q['rounds'] for q in info['x2'][rg]]))
        m = fit_one(X[rg], S10[rg], np.arange(len(y)), None, ARMS['x2'], k, rounds=rounds)
        ct_[part] = m.predict(np.asarray(Xt[part])[:, ARMS['x2']], raw_score=True) / k
        say(f'test {rg} part: {part.sum()} rows, kappa {k:.3f}, rounds {rounds}, corr sd {ct_[part].std():.4f}')
    for rg, suf in (('fresh', 'val'), ('pub', 'val_k4'), ('priv', 'val_k7')):
        pl.DataFrame(
            {'feed_id': K['feed_id'], 'item_id': K['item_id'], 'score': corr['x2'][rg].astype(np.float32)}
        ).write_parquet(OUT / f'x2vc_{suf}.parquet')
    pl.DataFrame(
        {'feed_id': fidt, 'item_id': rt['item_id'].astype(np.int64), 'score': ct_.astype(np.float32)}
    ).write_parquet(OUT / 'x2vc_test.parquet')
    say('delivery x2vc_*.parquet written (score = correction in z(alt10) units; final = z(alt10) + lam * score)')
(OUT / 'report.json').write_text(json.dumps(dict(honest=res, rule_pass=ok, folds=info), indent=1))
say('DONE')
