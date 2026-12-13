import json
import sys

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np
import polars as pl
import r66lib as L

R = Path(sys.argv[1])
TAGS = sys.argv[2:]
OUT = R / ('r83_' + '_'.join(TAGS))
OUT.mkdir(exist_ok=True)
log = lambda *a: L.say(*a, fh=OUT / 'r83.log')


def feed_ndcg(df):
    d = df.sort(['feed_id', 'score', 'target'], descending=[False, True, False])
    d = d.with_columns((pl.int_range(pl.len()).over('feed_id') + 1).alias('r'))
    d = d.with_columns((pl.col('target').cast(pl.Float64) / (pl.col('r') + 1).cast(pl.Float64).log(2)).alias('g'))
    a = (
        d.group_by('feed_id')
        .agg(pl.col('g').sum().alias('dcg'), pl.col('target').sum().alias('P'))
        .filter(pl.col('P') > 0)
    )
    P = a['P'].to_numpy().astype(int)
    ideal = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, P.max() + 1) + 1))]
    return a.with_columns(pl.Series('ndcg', a['dcg'].to_numpy() / ideal[P])).select('feed_id', 'ndcg')


META = (
    pl.read_parquet(R / 'x2cand_x2_hold.parquet', columns=['feed_id', 'user_id'])
    if (R / 'x2cand_x2_hold.parquet').exists()
    else None
)


def paired(x, t):
    j = x.join(t, on='feed_id', suffix='_t')
    if META is not None:
        j = j.join(META, on='feed_id', how='left')
    d = (j['ndcg'] - j['ndcg_t']).to_numpy()
    f = j['feed_id'].to_numpy()
    uid = j['user_id'].fill_null(0).to_numpy() if META is not None else np.zeros(len(f), np.int64)
    u = np.where(uid > 0, uid, -f)
    uu, inv = np.unique(u, return_inverse=True)
    halves = []
    for s in range(3):
        side = (np.random.default_rng(100 + s).random(len(uu)) < 0.5)[inv]
        halves += [d[side].mean(), d[~side].mean()]
    return d.mean(), d.std() / np.sqrt(len(d)), sum(h > 0 for h in halves), len(d)


J = L.Judge(log)
sj = J.sj
twins = {
    n: feed_ndcg(pl.read_parquet(R / f'e5_{n}_hold.parquet'))
    for n in ('e11_s82', 'e11xs_s82')
    if (R / f'e5_{n}_hold.parquet').exists()
}
Z, res = {}, {'nets': {}}
for t in TAGS:
    z = sj.member(str(R / f'e5_{t}_{{}}.parquet'))
    Z[t] = z
    single = {rg: J.wm(J.fn(z[rg]), rg) for rg in sj.RG}
    rho = float(np.corrcoef(z['pub'], J.Z10['pub'])[0, 1])
    r = {'single': single, 'corr_alt10': rho}
    line = f'{t}: single fresh {single["fresh"]:.5f} pub {single["pub"]:.5f} priv {single["priv"]:.5f}; corr with alt10 {rho:.3f}'
    hp = R / f'e5_{t}_hold.parquet'
    if hp.exists():
        x = feed_ndcg(pl.read_parquet(hp))
        for n, tw in twins.items():
            m, se, pos, k = paired(x, tw)
            r[f'hold_minus_{n}'] = (m, se, pos)
            line += f' | hold-out - {n} {m:+.5f} +- {se:.5f} ({pos}/6, {k} feeds)'
    res['nets'][t] = r
    log(line)
n = len(Z)
zp = {rg: sj.zf(sum(Z[t][rg] for t in Z) / n) for rg in sj.RG}
log(
    f'pool of {n}: corr with alt10 (pub) {np.corrcoef(zp["pub"], J.Z10["pub"])[0, 1]:.3f}; single pub {J.wm(J.fn(zp["pub"]), "pub"):.5f} '
    f'priv {J.wm(J.fn(zp["priv"]), "priv"):.5f}'
)
LONG = (sj.Mf[sj.code] > 120).astype(float)
sc = {
    f'{g}@{w}': {rg: J.S10[rg] + w * gm * zp[rg] for rg in sj.RG}
    for w in (0.1, 0.2, 0.3, 0.5)
    for g, gm in (('all', 1.0), ('long', LONG))
}
hon, ok = J.run('R83 pool ' + '+'.join(TAGS), sc, OUT / 'r83_pool.json')
fixed = {rg: sj.wm(J.fn(sc['all@0.2'][rg]) - J.N10[rg], rg) for rg in sj.RG}
probe = (not ok) and fixed['pub'] >= -0.0001 and fixed['priv'] >= -0.0001
log(f'fixed form all@0.2 on full val: fresh {fixed["fresh"]:+.5f} pub {fixed["pub"]:+.5f} priv {fixed["priv"]:+.5f}')
log(
    f'R83 verdict: {"CANDIDATE FILE (honest rule passed)" if ok else "ONE PUBLIC PROBE of all@0.2 allowed" if probe else "no file"}'
)
res.update(honest=hon, rule=ok, fixed_02=fixed, probe_allowed=probe)
(OUT / 'r83.json').write_text(json.dumps(res, indent=1, default=float))
