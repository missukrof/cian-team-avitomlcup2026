import json
import subprocess
import sys

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np
import polars as pl
import r66lib as L

DIR = Path(sys.argv[1])
X, T = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ('e11x_s82', 'e11c0_s82')
META = sys.argv[4] if len(sys.argv) > 4 else 'x2cand_x2_hold.parquet'
OUT = DIR / f'r71_{X}'
OUT.mkdir(exist_ok=True)
LOG = OUT / 'r71.log'
log = lambda *a: L.say(*a, fh=LOG)


def feed_ndcg(df: pl.DataFrame) -> pl.DataFrame:
    d = df.sort(['feed_id', 'score', 'target'], descending=[False, True, False])
    d = d.with_columns((pl.int_range(pl.len()).over('feed_id') + 1).alias('r'))
    d = d.with_columns((pl.col('target').cast(pl.Float64) / (pl.col('r') + 1).cast(pl.Float64).log(2)).alias('g'))
    agg = d.group_by('feed_id').agg(pl.col('g').sum().alias('dcg'), pl.col('target').sum().alias('P'))
    agg = agg.filter(pl.col('P') > 0)
    P = agg['P'].to_numpy().astype(int)
    ideal = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, P.max() + 1) + 1))] if len(P) else np.zeros(1)
    return agg.with_columns(pl.Series('ndcg', agg['dcg'].to_numpy() / ideal[P])).select('feed_id', 'ndcg')


def paired(a: pl.DataFrame, b: pl.DataFrame, meta: pl.DataFrame, keep=None):
    j = a.join(b, on='feed_id', suffix='_b').join(meta, on='feed_id')
    if keep is not None:
        j = j.filter(keep)
    d = (j['ndcg'] - j['ndcg_b']).to_numpy()
    u = np.where(j['user_id'].to_numpy() > 0, j['user_id'].to_numpy(), -j['feed_id'].to_numpy())
    halves = []
    for s in range(3):
        uu = np.unique(u)
        side = dict(zip(uu.tolist(), (np.random.default_rng(100 + s).random(len(uu)) < 0.5).tolist()))
        h = np.array([side[x] for x in u.tolist()])
        halves += [d[h].mean(), d[~h].mean()]
    return d.mean(), d.std() / np.sqrt(len(d)), sum(x > 0 for x in halves), len(d)


hold = lambda run, suf='': feed_ndcg(pl.read_parquet(DIR / f'e5_{run}_hold{suf}.parquet'))
meta = pl.read_parquet(DIR / META)
tw = hold(T)
rows = {
    'natural': (hold(X), None),
    'public': (hold(X, '_hpub'), pl.col('room_future') >= pl.col('hor_public')),
    'private': (hold(X, '_hprv'), pl.col('room_future') >= pl.col('hor_private')),
}
offs = {'natural': hold(X, '_x2off'), 'public': hold(X, '_hpub_x2off'), 'private': hold(X, '_hprv_x2off')}
res = {}
log(f'hold-out: twin NDCG {tw["ndcg"].mean():.5f} over {tw.height} feeds with a click')
for pol, (x, keep) in rows.items():
    m, se, pos, n = paired(x, tw, meta, keep)
    m3, se3, pos3, _ = paired(x, offs[pol], meta, keep)
    res[pol] = dict(x_minus_twin=m, se=se, halves=pos, feeds=n, p3=m3, p3_se=se3, p3_halves=pos3)
    log(
        f'  {pol:8s} ({n} feeds): e11x - twin {m:+.5f} +- {se:.5f} ({pos}/6) | P3 X2 on - off {m3:+.5f} +- {se3:.5f} ({pos3}/6)'
    )
e1 = all(res[p]['x_minus_twin'] >= 0.0010 and res[p]['halves'] >= 5 for p in ('public', 'private'))
log(f'RULE E1 (instrument: e11x - twin >= +0.0010, >= 5/6, Public- and Private-like): {"PASS" if e1 else "not passed"}')


J = L.Judge(log)
sj = J.sj
MEM = {'x_e5': f'e5_{X}', 'x_e5j': f'e5j_{X}', 't_e5': f'e5_{T}', 't_e5j': f'e5j_{T}'}
Z = {k: sj.member(str(DIR / (v + '_{}.parquet'))) for k, v in MEM.items()}
LONG = (sj.Mf[sj.code] > 120).astype(float)
for k in Z:
    rho = np.corrcoef(Z[k]['pub'], J.Z10['pub'])[0, 1]
    single = {rg: J.wm(J.fn(Z[k][rg]), rg) for rg in sj.RG}
    log(
        f'member {k}: single fresh {single["fresh"]:.5f} pub {single["pub"]:.5f} priv {single["priv"]:.5f}; corr with alt10 (pub) {rho:.3f}'
    )
memres = {}
for k in Z:
    sc = {
        f'{k}:{g}@{w}': {rg: J.S10[rg] + w * gm * Z[k][rg] for rg in sj.RG}
        for w in (0.05, 0.1, 0.2, 0.3)
        for g, gm in (('all', 1.0), ('long', LONG))
    }
    memres[k] = J.run(f'M_{k}', sc, OUT / f'r71_M_{k}.json')

for suf in ('val', 'val_k4', 'val_k7', 'test'):
    on = pl.read_parquet(DIR / f'e5_{X}_{suf}.parquet').rename({'score': 'on'})
    off = pl.read_parquet(DIR / f'e5_{X}_x2off_{suf}.parquet').rename({'score': 'off'})
    j = on.join(off, on=['feed_id', 'item_id'])
    assert j.height == on.height == off.height, suf
    j.select('feed_id', 'item_id', (pl.col('on') - pl.col('off')).alias('score')).write_parquet(
        OUT / f'e11xadj_{suf}.parquet'
    )
r = subprocess.run([sys.executable, '-I', 're/r60_x2layer_val.py', str(OUT), 'e11xadj'], capture_output=True, text=True)
(OUT / 'r60_e11xadj.log').write_text(r.stdout + r.stderr)
for line in r.stdout.splitlines():
    if 'HONEST' in line or 'non-zero' in line:
        log('  adj: ' + line)
xm = memres['x_e5'][0]
tm = memres['t_e5'][0]
e2m = memres['x_e5'][1] and all(xm[rg][0] > tm[rg][0] for rg in ('pub', 'priv'))
log(
    f"RULE E2 (file): member e11x e5 passes the honest rule {memres['x_e5'][1]} and beats the twin's read {all(xm[rg][0] > tm[rg][0] for rg in ('pub', 'priv'))} "
    f'-> {"PASS" if e2m else "not passed"}; the adj layer: see the HONEST lines above (same rule)'
)
(OUT / 'r71.json').write_text(
    json.dumps(
        {
            'hold': res,
            'rule_e1': e1,
            'members': {k: v[0] for k, v in memres.items()},
            'member_rule': {k: v[1] for k, v in memres.items()},
            'rule_e2_member': e2m,
        },
        indent=1,
        default=float,
    )
)
