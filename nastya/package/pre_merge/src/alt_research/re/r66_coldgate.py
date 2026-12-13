import sys

sys.path.insert(0, 're')
from pathlib import Path
import numpy as np
import polars as pl
import r66lib as L

OUT = Path(L.WORK)
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / 'r66.log'
log = lambda *a: L.say(*a, fh=LOG)
J = L.Judge(log)
sj = J.sj

v = L.load_store('val', hitem=True)
te = L.load_store('test')
needed = np.unique(np.r_[v['item'], te['item']])
cnt = L.item_day_counts(needed, f'{L.WORK}/item_day_vt.parquet')
hfd = L.hist_first_day(needed, f'{L.WORK}/hist_first_vt.parquet')
log(f'counts: {cnt.height} (item, day) rows; history first days for {hfd.height} items')


nv = len(v['item'])
COLD, INH = {}, {}
h0 = (
    pl.DataFrame({'it': v['item']})
    .with_row_index('r')
    .join(hfd, on='it', how='left')
    .sort('r')['d0']
    .fill_null(30000)
    .to_numpy()
)

ev = pl.DataFrame(
    {
        'it': v['h_item'],
        'ts': v['ts'][v['h_code']],
        'u': np.where(v['user_id'] > 0, v['user_id'], -v['feed_id'])[v['h_code']],
    }
).unique()
rows = pl.DataFrame(
    {'it': v['item'], 'ts': v['ts'][v['code']], 'u': np.where(v['user_id'] > 0, v['user_id'], -v['feed_id'])[v['code']]}
).with_row_index('r')

ev2 = (
    ev.sort('ts')
    .group_by('it')
    .agg(
        pl.col('ts').first().alias('ta'),
        pl.col('u').first().alias('ua'),
        pl.col('ts').filter(pl.col('u') != pl.col('u').first()).min().alias('tb'),
    )
)
jr = rows.join(ev2, on='it', how='left').sort('r')
t_other = np.where(
    jr['ua'].fill_null(0).to_numpy() != jr['u'].to_numpy(),
    jr['ta'].fill_null(1 << 40).to_numpy(),
    jr['tb'].fill_null(1 << 40).to_numpy(),
)
in_part = t_other < jr['ts'].to_numpy()
for rg, cut in L.CUT.items():
    n, _ = L.counts_before(cnt, v['item'], np.full(nv, cut))
    COLD[rg] = (n == 0).astype(float)
    INH[rg] = ((h0 < cut) | in_part).astype(float)
nt, _ = L.counts_before(cnt, te['item'], np.full(len(te['item']), L.CUT['fresh']))
tpub = te['ts'][te['code']] <= L.PUB_TS
for rg in L.CUT:
    log(
        f'{rg}: cold rows {COLD[rg].mean():.4f}, of them in a history {INH[rg][COLD[rg] > 0].mean():.4f}; CTR cold {v["tgt"][COLD[rg] > 0].mean():.4f} '
        f'(in history {v["tgt"][(COLD[rg] * INH[rg]) > 0].mean():.4f}) vs warm {v["tgt"][COLD[rg] == 0].mean():.4f}'
    )
log(
    f'test cold rows (full train): Public {np.mean(nt[tpub] == 0):.4f} Private {np.mean(nt[~tpub] == 0):.4f}; '
    f'fidelity pub {np.mean(nt[tpub] == 0) / COLD["pub"].mean():.2f}x priv {np.mean(nt[~tpub] == 0) / COLD["priv"].mean():.2f}x'
)
al = J.align(
    v['feed_id'][v['code']],
    v['item'],
    {**{f'c_{rg}': COLD[rg] for rg in L.CUT}, **{f'h_{rg}': INH[rg] for rg in L.CUT}},
)
C = {rg: al[f'c_{rg}'] for rg in L.CUT}
Hh = {rg: al[f'h_{rg}'] for rg in L.CUT}
assert all(np.isfinite(C[rg]).all() for rg in L.CUT), 'val rows of the judge not found in the store'


def feed_masked_zscore(vals, mask):
    """Within-feed z-score computed strictly over rows where mask > 0."""
    code, n_feeds = sj.code, sj.n
    m_f = np.asarray(mask, dtype=np.float64)
    cnt = np.bincount(code, weights=m_f, minlength=n_feeds)
    denom = np.maximum(cnt, 1.0)
    mean = np.bincount(code, weights=vals * m_f, minlength=n_feeds) / denom
    var = np.bincount(code, weights=((vals - mean[code]) ** 2) * m_f, minlength=n_feeds) / denom
    std = np.sqrt(np.maximum(var, 0.0))
    safe_std = np.where(std[code] > 0.0, std[code], 1.0)
    return np.where((m_f > 0.0) & (cnt[code] > 1.0), (vals - mean[code]) / safe_std, 0.0)


fams = {'G2': {}, 'GC': {}, 'SH': {}}
for m, Z in J.members.items():
    for wc in (0.0, 0.05, 0.1, 0.2, 0.3):
        for ww in (-0.05, 0.0, 0.05, 0.1):
            if wc == ww:
                continue
            fams['G2'][f'{m}:c{wc}:w{ww}'] = {
                rg: J.S10[rg] + wc * C[rg] * Z[rg] + ww * (1 - C[rg]) * Z[rg] for rg in sj.RG
            }
    for wc in (0.05, 0.1, 0.2, 0.3, 0.5):
        fams['GC'][f'{m}:c{wc}'] = {rg: J.S10[rg] + wc * feed_masked_zscore(Z[rg], C[rg]) for rg in sj.RG}
for b in (-0.2, -0.1, 0.05, 0.1, 0.2, 0.3):
    fams['SH'][f'hist_only@{b}'] = {rg: J.Z10[rg] + b * C[rg] * Hh[rg] for rg in sj.RG}
    fams['SH'][f'no_hist@{b}'] = {rg: J.Z10[rg] + b * C[rg] * (1 - Hh[rg]) for rg in sj.RG}
res = {}
for fam, sc in fams.items():
    log(f'== {fam}: {len(sc)} variants')
    res[fam] = J.run(fam, sc, OUT / f'r66_{fam}.json')
log('R66 DONE ' + ' '.join(f'{k}:{"PASS" if ok else "no"}' for k, (_, ok) in res.items()))
