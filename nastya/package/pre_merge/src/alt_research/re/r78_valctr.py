import json, sys

sys.path.insert(0, 're')
import glob
from pathlib import Path
import numpy as np
import polars as pl
import r66lib as L

OUT = Path(L.A) / 'work/r78'
OUT.mkdir(parents=True, exist_ok=True)
log = lambda *a: L.say(*a, fh=OUT / 'r78.log')
J = L.Judge(log)
sj = J.sj
A_SM = 20.0


def grouped_pair_auc(code, y, s, mask):
    """Pair-weighted within-feed ROC AUC on masked rows."""
    df = pl.DataFrame({'grp': code[mask], 'y': y[mask].astype(np.int8), 'sc': s[mask]})
    ranked = df.with_columns(pl.col('sc').rank('average').over('grp').alias('rk'))
    agg = (
        ranked.group_by('grp')
        .agg(
            pl.col('y').sum().alias('pos'),
            pl.len().alias('tot'),
            (pl.col('rk') * pl.col('y')).sum().alias('pos_rk_sum'),
        )
        .with_columns((pl.col('tot') - pl.col('pos')).alias('neg'))
        .filter((pl.col('pos') > 0) & (pl.col('neg') > 0))
    )
    pos = agg['pos'].to_numpy().astype(np.float64)
    neg = agg['neg'].to_numpy().astype(np.float64)
    rk_sum = agg['pos_rk_sum'].to_numpy().astype(np.float64)
    total_pairs = (pos * neg).sum()
    u_stat = (rk_sum - pos * (pos + 1.0) * 0.5).sum()
    return (float(u_stat / total_pairs) if total_pairs else float('nan')), int(total_pairs), agg.height


e, code, y = sj.e, sj.code, sj.t
items_v = e['item_id'].to_numpy().astype(np.int64)
vit = (
    pl.DataFrame({'it': items_v, 'y': y.astype(np.int32)})
    .group_by('it')
    .agg(pl.len().alias('n'), pl.col('y').sum().alias('clk'))
)
v_all = np.sort(vit['it'].to_numpy())
v_clk = np.sort(vit.filter(pl.col('clk') > 0)['it'].to_numpy())
te = pl.concat(
    [
        pl.read_parquet(x, columns=['feed_id', 'user_id', 'timestamp', 'item_id'])
        for x in sorted(glob.glob(L.DATA + '/test/impressions/*.parquet'))
    ]
)
last = te.filter(pl.col('user_id') != 0).sort('timestamp').group_by('user_id').last()['feed_id']
te = (
    te.filter((pl.col('user_id') == 0) | pl.col('feed_id').is_in(last))
    .select('feed_id', 'timestamp', 'item_id')
    .explode('item_id')
)
it_t = te['item_id'].to_numpy().astype(np.int64)
pub = te['timestamp'].to_numpy().astype(np.int64) <= L.PUB_TS
cnt = L.item_day_counts(np.unique(np.r_[it_t, items_v]), L.WORK + '/item_day_vt.parquet')
n_tr_t, _ = L.counts_before(cnt, it_t, np.full(len(it_t), L.CUT['fresh']))
cold_t = n_tr_t == 0
cov_t, clk_t = L.isin_sorted(it_t, v_all), L.isin_sorted(it_t, v_clk)
res = {'coverage_test': {}}
log(f'test scored rows {len(it_t)}; train-cold {cold_t.mean():.3f}')
for part, pm in (('all', np.ones(len(it_t), bool)), ('public', pub), ('private', ~pub)):
    for seg, sm in (('all', np.ones(len(it_t), bool)), ('cold', cold_t), ('warm', ~cold_t)):
        m = pm & sm
        r = {'rows': int(m.sum()), 'val_candidate': float(cov_t[m].mean()), 'val_click': float(clk_t[m].mean())}
        res['coverage_test'][f'{part}/{seg}'] = r
        log(
            f'  test {part:7s} {seg:4s}: rows {r["rows"]:8d}  item among val candidates {r["val_candidate"]:.4f}  with a val click {r["val_click"]:.4f}'
        )
cov_ok = res['coverage_test']['all/all']['val_candidate'] >= 0.10


keep_r = sj.keep[code]
uk_r = sj.ukey[code]
day_f = sj.f['day'].to_numpy()
day_r = day_f[code]
p0 = float(y.mean())
n_tr_v, _ = L.counts_before(cnt, items_v, np.full(len(items_v), L.CUT['fresh']))
cold_v = n_tr_v == 0
rows = pl.DataFrame({'r': np.arange(len(code)), 'it': items_v, 'u': uk_r, 'day': day_r, 'y': y.astype(np.int32)})
alt10 = J.Z10['fresh']
log(f'val rows {len(code)}, days {sorted(set(day_f.tolist()))}, p0 {p0:.5f}, train-cold {cold_v.mean():.3f}')


def counts_ab():
    """later-day rows <- earlier days, other users (own named user's earlier rows subtracted)"""
    n = np.zeros(len(code))
    c = np.zeros(len(code))
    tgt = np.zeros(len(code), bool)
    for d in sorted(set(day_f.tolist()))[1:]:
        src = rows.filter(pl.col('day') < d)
        tot = src.group_by('it').agg(pl.len().alias('n'), pl.col('y').sum().alias('c'))
        own = src.group_by('u', 'it').agg(pl.len().alias('no'), pl.col('y').sum().alias('co'))
        t = (
            rows.filter(pl.col('day') == d)
            .join(tot, on='it', how='left')
            .join(own, on=['u', 'it'], how='left')
            .fill_null(0)
        )
        r = t['r'].to_numpy()
        n[r] = (t['n'] - t['no']).to_numpy()
        c[r] = (t['c'] - t['co']).to_numpy()
        tgt[r] = True
    return n, c, tgt


def counts_half(side_f):
    n = np.zeros(len(code))
    c = np.zeros(len(code))
    sd = side_f[code]
    for h in (True, False):
        tot = rows.filter(pl.Series(sd != h)).group_by('it').agg(pl.len().alias('n'), pl.col('y').sum().alias('c'))
        t = rows.filter(pl.Series(sd == h)).join(tot, on='it', how='left').fill_null(0)
        r = t['r'].to_numpy()
        n[r] = t['n'].to_numpy()
        c[r] = t['c'].to_numpy()
    return n, c


def read(name, n, c, tgt):
    ctr = (c + A_SM * p0) / (n + A_SM)
    cov = (n >= 1) & tgt & keep_r
    out = {
        'rows': int((tgt & keep_r).sum()),
        'covered': float(cov.sum() / max((tgt & keep_r).sum(), 1)),
        'covered_cold': float((cov & cold_v).sum() / max((tgt & keep_r & cold_v).sum(), 1)),
    }
    for k, s in (('ctr', ctr), ('impr', n), ('alt10', alt10)):
        out[f'auc_{k}'], out['pairs'], out['feeds'] = grouped_pair_auc(code, y, s, cov)
    for k, s in (('ctr_cold', ctr), ('alt10_cold', alt10)):
        out[f'auc_{k}'], out['pairs_cold'], _ = grouped_pair_auc(code, y, s, cov & cold_v)
    zc = sj.zf(np.log(ctr))
    for lam in (0.1, 0.2, 0.3):
        out[f'auc_alt10+{lam}'] = grouped_pair_auc(code, y, alt10 + lam * zc, cov)[0]
    log(
        f'  {name:8s}: target rows {out["rows"]}, covered {out["covered"]:.4f} (cold rows {out["covered_cold"]:.4f}); pairs {out["pairs"]} in {out["feeds"]} feeds | '
        f'AUC ctr {out["auc_ctr"]:.4f}  impressions {out["auc_impr"]:.4f}  alt10 {out["auc_alt10"]:.4f} | cold pairs {out["pairs_cold"]}: ctr {out["auc_ctr_cold"]:.4f} '
        f'alt10 {out["auc_alt10_cold"]:.4f} | alt10 + lam z(ctr): '
        + ' '.join(f'{lam} {out[f"auc_alt10+{lam}"]:.4f}' for lam in (0.1, 0.2, 0.3))
    )
    return out, zc


n, c, tgt = counts_ab()
res['AB'], zc_ab = read('A->B', n, c, tgt)
mB = ~sj.dayA
base = J.N10['fresh']
for lam in (0.05, 0.1, 0.2):
    d = J.fn(J.S10['fresh'] + lam * np.where(tgt, zc_ab, 0.0)) - base
    res['AB'][f'ndcg_dayB+{lam}'] = sj.wm(d, 'fresh', mB)
log(
    '  A->B day-B NDCG over alt10 (in-sample lam, reference): '
    + ' '.join(f'{lam} {res["AB"][f"ndcg_dayB+{lam}"]:+.5f}' for lam in (0.05, 0.1, 0.2))
)
res['half'] = []
for s_, side in enumerate(sj.halves):
    n, c = counts_half(side)
    res['half'].append(read(f'half{s_}', n, c, np.ones(len(code), bool))[0])
ok = cov_ok and res['AB']['auc_ctr'] >= 0.55
log(
    f'RULE R78 (test coverage {res["coverage_test"]["all/all"]["val_candidate"]:.4f} >= 0.10 and A->B AUC of the smoothed CTR {res["AB"]["auc_ctr"]:.4f} >= 0.55): '
    f'{"PASS" if ok else "not passed"}'
)
res['pass'] = ok
(OUT / 'r78.json').write_text(json.dumps(res, indent=1, default=float))
