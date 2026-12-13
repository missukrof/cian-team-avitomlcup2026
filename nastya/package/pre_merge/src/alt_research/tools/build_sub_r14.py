import glob, hashlib, numpy as np, polars as pl
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'data'
domc = pl.read_parquet(ROOT / 'analysis/cache/dom_clicked_items.parquet')['item_id']


def load(part):
    v = pl.concat(
        [
            pl.read_parquet(
                f, columns=['feed_id', 'user_id', 'timestamp', 'item_id'] + (['target'] if part == 'val' else [])
            )
            for f in sorted(glob.glob(str(D / f'{part}/impressions/*.parquet')))
        ]
    ).sort('feed_id')
    f = (
        v.select('feed_id', 'user_id', 'timestamp')
        .sort('timestamp', 'feed_id')
        .with_columns(
            ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep')
        )
        .sort('feed_id')
    )
    return (
        v,
        f,
        v.explode(['item_id'] + (['target'] if part == 'val' else [])).with_columns(
            pl.col('timestamp').cast(pl.Int64).alias('ts'), pl.int_range(pl.len()).alias('r')
        ),
    )


def col(e, path):
    b = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').alias('x')
    )
    j = e.select('feed_id', 'item_id').with_row_index('_r').join(b, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['x'].null_count() == 0
    return j['x'].to_numpy().astype(float)


def zf(code, n, x):
    cnt = np.bincount(code, minlength=n)
    mu = np.bincount(code, x, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (x - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (x - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def recipes(zb, t2, p, fd, fv):
    a6 = zb + 0.3 * np.maximum((t2 + p) / 2, 0)
    return {
        'alt04': zb + 0.2 * t2,
        'alt05': zb + 0.3 * np.maximum(t2, 0),
        'alt06': a6,
        'alt07': a6 + 0.05 * fd,
        'alt08': a6 + 0.05 * fd + 0.3 * fv,
    }


v, f, e = load('val')
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(float)
keep = f['keep'].to_numpy()
cnt = np.bincount(code, minlength=n)
start = np.r_[0, np.cumsum(cnt)[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]


def ndcg(x):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -x, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


s = (
    e.sort('item_id', 'ts', 'feed_id')
    .with_columns(
        (pl.col('target').cum_sum().over('item_id') - pl.col('target')).alias('vc'),
        pl.col('ts').shift(1).over('item_id').alias('tp'),
    )
    .sort('r')
)
fv = ((s['vc'].to_numpy() > 0) & (s['tp'] < s['ts']).fill_null(False).to_numpy()).astype(float)
fd = e['item_id'].is_in(domc).to_numpy().astype(float)
t2 = col(e, ROOT / 'deliveries/f5t2/f5t2_val.parquet')
p = col(e, ROOT / 'deliveries/f5t2/extra/f5p_val.parquet')
print(f'val: rows with random-display train click {fd.mean():.4f}, clicked earlier in val {fv.mean():.4f}')
for rg, suf in [('fresh', 'val'), ('pub-like', 'val_k4'), ('priv-like', 'val_k7')]:
    zb = zf(code, n, col(e, ROOT / f'interface/base96_{suf}.parquet'))
    nb = ndcg(zb)
    R = recipes(zb, t2, p, fd, fv)
    N = {k: ndcg(x) for k, x in R.items()}
    print(
        f'{rg}: '
        + ' | '.join(
            f'{k} {(N[k] - nb)[keep].mean():+.5f} (vs alt04 {(N[k] - N["alt04"])[keep].mean():+.5f} ± {(N[k] - N["alt04"])[keep].std() / np.sqrt(keep.sum()):.5f})'
            for k in R
            if k != 'alt04'
        )
        + f' | alt04 {(N["alt04"] - nb)[keep].mean():+.5f}'
    )

vt, ft, et = load('test')
fidt = ft['feed_id'].to_numpy()
codet = np.searchsorted(fidt, et['feed_id'].to_numpy())
nt = len(fidt)
cntt = np.bincount(codet, minlength=nt)
st = np.r_[0, np.cumsum(cntt)[:-1]]
bt = col(et, ROOT / 'interface/base96_test.parquet')
zbt = zf(codet, nt, bt)
t2t = col(et, ROOT / 'deliveries/f5t2/f5t2_test.parquet')
pt = col(et, ROOT / 'deliveries/f5t2/extra/f5p_test.parquet')
valclicked = e.filter(pl.col('target') > 0)['item_id'].unique()
fvt = et['item_id'].is_in(valclicked).to_numpy().astype(float)
fdt = et['item_id'].is_in(domc).to_numpy().astype(float)
print(f'test: rows with random-display train click {fdt.mean():.4f}, item clicked in val {fvt.mean():.4f}')
it = et['item_id'].to_numpy()
sub = pl.read_parquet(D / 'sample_submission.parquet').select('feed_id', 'item_id')
pub = ft['timestamp'].to_numpy() <= 1790497920


def ranks(x):
    o = np.lexsort((it, bt, x, codet))
    r = np.empty(len(x), np.float32)
    r[o] = (np.arange(len(x)) - st[codet[o]] + 1).astype(np.float32)
    return r


RT = recipes(zbt, t2t, pt, fdt, fvt)
r04 = ranks(RT['alt04'])
for k, name in [
    ('alt05', 'alt05_base96_f5pos'),
    ('alt06', 'alt06_base96_f5pos_avg'),
    ('alt07', 'alt07_base96_f5pos_avg_domclick'),
    ('alt08', 'alt08_base96_f5pos_avg_domclick_valclick'),
]:
    rk = ranks(RT[k])
    j = sub.join(
        et.select('feed_id', 'item_id').with_columns(pl.Series('score', rk)), on=['feed_id', 'item_id'], how='left'
    )
    assert (
        j.height == sub.height
        and j['score'].null_count() == 0
        and (j['feed_id'] == sub['feed_id']).all()
        and (j['item_id'] == sub['item_id']).all()
    )
    assert j.group_by('feed_id').agg((pl.col('score').n_unique() == pl.len()).alias('ok'))['ok'].all()
    out = ROOT / f'submissions/{name}.parquet'
    j.with_columns(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
    ).write_parquet(out, compression='zstd')
    top = np.bincount(codet, (rk == cntt[codet]) & (r04 != cntt[codet]), minlength=nt) > 0
    ch = np.bincount(codet, rk != r04, minlength=nt) > 0
    print(
        f'{out.name}: sha256 {hashlib.sha256(out.read_bytes()).hexdigest()[:12]} | vs alt04: feeds changed Public {ch[pub].mean():.3f} / Private {ch[~pub].mean():.3f}, top-1 changed Public {top[pub].mean():.4f} / Private {top[~pub].mean():.4f}'
    )
