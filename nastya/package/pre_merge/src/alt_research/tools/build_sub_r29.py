import sys, glob, hashlib, numpy as np, polars as pl
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'data'
args = [a for a in sys.argv[1:] if not a.startswith('--')]
pub_only = '--public-only' in sys.argv
pub_from = next((int(a.split('=')[1]) for a in sys.argv if a.startswith('--pub-from=')), None)
name = args[0]
adds = []
for a in args[1:]:
    seg = None
    raw = False
    while a.rsplit(':', 1)[1] in ('long', 'short', 'raw') or a.rsplit(':', 1)[1].startswith('seg'):
        a, tag = a.rsplit(':', 1)
        if tag == 'raw':
            raw = True
        else:
            seg = tag
    adds.append((a.rsplit(':', 1)[0], float(a.rsplit(':', 1)[1]), seg, raw))
v = pl.concat(
    [
        pl.read_parquet(f, columns=['feed_id', 'timestamp', 'item_id', 'history__item_id'])
        .with_columns(pl.col('history__item_id').list.len().alias('hl'))
        .drop('history__item_id')
        for f in sorted(glob.glob(str(D / 'test/impressions/*.parquet')))
    ]
).sort('feed_id')
et = v.explode('item_id')
fidt = v['feed_id'].to_numpy()
codet = np.searchsorted(fidt, et['feed_id'].to_numpy())
nt = len(fidt)
cntt = np.bincount(codet, minlength=nt)
st = np.r_[0, np.cumsum(cntt)[:-1]]
pub = v['timestamp'].to_numpy() <= 1790497920


def col(path):
    b = (
        pl.read_parquet(path)
        .select(
            pl.col('feed_id').cast(pl.Int64),
            pl.col('item_id').cast(pl.Int64),
            pl.col('score').cast(pl.Float64).alias('x'),
        )
        .unique(['feed_id', 'item_id'])
    )
    j = (
        et.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64))
        .with_row_index('_r')
        .join(b, on=['feed_id', 'item_id'], how='left')
        .sort('_r')
    )
    assert j['x'].null_count() == 0, path
    return j['x'].to_numpy()


def zf(x):
    mu = np.bincount(codet, x, minlength=nt) / cntt
    sd = np.sqrt(np.maximum(np.bincount(codet, (x - mu[codet]) ** 2, minlength=nt) / cntt, 0))
    return (x - mu[codet]) / np.where(sd[codet] > 0, sd[codet], 1)


bt = col(ROOT / 'interface/base96_test.parquet')
a05 = zf(bt) + 0.3 * np.maximum(col(ROOT / 'deliveries/f5t2/f5t2_test.parquet'), 0)
x = a05.copy()
Mrow = cntt[codet]

SEGF = np.digitize(cntt, [30.5, 60.5, 120.5, 200.5]) * 2 + (v['hl'].to_numpy() >= 50)
SEGR = SEGF[codet]
xa = None
for i, (p, w, seg, raw) in enumerate(adds):
    if pub_from is not None and i == pub_from:
        xa = x.copy()
    g = (
        1.0
        if seg is None
        else (
            (SEGR == int(seg[3:])) if seg.startswith('seg') else (Mrow > 120) if seg == 'long' else (Mrow <= 60)
        ).astype(float)
    )
    x = x + w * g * (col(p) if raw else zf(col(p)))
if pub_only:
    x = np.where(pub[codet], x, a05)
if xa is not None:
    x = np.where(pub[codet], x, xa)
it = et['item_id'].to_numpy()


def ranks(s):
    o = np.lexsort((it, bt, s, codet))
    r = np.empty(len(s), np.float32)
    r[o] = (np.arange(len(s)) - st[codet[o]] + 1).astype(np.float32)
    return r


rk = ranks(x)
r05 = ranks(a05)
sub = pl.read_parquet(D / 'sample_submission.parquet').select('feed_id', 'item_id')
j = sub.join(
    et.select('feed_id', 'item_id').with_columns(pl.Series('score', rk)), on=['feed_id', 'item_id'], how='left'
)
assert (
    j.height == sub.height
    and j['score'].null_count() == 0
    and (j['feed_id'] == sub['feed_id']).all()
    and (j['item_id'] == sub['item_id']).all()
)
out = ROOT / f'submissions/{name}.parquet'
j.with_columns(
    pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
).write_parquet(out, compression='zstd')
ref = pl.read_parquet(ROOT / 'submissions/alt05_base96_f5pos.parquet')
dif = (ref['score'] != j['score'].cast(pl.Float32)).to_numpy()
ch = np.bincount(codet, rk != r05, minlength=nt) > 0
top = np.bincount(codet, (rk == cntt[codet]) & (r05 != cntt[codet]), minlength=nt) > 0
print(
    f'{out.name}: sha256 {hashlib.sha256(out.read_bytes()).hexdigest()[:12]} | rows differing from the sent alt05 file {dif.sum()} | feeds changed vs alt05 recipe Public {ch[pub].mean():.3f} / Private {ch[~pub].mean():.3f}, top-1 changed Public {top[pub].mean():.4f} / Private {top[~pub].mean():.4f}'
)
