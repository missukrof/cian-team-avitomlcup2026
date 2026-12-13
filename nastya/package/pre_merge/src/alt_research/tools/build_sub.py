import numpy as np, polars as pl
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'submissions'


def feats(part):
    v = pl.read_parquet(
        str(ROOT / f'data/{part}/impressions/*.parquet'),
        columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'category_id', 'f1']
        + (['target'] if part == 'val' else []),
    )
    f = (
        v.select('feed_id', 'user_id', 'timestamp')
        .sort('timestamp', 'feed_id')
        .with_columns(
            ((pl.col('user_id') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('user_id'))).alias('keep'),
            ((pl.col('timestamp') + 3 * 3600) // 86400).alias('day'),
        )
        .sort('feed_id')
    )
    cols = ['item_id', 'category_id', 'f1'] + (['target'] if part == 'val' else [])
    e = (
        v.sort('feed_id')
        .select('feed_id', *cols)
        .explode(cols)
        .with_columns(pl.col('f1').rank('dense', descending=True).over('feed_id', 'category_id').log().alias('lf1'))
    )
    return e, f


def zf(code, s, n):
    cnt = np.bincount(code, minlength=n)
    mu = np.bincount(code, s, minlength=n) / cnt
    sd = np.sqrt(np.maximum(np.bincount(code, (s - mu[code]) ** 2, minlength=n) / cnt, 0))
    return (s - mu[code]) / np.where(sd[code] > 0, sd[code], 1)


def join(e, path, name):
    d = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float64).alias(name)
    )
    j = e.select('feed_id', 'item_id').with_row_index('_r').join(d, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j[name].null_count() == 0
    return j[name].to_numpy()


e, f = feats('val')
fid = f['feed_id'].to_numpy()
code = np.searchsorted(fid, e['feed_id'].to_numpy())
n = len(fid)
t = e['target'].to_numpy().astype(float)
keep = f['keep'].to_numpy()
start = np.r_[0, np.cumsum(np.bincount(code, minlength=n))[:-1]]
npos = np.bincount(code, t, minlength=n).astype(int)
cs = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]


def ndcg(s):
    o = np.lexsort((np.random.default_rng(0).random(len(code)), -s, code))
    r = np.arange(len(code)) - start[code[o]]
    return np.bincount(code[o], t[o] / np.log2(r + 2), minlength=n) / cs[npos]


uid = f['user_id'].to_numpy().astype(np.int64)
ukey = np.where(uid == 0, -fid.astype(np.int64), uid)
dayA = f['day'].to_numpy() == f['day'].min()
halves = []
for s in range(3):
    uu = np.unique(ukey)
    side = dict(zip(uu, np.random.default_rng(100 + s).random(len(uu)) < 0.5))
    halves.append(np.array([side[u] for u in ukey]))
lf1 = e['lf1'].to_numpy()
WA = [0.005, 0.01, 0.02, 0.03, 0.05]
WB = [0.01, 0.02, 0.03]
for rg, suf in [('fresh', 'val'), ('pub', 'val_k4'), ('priv', 'val_k7')]:
    zb = zf(code, join(e, ROOT / f'interface/base96_{suf}.parquet', 'b'), n)
    nb = ndcg(zb)
    zc = zf(code, join(e, ROOT / f'deliveries/cohist1/cohist1_{suf}.parquet', 'c'), n)
    print(f'== {rg}: base {nb[keep].mean():.5f}')
    for nm, grid, fn in [
        ('A f1-rank', WA, lambda w: zb + w * lf1),
        ('B cohist', WB, lambda w: zb + w * zc),
        ('A+B (B at 0.02)', WA, lambda w: zb + w * lf1 + 0.02 * zc),
    ]:
        g = {w: ndcg(fn(w)) - nb for w in grid}
        reads = []
        for h in halves:
            for sd in (h, ~h):
                w = max(grid, key=lambda w_: g[w_][keep & sd].mean())
                reads.append(g[w][keep & ~sd].mean())
        print(
            f'   {nm:16s} '
            + ' '.join(f'w{w}:{g[w][keep].mean():+.5f}' for w in grid)
            + f' | days A/B at w={grid[1]}: {g[grid[1]][keep & dayA].mean():+.5f}/{g[grid[1]][keep & ~dayA].mean():+.5f} | se {g[grid[1]][keep].std() / np.sqrt(keep.sum()):.5f} | HONEST {np.mean(reads):+.5f} ({sum(r > 0 for r in reads)}/6)'
        )

WA_, WB_ = 0.01, 0.02
et, ft = feats('test')
fidt = ft['feed_id'].to_numpy()
codet = np.searchsorted(fidt, et['feed_id'].to_numpy())
nt = len(fidt)
bt = join(et, ROOT / 'interface/base96_test.parquet', 'b')
zbt = zf(codet, bt, nt)
zct = zf(codet, join(et, ROOT / 'deliveries/cohist1/cohist1_test.parquet', 'c'), nt)
lf1t = et['lf1'].to_numpy()
sub = pl.read_parquet(ROOT / 'data/sample_submission.parquet').select('feed_id', 'item_id')


def write(name, s):
    o = np.lexsort((et['item_id'].to_numpy(), bt, s, codet))
    st = np.r_[0, np.cumsum(np.bincount(codet, minlength=nt))[:-1]]
    rk = np.empty(len(s), np.float32)
    rk[o] = (np.arange(len(s)) - st[codet[o]] + 1).astype(np.float32)
    d = et.select('feed_id', 'item_id').with_columns(pl.Series('score', rk))
    j = sub.join(d, on=['feed_id', 'item_id'], how='left')
    assert (
        j.height == sub.height
        and j['score'].null_count() == 0
        and (j['feed_id'] == sub['feed_id']).all()
        and (j['item_id'] == sub['item_id']).all()
    )
    assert j.group_by('feed_id').agg((pl.col('score').n_unique() == pl.len()).alias('ok'))['ok'].all(), 'ties'
    j = j.with_columns(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
    )
    j.write_parquet(OUT / name, compression='zstd')
    ob = np.lexsort((et['item_id'].to_numpy(), bt, bt, codet))
    rb = np.empty(len(s), np.float32)
    rb[ob] = (np.arange(len(s)) - st[codet[ob]] + 1).astype(np.float32)
    top = np.zeros(nt, bool)
    cntt = np.bincount(codet, minlength=nt)
    ch = np.bincount(codet, (rk != rb) & (np.maximum(rk, rb) > cntt[codet] - 10), minlength=nt) > 0
    print(
        f'{name}: rows {j.height}, rows with changed rank {np.mean(rk != rb):.3f}, feeds with a change in top-10 {ch.mean():.3f}, top-1 changed in {np.mean(np.bincount(codet, (rk == cntt[codet]) & (rb != cntt[codet]), minlength=nt) > 0):.4f} of feeds'
    )


write('alt01_base96_f1rank.parquet', zbt + WA_ * lf1t)
write('alt02_base96_f1rank_cohist.parquet', zbt + WA_ * lf1t + WB_ * zct)
write('alt03_base96_cohist.parquet', zbt + WB_ * zct)
