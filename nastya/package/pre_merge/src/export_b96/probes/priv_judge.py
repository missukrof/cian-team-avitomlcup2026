from __future__ import annotations
import argparse, glob
from pathlib import Path
import numpy as np
import polars as pl

ROOT = Path.cwd()
PER = 'cpu_pod_2026-11-14_rescue/ba4/tree/avito-ranker/artifacts/period/period_feats_{}.parquet'
PUB_END = 1790497920


def scored_feeds(split):
    f = pl.concat(
        [
            pl.read_parquet(x, columns=['feed_id', 'timestamp', 'user_id'])
            for x in sorted(glob.glob(str(ROOT / f'files/competition/{split}/impressions/*.parquet')))
        ]
    )
    last = f.filter(pl.col('user_id') != 0).sort('timestamp').group_by('user_id').last()['feed_id']
    return f.filter((pl.col('user_id') == 0) | pl.col('feed_id').is_in(last)).select(
        pl.col('feed_id').cast(pl.Int64), 'timestamp'
    )


def cold_share(split):
    return (
        pl.read_parquet(ROOT / PER.format(split), columns=['feed_id', 'cold_train'])
        .group_by('feed_id')
        .agg(pl.col('cold_train').cast(pl.Float64).mean().alias('cs'))
        .with_columns(pl.col('feed_id').cast(pl.Int64))
    )


def weights():
    v = scored_feeds('val').join(cold_share('val'), on='feed_id')
    t = scored_feeds('test').join(cold_share('test'), on='feed_id')
    edges = np.quantile(v['cs'].to_numpy(), np.linspace(0, 1, 11)[1:-1])
    vb = np.digitize(v['cs'].to_numpy(), edges)
    pv = np.bincount(vb, minlength=10) / len(vb)
    out = v.select('feed_id', 'timestamp')
    for name, sel in (('pub', t['timestamp'] <= PUB_END), ('priv', t['timestamp'] > PUB_END)):
        tb = np.digitize(t.filter(sel)['cs'].to_numpy(), edges)
        pt = np.bincount(tb, minlength=10) / len(tb)
        out = out.with_columns(pl.Series(f'w_{name}', (pt / pv)[vb]))
    return out


def load(path, name):
    return pl.read_parquet(ROOT / path).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64).alias(name)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', action='append', required=True)
    ap.add_argument('--mix', action='append', default=[])
    a = ap.parse_args()
    W = weights()
    files = sorted(glob.glob(str(ROOT / 'files/competition/val/impressions/*.parquet')))
    rows = (
        pl.concat([pl.read_parquet(f, columns=['feed_id', 'item_id', 'target']) for f in files])
        .explode('item_id', 'target')
        .select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('target').cast(pl.Float64))
        .unique(['feed_id', 'item_id'])
    )
    rows = rows.join(W.select('feed_id'), on='feed_id')
    specs = {}
    for m in a.model:
        name, rest = m.split('=', 1)
        parts = rest.split('@')
        for tag, p in zip(('fresh', 'k4', 'k7'), parts + [parts[0]] * (3 - len(parts))):
            col = f'{name}|{tag}'
            rows = rows.join(load(p, col), on=['feed_id', 'item_id'], how='left')
        specs[name] = len(parts) > 1
    rows = rows.sort('feed_id', 'item_id')
    fid = rows['feed_id'].to_numpy()
    y = rows['target'].to_numpy()
    start = np.r_[0, np.flatnonzero(fid[1:] != fid[:-1]) + 1]
    size = np.diff(np.r_[start, len(fid)])
    grp = np.repeat(np.arange(len(size)), size)
    rpos = np.arange(len(fid)) - start[grp]
    disc = 1 / np.log2(rpos + 2)
    npos = np.add.reduceat(y, start).astype(int)
    ideal = np.r_[0, (1 / np.log2(np.arange(size.max()) + 2)).cumsum()]
    idcg = ideal[npos]

    def z(s):
        m = np.add.reduceat(s, start) / size
        v = np.add.reduceat((s - m[grp]) ** 2, start) / size
        return (s - m[grp]) / np.sqrt(v[grp] + 1e-12)

    def nd(s):
        if np.isnan(s).any():
            raise SystemExit('missing scores')
        o = np.lexsort((y, -s, grp))
        return np.where(idcg > 0, np.add.reduceat(y[o] * disc, start) / np.maximum(idcg, 1e-12), 0.0)

    cols = {c: rows[c].to_numpy() for c in rows.columns if '|' in c}
    for mx in a.mix:
        name, parts = mx.split('=', 1)
        for tag in ('fresh', 'k4', 'k7'):
            cols[f'{name}|{tag}'] = sum(
                float(w) * z(cols[f'{n}|{tag}']) for n, w in (p.split(':') for p in parts.split(','))
            )
    W2 = W.sort('feed_id')
    feeds = pl.DataFrame({'feed_id': fid[start]}).join(W2, on='feed_id', how='left')
    late = ((feeds['timestamp'].to_numpy().astype(np.int64) + 10800) // 86400) >= 20720
    wcol = {'fresh': np.ones(len(start)), 'k4': feeds['w_pub'].to_numpy(), 'k7': feeds['w_priv'].to_numpy()}
    ess = {k: w.sum() ** 2 / (w**2).sum() for k, w in wcol.items()}
    print(f'feeds {len(start)}; ESS fresh {ess["fresh"]:.0f} public {ess["k4"]:.0f} private {ess["k7"]:.0f}')
    names = list(dict.fromkeys(c.split('|')[0] for c in cols))
    ref = names[0]
    N = {c: nd(v) for c, v in cols.items()}
    print(f'{"model":16s} {"fresh val":>22s} {"Public-like (k4,w)":>26s} {"Private-like (k7,w)":>26s}')
    for n in names:
        line = f'{n:16s}'
        for tag, lab in (('fresh', ''), ('k4', ''), ('k7', '')):
            w = wcol[tag]
            v = N[f'{n}|{tag}']
            r = N[f'{ref}|{tag}']
            mean = (w * v).sum() / w.sum()
            dd = v - r
            dm = (w * dd).sum() / w.sum()
            se = np.sqrt((w**2 * (dd - dm) ** 2).sum()) / w.sum()
            da = (w * dd)[~late].sum() / w[~late].sum()
            db = (w * dd)[late].sum() / w[late].sum()
            line += f'  {mean:.5f} {dm:+.5f}±{se:.5f} (A{da:+.5f}/B{db:+.5f})' if n != ref else f'  {mean:.5f}{"":>36s}'
        print(line)


if __name__ == '__main__':
    main()
