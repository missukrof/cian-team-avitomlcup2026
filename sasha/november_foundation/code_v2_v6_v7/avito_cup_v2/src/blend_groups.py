"""Structured blend without per-model weight fitting: models are split into groups (e.g. joint-stream models / decoders);
inside a group the per-feed z-scores are averaged, the group average is z-normalised again, groups are summed with the given
weights. Only the group weights are free (1-2 numbers), so the val number is almost not inflated by fitting.
usage: python blend_groups.py --groups "runA,runB,..." "runC,runD" --gw 1 0.5 [--out sub.parquet --val_out val.parquet]"""

import os, json, argparse, hashlib
import numpy as np

try:
    from cup import load_part, ndcg_flat
except ImportError:
    from cupnp import load_part, ndcg_flat
from blend import znorm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='+', required=True)
    ap.add_argument('--gw', nargs='+', type=float, required=True)
    ap.add_argument('--root', default='./tmp/cup2/data')
    ap.add_argument('--runs_dir', default='./tmp/cup2/runs')
    ap.add_argument('--out', default='')
    ap.add_argument('--val_out', default='')
    ap.add_argument(
        '--sample',
        default=os.path.join(os.path.expanduser(os.environ.get('AVITO_RAW', '.')), 'sample_submission.parquet'),
    )
    a = ap.parse_args()
    G = [g.split(',') for g in a.groups]
    assert len(G) == len(a.gw)
    val = load_part(a.root, 'val')
    test = load_part(a.root, 'test')
    off = val['c_off']
    y = np.asarray(val['c_target'])
    toff = test['c_off']
    day = (val['ts'].astype(np.int64) + 3 * 3600) // 86400
    early = day <= day.min() + 1

    def grp(part_off, fname):
        return [znorm(sum(znorm(np.load(f'{a.runs_dir}/{r}/{fname}'), part_off) for r in g), part_off) for g in G]

    def rep(tag, s):
        nd = ndcg_flat(s.astype(np.float32), y, off)
        print(f'{tag:44s} all {nd.mean():.5f} early {nd[early].mean():.5f} late {nd[~early].mean():.5f}', flush=True)
        return nd

    V = grp(off, 'val_zs.npy')
    for g, v in zip(G, V):
        rep(f'group of {len(g)}: {g[0][:22]}...', v)
    if len(G) == 2:
        for w in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
            rep(f'group1 + {w} * group2', V[0] + w * V[1])
    sv = sum(w * v for w, v in zip(a.gw, V)).astype(np.float32)
    nd = rep('BLEND with --gw ' + ' '.join(map(str, a.gw)), sv)
    if not a.out:
        return
    import polars as pl

    if a.val_out:
        pl.DataFrame(
            {
                'feed_id': np.repeat(val['feed_id'], np.diff(off)),
                'item_id': np.load(f'{a.root}/val/c_item.npy'),
                'score': sv,
                'target': y,
            }
        ).write_parquet(a.val_out, compression='zstd')
        print('WROTE val scores', a.val_out)
    T = grp(toff, 'test_zs.npy')
    sc = sum(w * t for w, t in zip(a.gw, T)).astype(np.float32)
    assert np.isfinite(sc).all()
    mine = pl.DataFrame(
        {
            'feed_id': np.repeat(test['feed_id'], np.diff(toff)),
            'item_id': np.load(f'{a.root}/test/c_item.npy'),
            'score': sc,
        }
    )
    mine = mine.with_columns(k=pl.int_range(pl.len()).over(['feed_id', 'item_id']))
    samp = pl.read_parquet(a.sample)
    samp = samp.drop('score').with_columns(k=pl.int_range(pl.len()).over(['feed_id', 'item_id']))
    sub = samp.join(mine, on=['feed_id', 'item_id', 'k'], how='left').drop('k')
    assert len(sub) == len(samp) == len(mine), (len(sub), len(samp), len(mine))
    assert sub['score'].null_count() == 0
    sub = sub.with_columns(
        pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32), pl.col('score').cast(pl.Float32)
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sub.write_parquet(a.out, compression='zstd')
    md5 = hashlib.md5(open(a.out, 'rb').read()).hexdigest()
    json.dump(
        {
            'groups': G,
            'group_weights': a.gw,
            'val_all': float(nd.mean()),
            'val_early': float(nd[early].mean()),
            'val_late': float(nd[~early].mean()),
            'md5': md5,
            'rows': len(sub),
        },
        open(a.out + '.json', 'w'),
    )
    print('WROTE', a.out, md5, len(sub))


if __name__ == '__main__':
    main()
