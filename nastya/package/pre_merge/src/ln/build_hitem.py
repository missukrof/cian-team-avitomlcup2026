import argparse
from pathlib import Path

import numpy as np
import polars as pl


def tags_default():
    return [f'train_{t}_{t + 32}' for t in range(0, 512, 32)] + ['val', 'test']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--tags', default='')
    a = ap.parse_args()
    store, data = Path(a.store), Path(a.data)
    tags = a.tags.split(',') if a.tags else tags_default()
    raw = {}
    for tag in tags:
        part = tag.split('_')[0]
        if part not in raw:
            raw = {
                part: pl.scan_parquet(sorted(str(p) for p in (data / part / 'impressions').glob('*.parquet')))
                .select(pl.col('feed_id').cast(pl.Int64), 'history__item_id', 'history__category_id')
                .collect()
            }
            print(f'{part}: {raw[part].height} raw feeds', flush=True)
        out = store / tag / 'hitem.npy'
        if out.exists():
            print(f'{tag}: exists, skipped', flush=True)
            continue
        assert not (store / tag).is_symlink(), f'{store / tag} is a symlink - refusing to write through a symlink'
        with np.load(store / tag / 'feeds.npz') as f:
            fid, h_off = f['feed_id'].astype(np.int64), f['h_off']
        j = (
            pl.DataFrame({'feed_id': fid, '_o': np.arange(len(fid))})
            .join(raw[part], on='feed_id', how='left')
            .sort('_o')
        )
        assert j.height == len(fid) and j['history__item_id'].null_count() == 0, f'{tag}: feeds missing in the raw data'
        lens = j['history__item_id'].list.len().to_numpy()
        assert np.array_equal(lens, np.diff(h_off)), f'{tag}: history lengths differ from the store'
        ne = j.filter(pl.col('history__item_id').list.len() > 0)
        item = ne.select(pl.col('history__item_id').explode())['history__item_id'].to_numpy().astype(np.int32)
        cat = ne.select(pl.col('history__category_id').explode())['history__category_id'].to_numpy().astype(np.int8)
        with np.load(store / tag / 'hist.npz') as h:
            scat = h['cat'].astype(np.int8)
        assert len(item) == len(scat) == int(h_off[-1]), f'{tag}: event counts differ'
        assert np.array_equal(cat, scat), (
            f'{tag}: history categories differ - the order of events does not match the store'
        )
        tmp = store / tag / 'hitem.tmp.npy'
        np.save(tmp, item)
        tmp.rename(out)
        print(f'{tag}: {len(item)} events, categories match, {int((item == 0).sum())} unknown ids -> {out}', flush=True)


if __name__ == '__main__':
    main()
