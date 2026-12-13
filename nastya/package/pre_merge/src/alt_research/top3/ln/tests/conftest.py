import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
DAY0 = 20702


def _part(rng, n_feeds, n_table, part, day_lo, day_hi, feed0):
    M = rng.integers(5, 40, n_feeds)
    M[rng.random(n_feeds) < 0.15] = rng.integers(50, 70, int((rng.random(n_feeds) < 0.15).sum()) or 1)[0]
    H = rng.integers(0, 60, n_feeds)
    H[rng.random(n_feeds) < 0.05] = 0
    user = rng.integers(1, max(3, n_feeds // 2), n_feeds).astype(np.int32)
    user[rng.random(n_feeds) < 0.1] = 0
    day = rng.integers(day_lo, day_hi + 1, n_feeds)
    ts = (day * 86400 - 10800 + rng.integers(0, 86400, n_feeds)).astype(np.int32)
    nc, nh = int(M.sum()), int(H.sum())
    tgt = np.zeros(nc, np.int8)
    off = np.r_[0, np.cumsum(M)]
    pos = np.full(nc, -1, np.int16)
    for i in range(n_feeds):
        if part != 'test' and rng.random() < 0.9:
            tgt[off[i] + rng.integers(0, M[i], rng.integers(1, 3))] = 1
        if part == 'train':
            pos[off[i] : off[i + 1]] = np.sort(rng.choice(M[i] + 20, M[i], replace=False))
    ce = rng.integers(0, n_table, nc).astype(np.int32)
    ce[rng.random(nc) < 0.03] = -1
    he = rng.integers(0, n_table, nh).astype(np.int32)
    he[rng.random(nh) < 0.1] = -1
    typ = rng.integers(1, 11, nh).astype(np.int8)
    typ[rng.random(nh) < 0.5] = 1
    src = np.where(typ == 1, rng.integers(1, 4, nh), 0).astype(np.int8)
    f = rng.random((nc, 5)).astype(np.float32)
    f[rng.random(nc) < 0.1, 4] = 0.0
    f[:, 0] = np.round(f[:, 0] * 8) / 8
    return dict(
        feeds=dict(
            feed_id=(feed0 + np.arange(n_feeds)).astype(np.int32),
            ts=ts,
            user_id=user,
            uemb=rng.integers(-100, 100, (n_feeds, 128)).astype(np.int8),
            c_off=off.astype(np.int64),
            h_off=np.r_[0, np.cumsum(H)].astype(np.int64),
        ),
        cand=dict(
            item=rng.integers(0, 400, nc).astype(np.int32),
            eidx=ce,
            cat=rng.integers(0, 54, nc).astype(np.int8),
            f=f,
            tgt=tgt,
            pos=pos,
        ),
        hist=dict(eidx=he, cat=rng.integers(0, 54, nh).astype(np.int8), typ=typ, src=src),
    )


@pytest.fixture(scope='session')
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp('ln')
    rng = np.random.default_rng(0)
    store, data, assets = root / 'store', root / 'data', root / 'assets'
    sizes = {'train': 3000, 'val': 800, 'test': 800}
    for part, n in sizes.items():
        d = data / part / 'item_embeddings'
        d.mkdir(parents=True)
        cent = rng.normal(size=(12, 128))
        tab = np.clip(
            np.round((cent[rng.integers(0, 12, n)] + 0.6 * rng.normal(size=(n, 128))) * 20), -127, 127
        ).astype(np.int8)
        tab.tofile(d / 'data.memmap')
        (d / 'data.meta').write_text(json.dumps({'dtype': 'int8', 'shape': [n, 128], 'order': 'C'}))
    spec = [
        ('train_0_32', 260, 'train', DAY0, DAY0 + 8, 1000),
        ('train_32_64', 260, 'train', DAY0 + 7, DAY0 + 14, 5000),
        ('val', 120, 'val', DAY0 + 16, DAY0 + 18, 9000),
        ('test', 60, 'test', DAY0 + 20, DAY0 + 23, 12000),
    ]
    feed_ids, p = [], []
    for tag, n, part, lo, hi, f0 in spec:
        z = _part(rng, n, sizes[part], part, lo, hi, f0)
        (store / tag).mkdir(parents=True)
        for k in ('feeds', 'cand', 'hist'):
            np.savez(store / tag / f'{k}.npz', **z[k])
        nh = len(z['hist']['eidx'])
        np.save(
            store / tag / 'hitem.npy', np.where(rng.random(nh) < 0.05, 0, rng.integers(1, 400, nh)).astype(np.int32)
        )
        if part == 'train':
            feed_ids.append(z['feeds']['feed_id'])
            p.append(np.where(rng.random(n) < 0.3, 0.95, 0.02))
    assets.mkdir()
    fid = np.concatenate(feed_ids).astype(np.int64)
    o = np.argsort(fid)
    np.savez(assets / 'rand_p.npz', feed_id=fid[o], p=np.concatenate(p)[o].astype(np.float32))
    return dict(store=store, data=data, assets=assets, root=root, tags='train_0_32,train_32_64')
