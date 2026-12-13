import json

import numpy as np
import polars as pl
import pytest
import torch
from click.testing import CliRunner

from avito_ranker.extras.covis import COLUMNS, build_split, snapshots, train_meta
from avito_ranker.extras.stale_stats import build as build_st
from avito_ranker.nn.extra import encode_extra, encode_tagged, extra_path, load_store
from avito_ranker.stats import STAT_FEATURES
from test_nn_ranker import _toy_store
from tests.test_covis import _brute, _ts, _write
from tests.test_numeric import _cli_setup

HALF_LIFE, SMOOTH, G = 3.0, 20.0, 0.02


def _stats_dir(tmp_path, items, cats):
    rows = []
    for k, it in enumerate(items):
        days = [20714] if it % 5 == 0 else [20705, 20710] + ([20714] if it % 2 else [])
        for d in days:
            rows.append((int(it), d, 10 + k % 7, float(k % 3), 2.0 + k % 4, 30.0 * (1 + k % 5), int(cats[k])))
    sd = tmp_path / 'stats'
    sd.mkdir()
    item_day = pl.DataFrame(
        rows,
        schema={
            'item_id': pl.Int32,
            'day': pl.Int16,
            'n': pl.UInt32,
            'clicks': pl.Float32,
            'expected': pl.Float32,
            'pos_sum': pl.Float32,
            'category_id': pl.Int8,
        },
        orient='row',
    )
    item_day.write_parquet(sd / 'item_day.parquet')
    item_day.group_by('category_id', 'day').agg(
        pl.col('n').sum(), pl.col('clicks', 'expected', 'pos_sum').sum()
    ).write_parquet(sd / 'cat_day.parquet')
    (sd / 'scan.json').write_text(json.dumps({'global_ctr': G}))
    return sd, item_day


def test_st_cutoff_day_uses_only_train_days_up_to_the_cutoff_with_decay_from_the_feed_day(tmp_path):
    store = _toy_store(40, seed=4)
    store.item_id = store.item_id % 200 + 1
    store.save(tmp_path / 'feeds_val.npz')
    items, first = np.unique(store.item_id, return_index=True)
    sd, item_day = _stats_dir(tmp_path, items, store.cat[first])
    own = pl.concat(
        [
            pl.read_parquet(p)
            for p in build_st(tmp_path, 'val', sd, tmp_path / 'own', HALF_LIFE, SMOOTH, log=lambda *_: None)
        ]
    )
    cut = pl.concat(
        [
            pl.read_parquet(p)
            for p in build_st(
                tmp_path, 'val', sd, tmp_path / 'c2', HALF_LIFE, SMOOTH, cutoff_day=20713, log=lambda *_: None
            )
        ]
    )
    assert own.columns == cut.columns == ['feed_id', 'item_id', *STAT_FEATURES] and own.height == cut.height == len(
        store.item_id
    )
    day = pl.DataFrame({'feed_id': store.feed_id, 'fday': store.day.astype(np.int32)})
    c = cut.join(day, on='feed_id')

    want = (
        c.select('feed_id', 'item_id', 'fday')
        .unique()
        .join(item_day.with_columns(pl.col('item_id').cast(pl.Int64)), on='item_id', how='left')
        .filter(pl.col('day') <= 20713)
        .group_by('feed_id', 'item_id')
        .agg((pl.col('n').cast(pl.Float64) * 0.5 ** ((pl.col('fday') - pl.col('day')) / HALF_LIFE)).sum().alias('w'))
    )
    j = c.join(want, on=['feed_id', 'item_id'], how='left')
    np.testing.assert_allclose(j['it_n'].to_numpy(), np.log1p(j['w'].fill_null(0.0).to_numpy()), rtol=1e-5)
    new_items = c['item_id'].to_numpy() % 5 == 0
    assert (
        new_items.any()
        and np.all(c['it_seen'].to_numpy()[new_items] == 0)
        and np.all(c['it_seen'].to_numpy()[~new_items] == 1)
    )
    o = own.join(day, on='feed_id')
    assert np.all(o['it_seen'].to_numpy() == 1)
    assert np.all(c['it_age_last'].to_numpy()[~new_items] >= 20718 - 20713)
    assert (c['it_n'] <= o['it_n'] + 1e-6).all()
    with pytest.raises(ValueError, match='not before'):
        build_st(tmp_path, 'val', sd, tmp_path / 'bad', cutoff_day=20718, log=lambda *_: None)
    with pytest.raises(ValueError, match='excludes'):
        build_st(tmp_path, 'val', sd, tmp_path / 'bad2', cutoff_day=20713, day_shift=4, log=lambda *_: None)


def test_cv_build_split_with_a_cutoff_day_counts_only_earlier_snapshots_of_other_people(tmp_path):
    rng = np.random.default_rng(5)
    rows, train_hist = [], []
    for k in range(70):
        L = int(rng.integers(0, 60))
        items = rng.integers(0, 20, L).tolist()
        types = rng.integers(1, 4, L).tolist()
        rows.append((k, int(rng.integers(1, 25)), _ts(20702 + k % 12), [0], items, types))
        train_hist.append((k, items, types))
    files = [_write(tmp_path / f't{p}.parquet', rows[p::2]) for p in range(2)]
    target = []
    for k in range(10):
        L = int(rng.integers(0, 10))
        target.append(
            (
                1000 + k,
                int(rng.integers(1, 25)),
                _ts(20718),
                rng.integers(0, 20, 6).tolist(),
                rng.integers(0, 20, L).tolist(),
                rng.integers(1, 4, L).tolist(),
            )
        )
    vf = _write(tmp_path / 'v.parquet', target)
    meta = train_meta(files)
    persons = np.array([t[1] for t in target])
    for cutoff in (20707, None):
        got = build_split([vf], files, passes=2, cutoff_day=cutoff, log=lambda *_: None)
        keep = snapshots(meta, int(meta['day'].max()) if cutoff is None else cutoff, persons)
        assert cutoff is None or int(keep['day'].max()) <= cutoff
        want = _brute(
            train_hist,
            set(keep['feed_id'].to_list()),
            [(f, h, t) for f, _, _, _, h, t in target],
            [(f, b) for f, _, _, it, _, _ in target for b in set(it)],
        )
        assert got.height == len(want)
        for r in got.iter_rows(named=True):
            w = want[(r['feed_id'], r['item_id'])]
            for c in COLUMNS:
                assert r[c] == pytest.approx(w[c], rel=1e-5, abs=1e-6), (cutoff, c, r, w)
    early = build_split([vf], files, passes=1, cutoff_day=20707, log=lambda *_: None).sort('feed_id', 'item_id')
    full = build_split([vf], files, passes=1, log=lambda *_: None).sort('feed_id', 'item_id')
    assert set(snapshots(meta, 20707, persons)['feed_id']) != set(
        snapshots(meta, int(meta['day'].max()), persons)['feed_id']
    )
    assert np.abs(early['l20'].to_numpy() - full['l20'].to_numpy()).max() > 0
    with pytest.raises(ValueError, match='after the last train day'):
        build_split([vf], files, cutoff_day=20730, log=lambda *_: None)


def _sources(tmp_path, stores, scale=1.0, nan_every=7, tag=''):
    src = {}
    for s, st in stores.items():
        feed = np.repeat(st.feed_id, np.diff(st.offsets))
        rng = np.random.default_rng(len(s))
        a = rng.normal(size=len(feed)) * scale
        b = rng.random(len(feed))
        b[::nan_every] = np.nan
        p = tmp_path / f'src{tag}_{s}.parquet'
        pl.DataFrame({'feed_id': feed, 'item_id': st.item_id, 'a': a, 'b': b}).sample(
            fraction=1.0, shuffle=True, seed=1
        ).write_parquet(p)
        src[s] = [p]
    return src


def test_encode_tagged_equals_a_full_encode_and_leaves_the_untagged_files_alone(tmp_path):
    stores = {'train': _toy_store(60, seed=1), 'val': _toy_store(30, seed=2), 'test': _toy_store(20, seed=3)}
    one, two = tmp_path / 'one', tmp_path / 'two'
    for d in (one, two):
        d.mkdir()
        for s, st in stores.items():
            st.save(d / f'feeds_{s}.npz')
    src = _sources(tmp_path, stores)
    alt = _sources(tmp_path, {'val': stores['val']}, scale=0.5, nan_every=3, tag='alt')['val']
    encode_extra(one, 'toy', src, n_bins=16)
    before = {p.name: p.read_bytes() for p in one.glob('xext_*')}
    info = encode_tagged(one, 'toy', {'val:c2': alt})
    encode_extra(two, 'toy', src, tags={'val:c2': alt}, n_bins=16)
    for p in before:
        if p != 'xext_toy.json':
            assert (one / p).read_bytes() == before[p], p
    a = load_store(one, 'val', ['toy'], tag='c2').x_extra
    assert np.array_equal(a, load_store(two, 'val', ['toy'], tag='c2').x_extra)
    assert not np.array_equal(a, load_store(one, 'val', ['toy']).x_extra)
    assert (
        set(info['splits']) == {'train', 'val', 'test', 'val:c2'}
        and info['splits']['val:c2']['missing_share']['b'] > 0.3
    )
    assert json.loads((one / 'xext_toy.json').read_text())['splits'].keys() == info['splits'].keys()
    with pytest.raises(FileNotFoundError, match='not encoded'):
        encode_tagged(one, 'nope', {'val:c2': alt})
    with pytest.raises(ValueError, match='bad tag'):
        encode_tagged(one, 'toy', {'val': alt})
    bad = tmp_path / 'bad.parquet'
    pl.read_parquet(alt).rename({'b': 'z'}).write_parquet(bad)
    with pytest.raises(ValueError, match='columns differ'):
        encode_tagged(one, 'toy', {'val:c3': [bad]})


def test_reuse_edges_cli_and_rescore_with_the_tag_reproduce_the_own_scores_and_change_with_the_tag(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    stores = {s: load_store(out, s) for s in ('train', 'val', 'test')}
    src = {}
    for s, st in stores.items():
        feed = np.repeat(st.feed_id, np.diff(st.offsets))
        p = tmp_path / f'blk_{s}.parquet'
        pl.DataFrame(
            {
                'feed_id': feed,
                'item_id': st.item_id,
                'sig': st.target + np.random.default_rng(0).normal(0, 0.3, len(feed)),
            }
        ).write_parquet(p)
        src[s] = p
    feed = np.repeat(stores['val'].feed_id, np.diff(stores['val'].offsets))
    cut = tmp_path / 'blk_val_c2.parquet'
    pl.DataFrame(
        {'feed_id': feed, 'item_id': stores['val'].item_id, 'sig': np.random.default_rng(1).normal(0, 0.3, len(feed))}
    ).write_parquet(cut)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    r = run('nn-extra-encode', '--name', 'blk', *[f'--source={s}={p}' for s, p in src.items()])
    assert r.exit_code == 0, r.output
    r = run('nn-train', '--label', 'T', '--history', '--epochs', '1', '--extra', 'blk')
    assert r.exit_code == 0, r.output
    stem = next(p.stem for p in out.glob('T_*.pt') if not p.stem.endswith(('_last', '_ema0.9995')))
    assert (
        run(
            'nn-extra-encode',
            '--name',
            'blk',
            '--reuse-edges',
            '--source',
            f'val={src["val"]}',
            '--tagged',
            f'val:c2={cut}',
        ).exit_code
        != 0
    )
    assert run('nn-extra-encode', '--name', 'blk', '--reuse-edges').exit_code != 0
    r = run('nn-extra-encode', '--name', 'blk', '--reuse-edges', '--tagged', f'val:c2={cut}')
    assert r.exit_code == 0 and 'saved train edges' in r.output and extra_path(out, 'val', 'blk', 'c2').exists(), (
        r.output
    )
    r = run('rescore', '--model', str(out / f'{stem}.pt'), '--split', 'val', '--label', 'own')
    assert r.exit_code == 0, r.output
    r = run('rescore', '--model', str(out / f'{stem}.pt'), '--split', 'val', '--extra-tag', 'c2', '--label', 'cut')
    assert r.exit_code == 0, r.output
    orig, own, cutv = (pl.read_parquet(out / f'{n}_val.parquet')['score'].to_numpy() for n in (stem, 'own', 'cut'))
    np.testing.assert_allclose(own, orig, rtol=1e-5, atol=1e-6)
    assert np.abs(cutv - own).max() > 1e-3

    for args in (
        ['--kind', 'st', '--split', 'val', '--cutoff-day', '20713'],
        ['--kind', 'sp', '--split', 'val', '--tag', 'c2', '--cutoff-day', '20713'],
        ['--kind', 'cv', '--split', 'train', '--tag', 'c2', '--cutoff-day', '20713'],
        ['--kind', 'st', '--split', 'val', '--tag', 'c2'],
    ):
        r = run('extra-build', *args)
        assert r.exit_code == 2 and 'Usage' in r.output, (args, r.output)


def test_extra_build_stats_dir_control_and_cutoff_equal_the_direct_builds_and_respect_the_scope(tmp_path):
    from avito_ranker.cli import main

    out, cfg = _cli_setup(tmp_path)
    stores = {s: load_store(out, s) for s in ('val', 'test')}
    items = np.unique(np.concatenate([st.item_id for st in stores.values()]))
    cats = np.zeros(len(items), np.int64)
    sd, _ = _stats_dir(tmp_path, items, cats)
    run = lambda *a: CliRunner().invoke(main, ['--config', str(cfg), *a])
    read = lambda d: pl.concat([pl.read_parquet(p) for p in sorted(d.glob('*.parquet'))]).sort('feed_id', 'item_id')
    r = run('extra-build', '--kind', 'st', '--split', 'val', '--tag', 'chk', '--stats-dir', str(sd))
    assert r.exit_code == 0 and f'item stats {sd}' in r.output, r.output
    build_st(out, 'val', sd, tmp_path / 'own', HALF_LIFE, SMOOTH, log=lambda *_: None)
    assert read(out / 'extra_src' / 'st_val_chk').equals(read(tmp_path / 'own'))
    r = run(
        'extra-build', '--kind', 'st', '--split', 'val', '--tag', 'c2', '--cutoff-day', '20713', '--stats-dir', str(sd)
    )
    assert r.exit_code == 0, r.output
    build_st(out, 'val', sd, tmp_path / 'cut', HALF_LIFE, SMOOTH, cutoff_day=20713, log=lambda *_: None)
    assert read(out / 'extra_src' / 'st_val_c2').equals(read(tmp_path / 'cut'))
    assert not read(tmp_path / 'cut').equals(read(tmp_path / 'own'))
    assert not (out / 'extra_src' / 'item_stats').exists()

    (sd / 'scan.json').write_text(json.dumps({'global_ctr': G, 'splits': ['val']}))
    assert run('extra-build', '--kind', 'st', '--split', 'val', '--tag', 'chk2', '--stats-dir', str(sd)).exit_code == 0
    empty = tmp_path / 'empty'
    empty.mkdir()
    for args in (
        ['--kind', 'st', '--split', 'test', '--tag', 'chk', '--stats-dir', str(sd)],
        ['--kind', 'st', '--split', 'train', '--stats-dir', str(sd)],
        ['--kind', 'cv', '--split', 'val', '--tag', 'c2', '--cutoff-day', '20713', '--stats-dir', str(sd)],
        ['--kind', 'st', '--split', 'val', '--tag', 'chk', '--stats-dir', str(empty)],
        ['--kind', 'st', '--split', 'val', '--tag', 'stale', '--stats-dir', str(sd), '--cutoff-day', '20713'],
        ['--kind', 'st', '--split', 'train', '--tag', 'chk', '--stats-dir', str(sd)],
    ):
        r = run('extra-build', *args)
        assert r.exit_code == 2 and 'Usage' in r.output, (args, r.output)
