import dataclasses

import numpy as np
import polars as pl
import torch

from avito_ranker.nn.encoding import QuantileEncoder
from avito_ranker.nn.feeds import UINT8_SCALE, encode_rows
from avito_ranker.nn.ranker import FeedBatcher, length_bucketed_batches, score_store, train_ranker
from tests.test_nn_ranker import _toy_store


def _uint8_copy(store):
    return dataclasses.replace(store, x=np.rint(store.x.astype(np.float32) * UINT8_SCALE).astype(np.uint8))


def test_encode_rows_uint8_is_the_float_code_within_half_a_step(tmp_path):
    rng = np.random.default_rng(0)
    frame = pl.DataFrame(
        {'a': rng.normal(size=5000), 'b': rng.exponential(size=5000), 'c': rng.integers(0, 4, 5000).astype(float)}
    )
    path = tmp_path / 't.parquet'
    frame.write_parquet(path)
    enc = QuantileEncoder(128).fit(frame, ['a', 'b', 'c'])
    lf = pl.scan_parquet(path)
    f16 = encode_rows(lf, ['a', 'b', 'c'], enc, 5000, chunk_rows=1234)
    u8 = encode_rows(lf, ['a', 'b', 'c'], enc, 5000, chunk_rows=1234, dtype='uint8')
    assert f16.dtype == np.float16 and u8.dtype == np.uint8
    exact = np.stack([enc.transform_column(frame[c].to_numpy(), c) for c in ('a', 'b', 'c')], 1)
    assert np.abs(u8 / UINT8_SCALE - exact).max() <= 0.5 / UINT8_SCALE + 1e-6
    assert u8.min() == 0 and u8.max() == 255


def test_batcher_reads_uint8_codes_back_as_the_quantile_code():
    store = _toy_store(30)
    u8 = _uint8_copy(store)
    feeds = np.array([0, 4, 7, 29])
    a = FeedBatcher(store, torch.device('cpu')).prepare(feeds, pos_fill=0.0)['t']['x'].numpy()
    b = FeedBatcher(u8, torch.device('cpu')).prepare(feeds, pos_fill=0.0)['t']['x'].numpy()
    assert b.dtype == np.float32 and np.abs(a - b).max() <= 0.5 / UINT8_SCALE + 1e-3


def test_length_buckets_use_every_feed_once_in_as_many_batches_with_little_padding():
    rng = np.random.default_rng(0)
    lengths = rng.integers(1, 301, 10_007)
    order = rng.permutation(len(lengths))
    batches = length_bucketed_batches(order, lengths, 64, np.random.default_rng(1), pool_batches=20)
    assert len(batches) == -(-len(lengths) // 64)
    flat = np.concatenate(batches)
    assert np.array_equal(np.sort(flat), np.arange(len(lengths)))
    padded = sum(len(b) * lengths[b].max() for b in batches) / lengths.sum()
    plain = (
        sum(len(b) * lengths[b].max() for b in (order[i : i + 64] for i in range(0, len(order), 64))) / lengths.sum()
    )
    assert padded < 1.1 < 1.5 < plain, (padded, plain)
    again = length_bucketed_batches(order, lengths, 64, np.random.default_rng(1), pool_batches=20)
    assert all(np.array_equal(x, y) for x, y in zip(batches, again))


def test_length_sorted_scoring_gives_the_same_scores():
    train, val = _toy_store(200, seed=1), _toy_store(80, seed=2)
    model, _ = train_ranker(
        train,
        val,
        np.arange(20),
        {'rest': np.arange(20, 80)},
        fills=[0.0],
        d=16,
        hidden=(32,),
        dropout=0.0,
        epochs=1,
        batch_feeds=16,
        lr=3e-3,
        eval_every=1000,
        device='cpu',
        seed=0,
    )
    b = FeedBatcher(val, torch.device('cpu'))
    plain = score_store(model, b, None, [0.0], batch_feeds=7)
    sorted_ = score_store(model, b, None, [0.0], batch_feeds=7, sort_by_length=True)
    assert np.isfinite(plain).all() and np.allclose(plain, sorted_, atol=1e-5)


def test_training_with_length_buckets_and_uint8_store_runs_and_learns():
    train, val = _uint8_copy(_toy_store(400, seed=1)), _toy_store(200, seed=2)
    model, res = train_ranker(
        train,
        val,
        np.arange(60),
        {'rest': np.arange(60, 200)},
        fills=[0.0],
        d=32,
        hidden=(64,),
        dropout=0.0,
        epochs=6,
        batch_feeds=32,
        lr=3e-3,
        eval_every=50,
        device='cpu',
        seed=0,
        length_buckets=True,
    )
    rand = []
    for s in range(5):
        sc = np.random.default_rng(s).random(len(val.target))
        from avito_ranker.nn.ranker import ndcg_of

        rand.append(ndcg_of(val, np.arange(60, 200), sc)[0])
    assert res['rest'] > np.mean(rand) + 0.05, (res['rest'], np.mean(rand))


def test_staged_ranges_give_the_table_of_the_merge_over_whole_batches_and_free_the_staging(tmp_path):
    """build_split_stream pass 1 / 2 (stage L disk peak: the table once, not staged batches + parts)."""
    from avito_ranker.features import merge_sorted_batches, merge_staged_ranges, range_cuts, stage_by_range
    from tests.test_scale import _batches

    files, everything = _batches(tmp_path, n_batches=6, feeds_per_batch=50)
    old = tmp_path / 'old.parts'
    merge_sorted_batches(files, old, everything.height, rows_per_part=150, row_group_size=32)
    staging = tmp_path / 'staging'
    staging.mkdir()
    frames = [pl.read_parquet(f) for f in files]
    cuts = range_cuts(frames[0]['feed_id'].to_numpy(), frames[0].height * len(frames), 150)
    for b, f in enumerate(frames):
        stage_by_range(f, cuts, staging, b, row_group_size=32)
    assert len(list(staging.glob('range-*'))) == len(cuts) + 1 >= 3
    new = tmp_path / 'new.parts'
    k = merge_staged_ranges(staging, new, len(cuts) + 1, everything.height, row_group_size=32)
    parts = sorted(new.glob('part-*.parquet'))
    assert k == len(parts) >= 3 and not list(staging.glob('range-*'))
    assert pl.read_parquet(parts).equals(pl.read_parquet(sorted(old.glob('part-*.parquet'))))
    owner = pl.concat(
        [
            pl.read_parquet(p, columns=['feed_id']).unique().with_columns(pl.lit(i).alias('part'))
            for i, p in enumerate(parts)
        ]
    )
    assert owner['feed_id'].n_unique() == owner.height
    try:
        merge_staged_ranges(tmp_path / 'empty', tmp_path / 'x.parts', 3, 5)
        raise AssertionError('lost rows not detected')
    except RuntimeError:
        pass
