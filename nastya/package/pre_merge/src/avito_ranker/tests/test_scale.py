import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker.data import feature_table, feature_table_exists
from avito_ranker.features import merge_sorted_batches
from avito_ranker.nn.encoding import QuantileEncoder
from avito_ranker.nn.feeds import encode_rows
from avito_ranker.nn.ranker import (
    FeedBatcher,
    HistoryFeedRanker,
    N_CATS,
    Prefetcher,
    resolve_amp,
    score_store,
    train_ranker,
)
from tests.test_nn_ranker import _toy_store
from tests.test_nn_stage_b import _toy_hist


def _batches(tmp_path, n_batches=5, feeds_per_batch=40, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.arange(10_000, 10_000 + n_batches * feeds_per_batch) * 7)
    files, frames = [], []
    for b in range(n_batches):
        feeds = np.sort(ids[b * feeds_per_batch : (b + 1) * feeds_per_batch])
        m = rng.integers(1, 6, len(feeds))
        f = pl.DataFrame(
            {
                'feed_id': np.repeat(feeds, m).astype(np.int32),
                'item_id': rng.integers(0, 10**6, m.sum()).astype(np.int32),
                'v': rng.normal(size=m.sum()),
            }
        )
        p = tmp_path / f'batch-{b:05d}.parquet'
        f.write_parquet(p, row_group_size=16)
        files.append(p)
        frames.append(f)
    return files, pl.concat(frames)


def test_external_sort_keeps_rows_orders_feeds_and_keeps_feeds_whole(tmp_path):
    files, everything = _batches(tmp_path)
    out = tmp_path / 'x.parts'
    k = merge_sorted_batches(files, out, everything.height, rows_per_part=150, row_group_size=32)
    parts = sorted(out.glob('part-*.parquet'))
    assert k == len(parts) >= 3
    merged = pl.read_parquet(parts)
    assert merged.height == everything.height
    assert (merged['feed_id'].diff().drop_nulls() >= 0).all()
    key = ['feed_id', 'item_id', 'v']
    assert merged.sort(key).equals(everything.sort(key))
    owner = pl.concat(
        [
            pl.read_parquet(p, columns=['feed_id']).unique().with_columns(pl.lit(i).alias('part'))
            for i, p in enumerate(parts)
        ]
    )
    assert owner['feed_id'].n_unique() == owner.height
    for fid in everything['feed_id'].unique().to_list()[:20]:
        assert (
            merged.filter(pl.col('feed_id') == fid)['item_id'].to_list()
            == everything.filter(pl.col('feed_id') == fid)['item_id'].to_list()
        )


def test_feature_table_resolver(tmp_path):
    with pytest.raises(FileNotFoundError):
        feature_table(tmp_path, 'train')
    assert not feature_table_exists(tmp_path, 'train')
    pl.DataFrame({'feed_id': [1]}).write_parquet(tmp_path / 'features_val.parquet')
    assert feature_table(tmp_path, 'val') == tmp_path / 'features_val.parquet'
    parts = tmp_path / 'features_train_sample.parts'
    parts.mkdir()
    for i in (1, 0, 2):
        pl.DataFrame({'feed_id': [i]}).write_parquet(parts / f'part-{i:05d}.parquet')
    got = feature_table(tmp_path, 'train')
    assert [p.name for p in got] == ['part-00000.parquet', 'part-00001.parquet', 'part-00002.parquet']
    assert pl.read_parquet(got)['feed_id'].to_list() == [0, 1, 2]
    pl.DataFrame({'feed_id': [9]}).write_parquet(tmp_path / 'features_train_sample.parquet')
    with pytest.raises(FileExistsError):
        feature_table(tmp_path, 'train')


def test_encode_rows_matches_whole_table_transform(tmp_path):
    rng = np.random.default_rng(3)
    frame = pl.DataFrame(
        {'a': rng.exponential(size=1003), 'b': rng.normal(size=1003), 'c': rng.integers(0, 5, 1003).astype(float)}
    )
    for i, chunk in enumerate((frame[:400], frame[400:])):
        chunk.write_parquet(tmp_path / f'part-{i:05d}.parquet')
    lf = pl.scan_parquet(sorted(tmp_path.glob('part-*.parquet')))
    enc = QuantileEncoder(16).fit(frame, ['a', 'b', 'c'])
    np.testing.assert_array_equal(
        encode_rows(lf, ['a', 'b', 'c'], enc, frame.height, chunk_rows=97), enc.transform(frame, ['a', 'b', 'c'])
    )


def _reference_batch(store, feeds, pos_fill):
    """Straightforward padded tensors for the same feeds (the pre-refactor algorithm)."""
    lengths = np.array([store.offsets[g + 1] - store.offsets[g] for g in feeds])
    B, L = len(feeds), lengths.max()
    x = np.zeros((B, L, store.x.shape[1]), np.float32)
    cat = np.zeros((B, L), np.int64)
    tgt = np.zeros((B, L), np.int64)
    valid = np.zeros((B, L), bool)
    pos = np.zeros((B, L), np.float32)
    tok = np.full((B, L), -1, np.int64)
    for i, g in enumerate(feeds):
        r = np.arange(store.offsets[g], store.offsets[g + 1])
        x[i, : len(r)] = store.x[r]
        cat[i, : len(r)] = np.clip(store.cat[r], 0, N_CATS - 1)
        tgt[i, : len(r)] = store.target[r]
        valid[i, : len(r)] = True
        pos[i, : len(r)] = pos_fill
        tok[i, : len(r)] = store.item_tok[r]
    return x, cat, tgt, valid, pos, tok


def test_batch_matches_reference_padding():
    store = _toy_store(25, seed=4)
    b = FeedBatcher(store, torch.device('cpu'), _toy_hist(store, L=5))
    feeds = np.array([3, 0, 17, 9])
    t = b.batch(feeds, pos_fill=0.25)
    x, cat, tgt, valid, pos, tok = _reference_batch(store, feeds, 0.25)
    np.testing.assert_allclose(t['x'].numpy(), x, atol=1e-3)
    np.testing.assert_array_equal(t['cat'].numpy(), cat)
    np.testing.assert_array_equal(t['target'].numpy(), tgt)
    np.testing.assert_array_equal(t['valid'].numpy(), valid)
    np.testing.assert_array_equal(t['pos_rel'].numpy(), pos)
    emb = store.emb.astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    np.testing.assert_allclose(t['item_e'].numpy()[valid], emb[tok[valid]], atol=1e-5)
    assert np.all(t['item_e'].numpy()[~valid] == 0)
    assert (
        t['rows'].tolist()
        == np.concatenate([np.arange(store.offsets[g], store.offsets[g + 1]) for g in feeds]).tolist()
    )
    assert t['h_e'].shape == (4, 5, 128) and t['h_valid'].dtype == torch.bool


def test_prefetcher_yields_the_sequential_batches_and_forwards_errors():
    store = _toy_store(30, seed=5)
    b = FeedBatcher(store, torch.device('cpu'))
    batches = [np.arange(i, min(i + 7, 30)) for i in range(0, 30, 7)]
    rng_a, rng_b = np.random.default_rng(9), np.random.default_rng(9)
    seq = [b.batch(fb, pos_rng=rng_a) for fb in batches]
    pre = list(Prefetcher(b, batches, depth=3, pos_rng=rng_b))
    assert len(pre) == len(seq)
    for s, p in zip(seq, pre):
        assert s['rows'].tolist() == p['rows'].tolist()
        assert torch.equal(s['pos_rel'], p['pos_rel']) and torch.equal(s['x'], p['x'])
    with pytest.raises(IndexError):
        list(Prefetcher(b, [np.array([0]), np.array([999])], depth=2))


def test_score_store_single_assembly_equals_per_fill_scoring():
    torch.manual_seed(0)
    store = _toy_store(30, seed=6)
    hist = _toy_hist(store, L=5)
    model = HistoryFeedRanker(2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=5).eval()
    b = FeedBatcher(store, torch.device('cpu'), hist)
    fills = [0.0, 0.3, 0.9]
    got = score_store(model, b, None, fills, batch_feeds=8, prefetch=2)
    ref = np.zeros(len(store.target), np.float32)
    with torch.no_grad():
        for i in range(0, store.n_feeds, 8):
            fb = np.arange(i, min(i + 8, store.n_feeds))
            acc = sum(model.score(t)[t['idx']] for t in (b.batch(fb, pos_fill=v) for v in fills))
            ref[b.batch(fb, pos_fill=0.0)['rows']] = (acc / len(fills)).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)


def test_bf16_training_and_scoring_run_on_cpu():
    train, val = _toy_store(60, seed=7), _toy_store(30, seed=8)
    th, vh = _toy_hist(train, L=5), _toy_hist(val, L=5)
    model, res = train_ranker(
        train,
        val,
        np.arange(10),
        {'x': np.arange(10, 30)},
        [0.0, 0.5],
        d=16,
        hidden=(32,),
        dropout=0.0,
        epochs=2,
        batch_feeds=16,
        lr=3e-3,
        eval_every=3,
        device='cpu',
        seed=0,
        hist_train=th,
        hist_val=vh,
        n_layers=1,
        n_heads=2,
        amp=True,
        prefetch=2,
        score_batch_feeds=16,
    )
    assert np.isfinite(res['val_scores']).all() and 0 < res['x'] <= 1
    fp32 = score_store(model, FeedBatcher(val, torch.device('cpu'), vh), None, [0.0, 0.5], 16, amp=False)
    assert np.corrcoef(fp32, res['val_scores'])[0, 1] > 0.98


def test_resolve_amp():
    cpu = torch.device('cpu')
    assert resolve_amp('auto', cpu) is False and resolve_amp('on', cpu) is True and resolve_amp(False, cpu) is False
    with pytest.raises(ValueError):
        resolve_amp('bf16', cpu)


def test_nn_train_defaults_come_from_config_section():
    import click

    from avito_ranker.cli import NN_TRAIN_DEFAULTS, _nn_train_cfg

    assert _nn_train_cfg({}) == NN_TRAIN_DEFAULTS
    got = _nn_train_cfg({'epochs': 1, 'train': {'batch_feeds': 256, 'amp': 'on'}})
    assert got['batch_feeds'] == 256 and got['amp'] == 'on' and got['epochs'] == NN_TRAIN_DEFAULTS['epochs']
    with pytest.raises(click.UsageError):
        _nn_train_cfg({'train': {'batchfeeds': 256}})


def test_benchmark_steps_reports_speed():
    from avito_ranker.nn.ranker import benchmark_steps

    store = _toy_store(40, seed=11)
    hist = _toy_hist(store, L=5)
    model = HistoryFeedRanker(2, d=16, dropout=0.0, n_layers=1, n_heads=2, max_hist=5)
    r = benchmark_steps(
        model,
        FeedBatcher(store, torch.device('cpu'), hist),
        store.n_feeds,
        batch_feeds=8,
        steps=5,
        amp=False,
        prefetch=2,
        warmup=2,
    )
    assert r['s_per_step'] > 0 and r['feeds_per_s'] > 0 and r['rows_per_step'] > 8


def test_stream_setting_applies_to_train_only():
    import click

    from avito_ranker.cli import _resolve_stream

    assert _resolve_stream('train', None, True) is True and _resolve_stream('train', None, False) is False
    assert _resolve_stream('train', False, True) is False and _resolve_stream('train', True, False) is True
    assert _resolve_stream('val', None, True) is False and _resolve_stream('test', False, True) is False
    with pytest.raises(click.UsageError):
        _resolve_stream('val', True, False)
