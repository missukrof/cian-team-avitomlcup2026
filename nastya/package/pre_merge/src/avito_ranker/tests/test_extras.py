import numpy as np
import polars as pl
import pytest
import torch

from avito_ranker.extras.interactions import COLUMNS as V5_COLUMNS, compute as v5_compute
from avito_ranker.extras.split_pop import (
    COLUMNS as SP_COLUMNS,
    causal_counts,
    explode_feeds,
    feed_partition,
    split_pop_layer,
)
from avito_ranker.extras.stale_stats import LAG_MAX, LAG_MIN, feed_lag
from avito_ranker.nn.extra import attach_extra, encode_extra, extra_path, load_store
from avito_ranker.nn.ranker import FeedBatcher, train_ranker

from test_nn_ranker import _toy_store


def _feeds(rows):
    return pl.DataFrame(
        rows,
        schema={
            'feed_id': pl.Int64,
            'timestamp': pl.Int64,
            'item_id': pl.List(pl.Int64),
            'history__item_id': pl.List(pl.Int64),
            'history__event_type': pl.List(pl.Int8),
        },
        orient='row',
    )


def test_causal_counts_are_strictly_earlier_other_feeds_and_windowed():
    day = 86400
    feeds = _feeds(
        [
            (1, 0, [10, 11], [10], [1]),
            (2, 100, [10], [11, 12], [2, 1]),
            (3, 100, [11], [10], [3]),
            (4, 2 * day, [10, 11, 12], [], []),
        ]
    )
    cand, hist = explode_feeds(feeds, pl.lit(0, pl.Int32))
    r = causal_counts(cand, hist, cand).sort('feed_id', 'item_id')
    get = lambda f, i: r.filter((pl.col('feed_id') == f) & (pl.col('item_id') == i)).row(0, named=True)
    assert get(1, 10)['sp_c'] == 0 and get(1, 10)['sp_h'] == 0
    assert get(2, 10)['sp_c'] == 1 and get(2, 10)['sp_h'] == 1 and get(2, 10)['sp_h1'] == 1
    assert get(3, 11)['sp_c'] == 1 and get(3, 11)['sp_h'] == 0
    g = get(4, 10)
    assert g['sp_c'] == 2 and g['sp_h'] == 2 and g['sp_h1'] == 1 and g['sp_c24'] == 0 and g['sp_h24'] == 0
    assert get(4, 11)['sp_h'] == 1 and get(4, 11)['sp_c'] == 2 and get(4, 12)['sp_h1'] == 1

    cand2, hist2 = explode_feeds(feeds, pl.when(pl.col('feed_id') <= 2).then(0).otherwise(1).cast(pl.Int32))
    r2 = causal_counts(cand2, hist2, cand2)
    assert r2.filter(pl.col('feed_id') == 4)['sp_c'].to_list() == [0, 1, 0]
    assert set(SP_COLUMNS) <= set(r.columns)


def test_feed_partition_and_lag_are_deterministic_and_in_range():
    ids = pl.Series('feed_id', np.arange(200_000, dtype=np.int64))
    p = pl.DataFrame({'feed_id': ids}).select(feed_partition(pl.col('feed_id'), 31).alias('v'))['v'].to_numpy()
    assert p.min() == 0 and p.max() == 30 and abs(np.bincount(p).std() / np.bincount(p).mean()) < 0.05
    lag = pl.DataFrame({'feed_id': ids}).select(feed_lag(pl.col('feed_id')).alias('v'))['v'].to_numpy()
    assert lag.min() == LAG_MIN and lag.max() == LAG_MAX
    assert np.array_equal(
        lag, pl.DataFrame({'feed_id': ids}).select(feed_lag(pl.col('feed_id')).alias('v'))['v'].to_numpy()
    )
    assert len(np.unique(lag)) == LAG_MAX - LAG_MIN + 1


def test_split_pop_layer_is_centred_within_feed():
    keys = pl.DataFrame({'feed_id': [1, 1, 2, 2], 'item_id': [5, 6, 5, 7]})
    counts = pl.DataFrame({'item_id': [5], 'n_hist': [3]})
    s, cov = split_pop_layer(keys, np.zeros(4), counts, 1.0)
    assert cov == 0.5 and np.allclose(s[[0, 1]].sum(), 0) and s[0] > s[1] and s[2] > s[3]


def _save_store(store, out, split):
    store.save(out / f'feeds_{split}.npz')


def test_encode_attach_roundtrip_missing_indicator_and_fingerprint(tmp_path):
    stores = {'train': _toy_store(60, seed=1), 'val': _toy_store(30, seed=2), 'test': _toy_store(20, seed=3)}
    for s, st in stores.items():
        _save_store(st, tmp_path, s)
    src = {}
    for s, st in stores.items():
        feed = np.repeat(st.feed_id, np.diff(st.offsets))
        rng = np.random.default_rng(len(s))
        a = rng.normal(size=len(feed))
        b = rng.random(len(feed))
        b[::7] = np.nan
        df = pl.DataFrame({'feed_id': feed, 'item_id': st.item_id, 'a': a, 'b.c': b}).sample(
            fraction=1.0, shuffle=True, seed=0
        )
        p = tmp_path / f'src_{s}.parquet'
        df.write_parquet(p)
        src[s] = [p]
    info = encode_extra(tmp_path, 'toy', src, n_bins=16)
    assert info['columns'] == ['x_toy_a', 'x_toy_bpc', 'x_toy_bpc_na'] and info['na_columns'] == ['b.c']
    val = load_store(tmp_path, 'val', ['toy'])
    assert (
        val.columns == ['x0', 'x1', 'x_toy_a', 'x_toy_bpc', 'x_toy_bpc_na']
        and val.n_num == 5
        and val.x_extra.dtype == np.float16
    )
    na = val.x_extra[:, 2].astype(bool)
    assert na.any() and np.all(val.x_extra[na, 1] == 0)
    assert np.array_equal(val.x, stores['val'].x)

    feed = np.repeat(stores['val'].feed_id, np.diff(stores['val'].offsets))
    raw = (
        pl.DataFrame({'feed_id': feed, 'item_id': stores['val'].item_id})
        .join(pl.read_parquet(src['val']), on=['feed_id', 'item_id'], how='left')['a']
        .to_numpy()
    )
    o = np.argsort(raw)
    assert np.all(np.diff(val.x_extra[o, 0].astype(np.float32)) >= 0)

    other = _toy_store(30, seed=9)
    with pytest.raises(ValueError, match='aligned to another'):
        attach_extra(other, tmp_path, 'val', ['toy'])
    with pytest.raises(FileNotFoundError):
        load_store(tmp_path, 'val', ['nope'])

    bad = pl.read_parquet(src['test']).head(10)
    bp = tmp_path / 'bad.parquet'
    bad.write_parquet(bp)
    with pytest.raises(ValueError, match='cover'):
        encode_extra(tmp_path, 'bad', {'train': src['train'], 'test': [bp]}, n_bins=16)

    encode_extra(tmp_path, 'toy', src, tags={'val:alt': src['val']}, n_bins=16)
    assert extra_path(tmp_path, 'val', 'toy', 'alt').exists()
    assert np.array_equal(
        load_store(tmp_path, 'val', ['toy'], tag='alt').x_extra, load_store(tmp_path, 'val', ['toy']).x_extra
    )
    assert load_store(tmp_path, 'test', ['toy'], tag='alt').n_num == 5
    with pytest.raises(ValueError, match='not saved'):
        val.save(tmp_path / 'x.npz')


def test_training_runs_on_a_store_with_extra_columns(tmp_path):
    train, val = _toy_store(200, seed=1), _toy_store(80, seed=2)
    for s, st in (('train', train), ('val', val)):
        _save_store(st, tmp_path, s)
        feed = np.repeat(st.feed_id, np.diff(st.offsets))
        pl.DataFrame(
            {
                'feed_id': feed,
                'item_id': st.item_id,
                'sig': st.target + np.random.default_rng(0).normal(0, 0.3, len(feed)),
            }
        ).write_parquet(tmp_path / f's_{s}.parquet')
    encode_extra(
        tmp_path, 'sig', {'train': [tmp_path / 's_train.parquet'], 'val': [tmp_path / 's_val.parquet']}, n_bins=16
    )
    tr, va = load_store(tmp_path, 'train', ['sig']), load_store(tmp_path, 'val', ['sig'])
    b = FeedBatcher(va, torch.device('cpu')).batch(np.array([0, 1]), pos_fill=0.0)
    assert b['x'].shape[-1] == 3
    _, res = train_ranker(
        tr,
        va,
        np.arange(20),
        {'rest': np.arange(20, 80)},
        fills=[0.0],
        d=16,
        hidden=(32,),
        dropout=0.0,
        epochs=3,
        batch_feeds=32,
        lr=3e-3,
        eval_every=20,
        device='cpu',
        seed=0,
    )
    assert res['rest'] > 0.6


def test_interactions_compute_on_a_toy_feed():
    rng = np.random.default_rng(0)
    emb = rng.integers(-60, 60, (50, 128)).astype(np.int8)
    row = {
        'category_id': [1, 1, 2, 3],
        'f3': [0.2, 0.2, 0.5, 0.9],
        'user_embedding': rng.integers(-60, 60, 128).tolist(),
        'history__category_id': [1, 2, 1, None],
        'history__event_type': [1, 2, 1, 1],
        'history__event_source': [1, 0, 2, 1],
    }
    aux = {'trans': np.full((64, 64), 1 / 64), 'prior': np.full(64, 1 / 64)}
    out = v5_compute(row, emb, np.array([0, 1, 2, -1]), np.array([3, 4, -1, 5]), aux)
    assert list(out) == V5_COLUMNS and all(v.shape == (4,) and v.dtype == np.float32 for v in out.values())
    assert np.isnan(out['xa_sim_max'][3])
    assert np.isfinite(out['xa_sim_max'][[0, 1]]).all()
    assert np.isfinite(out['xa_sim_max'][2])
    assert out['xc_cnt_0p9'].min() >= 0 and out['xl_cat_f3_gap'][3] == 0.0 and out['xl_cat_f3_gap'][0] > 0
    empty = dict(row, history__category_id=[], history__event_type=[], history__event_source=[])
    e = v5_compute(empty, emb, np.array([0, 1, 2, 3]), np.zeros(0, np.int64), aux)
    assert np.all(e['xc_cnt_0p9'] == 0) and np.isnan(e['xa_sim_max']).all()


def test_gate_pairs_runs_on_val_halves_and_applies_the_rule(tmp_path):
    from avito_ranker.config import ValidationConfig
    from avito_ranker.extras.gate import paired_gain, verdict

    val = _toy_store(200, seed=5)
    val.save(tmp_path / 'feeds_val.npz')
    feed = np.repeat(val.feed_id, np.diff(val.offsets))
    rng = np.random.default_rng(0)
    good = val.target + rng.normal(0, 0.1, len(feed))
    noise = rng.random(len(feed))
    for name, s in (('good', good), ('noise', noise)):
        pl.DataFrame({'feed_id': feed, 'item_id': val.item_id, 'score': s}).write_parquet(
            tmp_path / f'{name}_val.parquet'
        )
    vc = ValidationConfig(val_b_from_day=20720, es_fraction=0.2, seed=7)
    pairs = paired_gain(tmp_path, [tmp_path / 'good_val.parquet'], [tmp_path / 'noise_val.parquet'], vc)
    ok, a, b, m = verdict(pairs, 0.0005)
    assert ok and a > 0.1 and b > 0.1
    ok2, *_ = verdict(
        paired_gain(tmp_path, [tmp_path / 'noise_val.parquet'], [tmp_path / 'good_val.parquet'], vc), 0.0005
    )
    assert not ok2


def test_encode_tolerates_identical_duplicate_source_rows_and_refuses_conflicting_ones(tmp_path):
    """Train feed 1233995 lists four candidates twice (E41): the sources repeat the key with equal values."""
    stores = {'train': _toy_store(40, seed=1), 'val': _toy_store(20, seed=2)}
    src = {}
    for s, st in stores.items():
        _save_store(st, tmp_path, s)
        feed = np.repeat(st.feed_id, np.diff(st.offsets))
        df = pl.DataFrame(
            {'feed_id': feed, 'item_id': st.item_id, 'a': np.random.default_rng(1).normal(size=len(feed))}
        )
        df = pl.concat([df, df.head(3)])
        p = tmp_path / f'd_{s}.parquet'
        df.write_parquet(p)
        src[s] = [p]
    encode_extra(tmp_path, 'dup', src, n_bins=8)
    val = load_store(tmp_path, 'val', ['dup'])
    assert val.n_num == 3 and np.isfinite(val.x_extra.astype(np.float32)).all()
    bad = pl.read_parquet(src['val'][0])
    bad = pl.concat([bad, bad.head(1).with_columns(pl.col('a') + 1.0)])
    bp = tmp_path / 'bad.parquet'
    bad.write_parquet(bp)
    with pytest.raises(ValueError, match='conflicting'):
        encode_extra(tmp_path, 'dup2', {'train': src['train'], 'val': [bp]}, n_bins=8)
