import numpy as np
import polars as pl
import pytest

from avito_ranker_v2 import common as C
from avito_ranker_v8 import train
from avito_ranker_v8.crosspop import build as build_crosspop
from avito_ranker_v8.e4 import E4Store
from avito_ranker_v8.future import COLUMNS, FILE, block, build, store_keys


def _source(path, rng, drop=0.1, dup=True):
    keys = store_keys(path).drop('_row')
    keep = rng.random(keys.height) >= drop
    src = keys.filter(pl.Series(keep)).with_columns(
        pl.Series('adj', rng.normal(size=int(keep.sum())).astype(np.float32)),
        pl.Series('cov', (rng.random(int(keep.sum())) < 0.3).astype(np.float32)),
        pl.Series('obs', rng.integers(0, 9, int(keep.sum())).astype(np.float32)),
    )
    if dup:
        first = src.head(1).with_columns(pl.col('adj') + 2.0)
        src = pl.concat([src, first])
    return src


def test_block_maps_store_order_means_copies_and_flags_missing(env):
    rng = np.random.default_rng(0)
    path = C.STORE / 'val'
    src = _source(path, rng)
    keys = store_keys(path)
    b = block(keys, src.lazy()).astype(np.float32)
    assert b.shape == (keys.height, len(COLUMNS))
    j = keys.join(
        src.group_by('feed_id', 'item_id').agg(pl.col('adj', 'cov', 'obs').mean()),
        on=['feed_id', 'item_id'],
        how='left',
    ).sort('_row')
    present = j['adj'].is_not_null().to_numpy()
    np.testing.assert_array_equal(b[:, 3], present)
    np.testing.assert_allclose(b[present, 0], np.clip(j['adj'].to_numpy()[present], -8, 8), atol=2e-2)
    np.testing.assert_allclose(b[present, 2], np.log1p(j['obs'].to_numpy()[present]), atol=2e-2)
    assert (b[~present] == 0).all() and 0 < present.mean() < 1


def test_build_refuses_low_coverage_and_store_appends_block_before_pop6(env, tmp_path):
    rng = np.random.default_rng(1)
    for s in ('train', 'val', 'test'):
        (tmp_path / s).mkdir()
    trains = sorted(p for p in C.STORE.glob('train_*') if (p / 'cand.npz').exists())
    pl.concat([_source(p, rng, drop=0.0, dup=False) for p in trains]).write_parquet(
        tmp_path / 'train' / 'world_00.parquet'
    )
    _source(C.STORE / 'val', rng, drop=0.0).write_parquet(tmp_path / 'val' / 'fm.parquet')
    _source(C.STORE / 'test', rng, drop=0.5).write_parquet(tmp_path / 'test' / 'fm.parquet')
    with pytest.raises(SystemExit):
        build(tmp_path)
    _source(C.STORE / 'test', rng, drop=0.0).write_parquet(tmp_path / 'test' / 'fm.parquet')
    build(tmp_path)
    build_crosspop(chunk=1)
    plain = E4Store(C.STORE / 'val', 32, crosspop=True)
    st = E4Store(C.STORE / 'val', 32, crosspop=True, future=True)
    assert st.n_x == plain.n_x + len(COLUMNS)
    idx = np.arange(4)
    b, p = st.batch_np(idx), plain.batch_np(idx)
    valid = b['c_valid']
    fut = np.load(C.STORE / 'val' / FILE)
    ci = np.where(valid, st.c_off[idx, None] + np.arange(valid.shape[1]), 0)
    n_pop = plain.n_x - 5
    np.testing.assert_array_equal(b['xc'][..., :5], p['xc'][..., :5])
    np.testing.assert_array_equal(b['xc'][..., 5 : 5 + len(COLUMNS)][valid], fut[ci][valid])
    np.testing.assert_array_equal(b['xc'][..., -n_pop:], p['xc'][..., -n_pop:])

    np.testing.assert_array_equal(b['xc_alt'][..., : 5 + len(COLUMNS)], b['xc'][..., : 5 + len(COLUMNS)])
    np.testing.assert_array_equal(b['xc_alt'][..., -n_pop:], p['xc_alt'][..., -n_pop:])


def test_future_flag_trains_exports_and_rejects_other_arches(env):
    common = [
        '--train',
        'train_0_1',
        '--lmax',
        '32',
        '--d',
        '24',
        '--heads',
        '4',
        '--layers',
        '1',
        '--decoder_layers',
        '1',
        '--metrics',
        '1',
        '--metric_dim',
        '8',
        '--crosspop',
        '--future',
        '--calibrated',
        '--click_form',
        'vs_negatives',
        '--aux',
        '1',
        '--budget',
        '500',
        '--score_budget',
        '500',
        '--cycles',
        '1',
        '--max_steps',
        '6',
        '--warmup',
        '2',
        '--ckpt_every',
        '4',
        '--eval_every',
        '100',
        '--workers',
        '1',
        '--device',
        'cpu',
    ]
    with pytest.raises(SystemExit):
        train.main(['--arch', 'jx', '--tag', 'fjx'] + common)
    done = train.main(['--arch', 'e4', '--tag', 'efuture'] + common + ['--score_test'])
    assert not done['skipped_updates']
    _, cfg = train.load_model('efuture', 'cpu')
    assert cfg['future'] and cfg['n_x'] == 5 + 6 + len(COLUMNS)
    first = pl.read_parquet(C.art('e4_efuture_val.parquet'))
    assert first['score'].is_finite().all()
    train.main(['--predict_e4', 'efuture', '--device', 'cpu', '--workers', '1', '--score_budget', '500'])
    assert pl.read_parquet(C.art('e4_efuture_val.parquet')).equals(first)
