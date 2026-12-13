import pytest
import numpy as np
import polars as pl

from avito_ranker.fit import load_matrix
from avito_ranker.positions import add_pos_rel


def test_load_matrix_matches_direct_read_across_slices(tmp_path):
    rng = np.random.default_rng(0)
    n = 1000
    frame = pl.DataFrame(
        {
            'feed_id': np.repeat(np.arange(50), 20).astype(np.int32),
            'item_id': rng.integers(0, 10_000, n).astype(np.int32),
            'target': (rng.random(n) < 0.05).astype(np.int8),
            'pos': np.tile(np.arange(20), 50).astype(np.int16),
            'M': np.full(n, 20, np.float32),
            'a': rng.normal(size=n).astype(np.float32),
            'b': rng.normal(size=n).astype(np.float32),
        }
    )
    path = tmp_path / 't.parquet'
    frame.write_parquet(path, row_group_size=128)
    feats = ['a', 'M', 'b', 'pos', 'pos_rel']
    X, meta = load_matrix(path, feats, chunk_rows=300)
    ref = add_pos_rel(frame).select(feats).to_numpy().astype(np.float32)
    assert X.dtype == np.float32 and X.flags.c_contiguous
    np.testing.assert_array_equal(X, ref)
    assert meta.columns == ['feed_id', 'item_id', 'target'] and meta.height == n


def test_submit_scores_blends_rank_average_across_key_dtypes(tmp_path):
    import polars as pl
    from click.testing import CliRunner

    from avito_ranker.cli import main

    template = pl.DataFrame({'feed_id': [1, 1, 1, 2, 2], 'item_id': [10, 11, 12, 20, 21]}).with_columns(
        pl.all().cast(pl.Int32)
    )
    template.with_columns(pl.lit(0.0, dtype=pl.Float32).alias('score')).write_parquet(tmp_path / 'template.parquet')
    a = template.with_columns(pl.Series('score', [0.1, 0.9, 0.5, 0.2, 0.8]))
    b = template.with_columns(pl.all().cast(pl.Int64)).with_columns(pl.Series('score', [0.5, 0.1, 0.9, 0.8, 0.2]))
    a.write_parquet(tmp_path / 'a.parquet')
    b.write_parquet(tmp_path / 'b.parquet')
    cfg = tmp_path / 'configs' / 'c.yaml'
    cfg.parent.mkdir()
    cfg.write_text(
        f'paths:\n  data_root: {tmp_path}\n  artifacts: {tmp_path}\n  template: {tmp_path / "template.parquet"}\nlgbm: {{}}\n'
    )
    out = tmp_path / 'sub.parquet'
    r = CliRunner().invoke(
        main,
        [
            '--config',
            str(cfg),
            'submit-scores',
            '--scores',
            str(tmp_path / 'a.parquet'),
            '--scores',
            str(tmp_path / 'b.parquet'),
            '--out',
            str(out),
        ],
    )
    assert r.exit_code == 0, r.output
    sub = pl.read_parquet(out).sort('feed_id', 'item_id')

    s1 = sub.filter(pl.col('feed_id') == 1)
    assert s1.filter(pl.col('item_id') == 12)['score'][0] == s1['score'].max() == 3.0

    s2 = sub.filter(pl.col('feed_id') == 2)
    assert s2.filter(pl.col('item_id') == 21)['score'][0] > s2.filter(pl.col('item_id') == 20)['score'][0]

    a.with_columns(pl.Series('score', [0.1, float('nan'), 0.5, 0.2, 0.8])).write_parquet(tmp_path / 'nan.parquet')
    r = CliRunner().invoke(
        main, ['--config', str(cfg), 'submit-scores', '--scores', str(tmp_path / 'nan.parquet'), '--out', str(out)]
    )
    assert r.exit_code != 0 and 'NaN' in r.output


def _ranking_toy(seed, n_feeds=200, m=15):
    rng = np.random.default_rng(seed)
    n = n_feeds * m
    a, b = rng.normal(size=n).astype(np.float32), rng.normal(size=n).astype(np.float32)
    feed = np.repeat(np.arange(n_feeds), m).astype(np.int32)
    score = 1.5 * a - b + rng.normal(scale=0.5, size=n)
    target = np.zeros(n, np.int8)
    for g in range(n_feeds):
        rows = slice(g * m, (g + 1) * m)
        target[g * m + int(np.argmax(score[rows]))] = 1
    return np.c_[a, b], target, feed


def test_catboost_backend_learns_ranking_with_the_shared_protocol(tmp_path):

    pytest.importorskip('catboost')
    from avito_ranker.fit import CatBoostBackend
    from avito_ranker.metrics import ndcg_fast

    X, y, feed = _ranking_toy(0)
    Xv, yv, fv = _ranking_toy(1, n_feeds=100)
    be = CatBoostBackend(
        {'iterations': 60, 'learning_rate': 0.2, 'depth': 3, 'thread_count': 2, 'early_stopping_rounds': 20}
    )
    assert be.params['loss_function'] == 'YetiRank'
    be.build(X, y, feed, Xv, yv, fv, ['a', 'b'])
    fitted = be.train(seed=0)
    assert 1 <= fitted.best <= 60
    got = ndcg_fast(fv, yv, fitted.predict(Xv))
    random = ndcg_fast(fv, yv, np.random.default_rng(0).random(len(yv)))
    assert got > random + 0.15, (got, random)
    path = tmp_path / f'm{be.ext}'
    fitted.save(path)
    assert path.exists() and path.stat().st_size > 0
