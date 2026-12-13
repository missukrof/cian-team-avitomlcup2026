import numpy as np
import polars as pl
from click.testing import CliRunner

from avito_ranker.cli import main
from avito_ranker.future_history import LIFT, apply_boost, future_history_boost, later_feed_pairs


def _feeds() -> pl.DataFrame:
    rows = [
        (1, 100, 7, [10, 11, 12], [1, 2], [1, 1]),
        (2, 200, 7, [20, 21, 10], [11, 12, 1, 2], [1, 3, 1, 1]),
        (3, 100, 0, [30, 31], [5, 6, 7, 8, 9], [1, 1, 1, 1, 1]),
        (4, 300, 0, [40], [31, 5, 6, 7, 8, 9, 99], [1] * 7),
        (5, 50, 0, [50], [31, 5, 6, 7, 8, 9], [1] * 6),
        (6, 100, 8, [60], [], []),
        (7, 100, 8, [70], [60], [1]),
    ]
    return pl.DataFrame(
        {
            'feed_id': [r[0] for r in rows],
            'timestamp': [r[1] for r in rows],
            'user_id': [r[2] for r in rows],
            'item_id': [r[3] for r in rows],
            'history__item_id': [r[4] for r in rows],
            'history__event_type': [r[5] for r in rows],
        },
        schema={
            'feed_id': pl.Int32,
            'timestamp': pl.Int32,
            'user_id': pl.Int32,
            'item_id': pl.List(pl.Int32),
            'history__item_id': pl.List(pl.Int32),
            'history__event_type': pl.List(pl.Int8),
        },
    )


def test_feeds_of_one_person_are_linked_by_user_and_by_history_signature():
    pairs = later_feed_pairs(_feeds())
    assert set(map(tuple, pairs.rows())) == {(1, 2), (3, 4), (5, 4)}

    assert set(map(tuple, later_feed_pairs(_feeds(), k=6).rows())) == {(1, 2), (5, 4)}


def test_candidates_seen_in_a_later_history_are_lifted_type_1_first():
    b = future_history_boost(_feeds())
    assert {(f, i): v for f, i, v in b.rows()} == {(1, 10): -0.5, (1, 11): 2, (1, 12): 1, (3, 31): 2}
    keys = pl.DataFrame({'feed_id': [1, 1, 1, 3, 3, 2], 'item_id': [10, 11, 12, 30, 31, 20]})
    out = apply_boost(keys, np.array([3.0, 1.0, 2.0, 2.0, 1.0, 5.0]), b)
    np.testing.assert_allclose(out, [3.0 - 0.5 * LIFT, 1.0 + 2 * LIFT, 2.0 + LIFT, 2.0, 1.0 + 2 * LIFT, 5.0])


def test_submit_scores_future_history_is_off_by_default_and_lifts_when_asked(tmp_path):
    feeds = _feeds()
    (tmp_path / 'test' / 'impressions').mkdir(parents=True)
    feeds.write_parquet(tmp_path / 'test' / 'impressions' / 'part-0.parquet')
    keys = feeds.select('feed_id', 'item_id').explode('item_id')
    keys.with_columns(pl.lit(0.0, dtype=pl.Float32).alias('score')).write_parquet(tmp_path / 'template.parquet')
    keys.with_columns(pl.Series('score', -np.arange(keys.height, dtype=np.float64))).write_parquet(
        tmp_path / 's.parquet'
    )
    cfg = tmp_path / 'configs' / 'c.yaml'
    cfg.parent.mkdir()
    cfg.write_text(
        f'paths:\n  data_root: {tmp_path}\n  artifacts: {tmp_path}\n  template: {tmp_path / "template.parquet"}\nlgbm: {{}}\n'
    )
    runs = {}
    for flag in ([], ['--future-history']):
        out = tmp_path / f'sub{len(flag)}.parquet'
        r = CliRunner().invoke(
            main,
            ['--config', str(cfg), 'submit-scores', '--scores', str(tmp_path / 's.parquet'), *flag, '--out', str(out)],
        )
        assert r.exit_code == 0, r.output
        runs[bool(flag)] = (
            pl.read_parquet(out).filter(pl.col('feed_id') == 1).sort('score', descending=True)['item_id'].to_list()
        )
    assert runs[False] == [10, 11, 12]
    assert runs[True] == [11, 12, 10]
