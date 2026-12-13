import numpy as np
import polars as pl
from click.testing import CliRunner

from avito_ranker.cli import main
from avito_ranker.f5_dynamics import adjustment, bucket_rows, buckets, fit, logit_in_order

H = 3600


def _frame(rows, target=False) -> pl.DataFrame:
    data = {
        'feed_id': [r[0] for r in rows],
        'timestamp': [r[1] for r in rows],
        'item_id': [r[2] for r in rows],
        'f5': [r[3] for r in rows],
    }
    schema = {'feed_id': pl.Int32, 'timestamp': pl.Int32, 'item_id': pl.List(pl.Int32), 'f5': pl.List(pl.Float32)}
    if target:
        data['target'], schema['target'] = [r[4] for r in rows], pl.List(pl.Int8)
    return pl.DataFrame(data, schema=schema)


def test_buckets_window_and_sign_of_the_nearest_later_impression():
    feeds = _frame(
        [
            (1, 0, [10, 11, 12], [0.5, 0.5, 0.5]),
            (2, H, [10, 11], [0.6, 0.5]),
            (3, 100, [12], [0.9]),
            (4, 8 * H, [10], [0.4]),
            (5, 0, [11], [0.5]),
            (6, 0, [13], [0.5]),
            (7, 25 * H, [13], [0.9]),
        ]
    )
    got = {(f, i): b for f, i, b in buckets(feeds).rows()}
    assert got == {
        (1, 10): 2,
        (1, 11): -1,
        (1, 12): -1,
        (2, 10): 3,
        (2, 11): -1,
        (3, 12): -1,
        (4, 10): -1,
        (5, 11): 1,
        (6, 13): -1,
        (7, 13): -1,
    }


def test_logit_in_order_keeps_the_blend_ranking_on_the_logit_scale():
    out = logit_in_order(
        np.array([1, 1, 1, 2, 2]), np.array([3.0, 1.0, 2.0, 0.0, 5.0]), np.array([10.0, 20.0, 30.0, 1.0, 2.0])
    )
    np.testing.assert_allclose(out, [30.0, 10.0, 20.0, 1.0, 2.0])


def _val_and_test(tmp_path):
    early = [(i, 0, [1000 + i, 2000 + i], [0.5, 0.5], [int(60 <= i < 80), int(i < 60)]) for i in range(100)]
    late = [
        (100 + i, H, [1000 + i, 2000 + i], [0.5 + 0.1 * c[0], 0.5 + 0.1 * c[1]], [0, 0])
        for i, (_, _, _, _, c) in enumerate(early)
    ]
    val = _frame(early + late, target=True)
    test = _frame([(1, 0, [1, 2], [0.5, 0.5]), (2, 2 * H, [1, 2], [0.5, 0.6])])
    for split, frame in (('val', val), ('test', test)):
        (tmp_path / split / 'impressions').mkdir(parents=True)
        frame.write_parquet(tmp_path / split / 'impressions' / 'part-0.parquet')
    vk = val.select('feed_id', 'item_id').explode('item_id')
    vk.with_columns(pl.Series('score', np.where(vk['item_id'].to_numpy() >= 2000, 1.0, 0.0))).write_parquet(
        tmp_path / 'm_val.parquet'
    )
    tk = test.select('feed_id', 'item_id').explode('item_id')
    tk.with_columns(pl.Series('score', np.where(tk['item_id'].to_numpy() == 1, 1.0, 0.0))).write_parquet(
        tmp_path / 'm_test.parquet'
    )
    tk.with_columns(pl.lit(0.0, dtype=pl.Float32).alias('score')).write_parquet(tmp_path / 'template.parquet')
    cfg = tmp_path / 'configs' / 'c.yaml'
    cfg.parent.mkdir()
    cfg.write_text(
        f'paths:\n  data_root: {tmp_path}\n  artifacts: {tmp_path}\n  template: {tmp_path / "template.parquet"}\nlgbm: {{}}\n'
    )
    return val, cfg


def test_fit_lifts_rise_and_no_change_in_opposite_directions(tmp_path):
    val, _ = _val_and_test(tmp_path)
    rows = val.select('feed_id', 'item_id', 'target').explode(['item_id', 'target'])
    b = bucket_rows(rows, buckets(val))
    key = np.where(rows['item_id'].to_numpy() >= 2000, 1.0, 0.0)
    f = fit(rows['feed_id'].to_numpy(), key, rows['target'].to_numpy(), b)
    assert f.a > 0 and f.clicks[2] == 80 and f.clicks[1] == 0
    assert f.lifts[2] > 0 > f.lifts[1]
    adj = adjustment(f, np.array([2, 1, -1]))
    assert adj[0] > 0 > adj[1] and adj[2] == 0


def test_submit_scores_f5_dynamics_is_off_by_default_and_moves_rows_when_asked(tmp_path):
    _, cfg = _val_and_test(tmp_path)
    runs = {}
    for flag in ([], ['--f5-dynamics']):
        out = tmp_path / f'sub{len(flag)}.parquet'
        r = CliRunner().invoke(
            main,
            [
                '--config',
                str(cfg),
                'submit-scores',
                '--scores',
                str(tmp_path / 'm_test.parquet'),
                *flag,
                '--out',
                str(out),
            ],
        )
        assert r.exit_code == 0, r.output
        runs[bool(flag)] = (
            pl.read_parquet(out).filter(pl.col('feed_id') == 1).sort('score', descending=True)['item_id'].to_list()
        )
    assert runs[False] == [1, 2]
    assert runs[True] == [2, 1]
    (tmp_path / 'm_val.parquet').unlink()
    r = CliRunner().invoke(
        main,
        [
            '--config',
            str(cfg),
            'submit-scores',
            '--scores',
            str(tmp_path / 'm_test.parquet'),
            '--f5-dynamics',
            '--out',
            str(tmp_path / 'x.parquet'),
        ],
    )
    assert r.exit_code != 0 and '_val.parquet' in r.output


def test_skip_overnight_drops_pairs_whose_later_impression_is_on_the_next_moscow_day():
    import polars as pl
    from avito_ranker.f5_dynamics import buckets

    day = 86400
    msk = 3 * 3600
    t_evening = 20718 * day - msk + 22 * 3600
    feeds = pl.DataFrame(
        {
            'feed_id': [1, 2, 3, 4],
            'timestamp': [t_evening, t_evening + 8 * 3600, t_evening - 12 * 3600, t_evening - 4 * 3600],
            'item_id': [[10], [10], [20], [20]],
            'f5': [[0.1], [0.3], [0.1], [0.3]],
        }
    )
    keep = dict(zip(*buckets(feeds).select('feed_id', 'bucket').to_dict(as_series=False).values()))
    skip = dict(zip(*buckets(feeds, skip_overnight=True).select('feed_id', 'bucket').to_dict(as_series=False).values()))
    assert keep[1] == 5 and skip[1] == -1
    assert keep[3] == 5 and skip[3] == 5
