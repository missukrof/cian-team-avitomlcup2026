import numpy as np
import polars as pl
import pytest
from click.testing import CliRunner

from avito_ranker.submission import blend_scores


def _old_rank_blend(feed, scores):
    """submit-scores before --blend (sub №20-№22): mean of average ranks + 1e-4 * the first model's rank."""
    blend = np.zeros(len(feed))
    for i, s in enumerate(scores):
        r = (
            pl.DataFrame({'feed_id': feed, 'score': s})
            .with_columns(pl.col('score').rank('average').over('feed_id').alias('r'))['r']
            .to_numpy()
        )
        blend += r / len(scores)
        if i == 0:
            blend += 1e-4 * r
    return blend


def _order(feed_scores):
    return list(np.argsort(-feed_scores, kind='stable'))


def test_rank_blend_is_bit_identical_to_the_old_submit_scores():
    rng = np.random.default_rng(0)
    feed = np.repeat(np.arange(50), rng.integers(2, 40, 50))
    scores = [rng.normal(size=len(feed)).astype(np.float32) for _ in range(5)]
    scores[1][::3] = 0.0
    assert np.array_equal(blend_scores(feed, scores, 'rank'), _old_rank_blend(feed, scores))


def test_rrf_weights_top_picks_where_the_rank_average_ties():

    feed = np.zeros(4, np.int64)
    first = np.array([1.0, 4.0, 3.0, 2.0])
    second = np.array([4.0, 3.0, 2.0, 1.0])
    assert _order(blend_scores(feed, [first, second], 'rank')) == [1, 2, 0, 3]
    rrf = blend_scores(feed, [first, second], 'rrf', rrf_k=1.0)
    assert _order(rrf) == [1, 0, 2, 3]
    assert rrf[0] == pytest.approx(0.70) and rrf[2] == pytest.approx(1 / 3 + 1 / 4)


def test_rrf_exact_ties_go_to_the_first_model_and_large_k_gives_the_rank_order():
    feed = np.zeros(3, np.int64)
    a, b = np.array([3.0, 2.0, 1.0]), np.array([2.0, 3.0, 1.0])
    assert _order(blend_scores(feed, [a, b], 'rrf')) == [0, 1, 2]
    assert _order(blend_scores(feed, [b, a], 'rrf')) == [1, 0, 2]

    rng = np.random.default_rng(1)
    feed = np.repeat(np.arange(30), 25)
    scores = [rng.normal(size=len(feed)) for _ in range(4)]
    big = blend_scores(feed, scores, 'rrf', rrf_k=1e4)
    rank_mean = blend_scores(feed, scores, 'rank')
    for f in range(30):
        sl = slice(25 * f, 25 * f + 25)
        rs, bg = rank_mean[sl], big[sl]
        higher = rs[:, None] > rs[None, :] + 0.01
        assert higher.sum() > 250 and (bg[:, None] > bg[None, :])[higher].all()


def test_blend_rejects_unknown_method_and_bad_k():
    feed, s = np.zeros(2, np.int64), [np.array([1.0, 2.0])]
    with pytest.raises(ValueError):
        blend_scores(feed, s, 'mean')
    with pytest.raises(ValueError):
        blend_scores(feed, s, 'rrf', rrf_k=0.0)


def test_submit_scores_cli_rrf_writes_a_tie_free_submission(tmp_path):
    from avito_ranker.cli import main

    rng = np.random.default_rng(2)
    feed = np.repeat(np.arange(1, 21), 12).astype(np.int32)
    item = np.arange(len(feed), dtype=np.int32)
    pl.DataFrame({'feed_id': feed, 'item_id': item, 'score': np.zeros(len(feed), np.float32)}).write_parquet(
        tmp_path / 't.parquet'
    )
    paths = []
    for i in range(3):
        p = tmp_path / f'm{i}_test.parquet'
        s = np.round(rng.normal(size=len(feed)), 1)
        pl.DataFrame({'feed_id': feed, 'item_id': item, 'score': s}).sample(
            fraction=1.0, shuffle=True, seed=i
        ).write_parquet(p)
        paths += ['--scores', str(p)]
    cfg = tmp_path / 'configs' / 'c.yaml'
    cfg.parent.mkdir()
    cfg.write_text(
        f'paths:\n  data_root: {tmp_path}\n  artifacts: {tmp_path / "art"}\n  template: {tmp_path / "t.parquet"}\n'
        'validation:\n  val_b_from_day: 20720\nlgbm: {}\n'
    )
    out = tmp_path / 'sub.parquet'
    r = CliRunner().invoke(
        main, ['--config', str(cfg), 'submit-scores', *paths, '--blend', 'rrf', '--rrf-k', '5', '--out', str(out)]
    )
    assert r.exit_code == 0, r.output
    assert 'blend rrf k 5' in r.output and "'feeds_with_ties': 0" in r.output
    sub = pl.read_parquet(out)
    frames = [pl.read_parquet(paths[2 * i + 1]) for i in range(3)]
    keys = frames[0].select('feed_id', 'item_id')
    aligned = [keys.join(f, on=['feed_id', 'item_id'], how='left')['score'].to_numpy() for f in frames]
    want = keys.with_columns(pl.Series('b', blend_scores(keys['feed_id'].to_numpy(), aligned, 'rrf', 5.0)))
    got = want.join(sub, on=['feed_id', 'item_id'])
    for _, g in got.group_by('feed_id'):
        assert _order(g['b'].to_numpy()) == _order(g['score'].to_numpy())
