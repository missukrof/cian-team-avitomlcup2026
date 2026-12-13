import numpy as np
import polars as pl
import pytest

from avito_ranker.debias import ips_weights, propensity
from avito_ranker.positions import add_pos_rel, fill_positions, fill_values, predict_marginal
from avito_ranker.submission import tie_free_ranks, validate


def test_tie_free_ranks_are_permutations_and_follow_score():
    frame = pl.DataFrame(
        {
            'feed_id': [1, 1, 1, 2, 2],
            'item_id': [5, 6, 7, 8, 9],
            'cos_ui': [0.1, 0.2, 0.2, 0.0, 0.0],
            'item_norm': [1.0, 1.0, 2.0, 1.0, 1.0],
        }
    )
    score = np.array([0.5, 0.9, 0.9, 0.3, 0.3])
    r = tie_free_ranks(frame, score)
    assert sorted(r[:3]) == [1, 2, 3] and sorted(r[3:]) == [1, 2]
    assert r[0] == 1 and r[2] > r[1]
    assert r[4] > r[3]


def test_validate_rejects_missing_pairs():
    template = pl.DataFrame({'feed_id': [1, 1], 'item_id': [5, 6], 'score': [0.0, 0.0]}).cast(
        {'feed_id': pl.Int32, 'item_id': pl.Int32, 'score': pl.Float32}
    )
    sub = template.with_columns(pl.Series('score', [1.0, 2.0], dtype=pl.Float32))
    assert validate(sub, template)['feeds_with_ties'] == 0
    bad = sub.with_columns(pl.Series('item_id', [5, 7], dtype=pl.Int32))
    with pytest.raises(ValueError):
        validate(bad, template)


def test_ips_weights_shape_and_clip():
    curve = np.array([0.06, 0.03, 0.02, 0.01])
    pos = np.array([0, 15, 25, 39, 39])
    target = np.array([1, 1, 0, 1, 0])
    w = ips_weights(pos, target, curve, clip=4.0, power=1.0)
    assert np.allclose(w, [1.0, 2.0, 1.0, 4.0, 1.0])
    assert np.allclose(propensity(np.array([39]), curve, 0.5), np.sqrt(1 / 6))


def test_position_fills_follow_the_model_features():
    frame = pl.DataFrame({'feed_id': [1, 1, 2], 'M': [11, 11, 3], 'x': [0.0, 1.0, 2.0]})
    abs_feats, rel_feats, none = ['x', 'pos'], ['x', 'pos', 'pos_rel'], ['x']
    assert fill_values(abs_feats, [0, 10], [0.0, 0.5]) == [0.0, 10.0]
    assert fill_values(rel_feats, [0, 10], [0.0, 0.5]) == [0.0, 0.5]
    assert fill_values(none, [0, 10], [0.0, 0.5]) == []
    a = fill_positions(frame, abs_feats, 10)
    assert a['pos'].to_list() == [10.0, 10.0, 10.0] and 'pos_rel' not in a.columns
    r = fill_positions(frame, rel_feats, 0.5)
    assert r['pos_rel'].to_list() == [0.5, 0.5, 0.5] and r['pos'].to_list() == [5.0, 5.0, 1.0]
    t = add_pos_rel(pl.DataFrame({'pos': [0, 5, 10], 'M': [11, 11, 11]}))
    assert np.allclose(t['pos_rel'].to_numpy(), [0.0, 0.5, 1.0])

    pred = lambda f: f['pos'].to_numpy() if 'pos' in f.columns else f['x'].to_numpy()
    assert np.allclose(predict_marginal(pred, frame, abs_feats, [0.0, 10.0]), 5.0)
    assert np.allclose(predict_marginal(pred, frame, none, []), [0.0, 1.0, 2.0])


def test_attach_stats_respects_lag_and_decay(tmp_path):
    import json

    from avito_ranker.stats import attach_stats

    item_day = pl.DataFrame(
        {
            'item_id': [7, 7],
            'day': [10, 12],
            'n': [10, 10],
            'clicks': [2.0, 0.0],
            'expected': [5.0, 5.0],
            'pos_sum': [50.0, 150.0],
            'category_id': [1, 1],
        }
    ).cast({'item_id': pl.Int32, 'day': pl.Int16, 'category_id': pl.Int8})
    cat_day = pl.DataFrame(
        {
            'category_id': [1, 1],
            'day': [10, 12],
            'n': [100, 100],
            'clicks': [5.0, 5.0],
            'expected': [50.0, 50.0],
            'pos_sum': [1.0, 1.0],
        }
    ).cast({'category_id': pl.Int8, 'day': pl.Int16})
    d = tmp_path / 'stats'
    d.mkdir()
    item_day.write_parquet(d / 'item_day.parquet')
    cat_day.write_parquet(d / 'cat_day.parquet')
    (d / 'scan.json').write_text(json.dumps({'global_ctr': 0.05}))
    frame = pl.DataFrame({'feed_id': [1, 1], 'item_id': [7, 8], 'category_id': [1, 1], 'day': [14, 14]})
    lag1 = attach_stats(frame, d, lag_days=1, half_life_days=2.0, smoothing=0.0)
    lag3 = attach_stats(frame, d, lag_days=3, half_life_days=2.0, smoothing=0.0)
    r1, r3 = lag1.row(0, named=True), lag3.row(0, named=True)
    assert r1['it_days'] == 2 and r3['it_days'] == 1 and r1['it_age_last'] == 2 and r3['it_age_last'] == 4

    assert np.isclose(np.expm1(r1['it_n']), 2.5 + 5.0) and np.isclose(np.expm1(r3['it_n']), 2.5)
    assert np.isclose(r3['it_ctr'], 2 / 10) and np.isclose(r3['it_ctr_exp'], 2 / 5)
    unseen = lag1.row(1, named=True)
    assert unseen['it_seen'] == 0 and unseen['it_age_first'] == 30 and unseen['it_n'] == 0
    assert lag1['it_n_pct'].to_list() == [1.0, 0.0]
