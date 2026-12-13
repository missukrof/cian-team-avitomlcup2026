import math

import numpy as np
import polars as pl
import pytest

from avito_ranker.data import MSK_OFFSET
from avito_ranker.extras.covis import build_groups, snapshots, target_parts, train_meta
from avito_ranker.extras.covis_full import (
    COLUMNS_FULL,
    FORMS_FULL,
    HALF,
    build_full,
    build_split_full,
    design_full,
    pair_totals,
)

SCHEMA = {
    'feed_id': pl.Int64,
    'user_id': pl.Int64,
    'timestamp': pl.Int64,
    'item_id': pl.List(pl.Int64),
    'history__item_id': pl.List(pl.Int64),
    'history__event_type': pl.List(pl.Int8),
}
DAY = 20710


def _ts(day, hour=12):
    return day * 86400 - MSK_OFFSET + hour * 3600


def _write(path, rows):
    pl.DataFrame(rows, schema=SCHEMA, orient='row').write_parquet(path)
    return path


def _brute(train_rows, keep_ids, split_rows):
    """The definition by plain loops: pair counts over the kept snapshots, then the per-row features."""
    A = {a for r in split_rows for a in r[4]}
    B = {b for r in split_rows for b in r[3]}
    c = {}
    for fid, _, _, _, items, _ in train_rows:
        if fid not in keep_ids:
            continue
        for i, b in enumerate(items):
            if b not in B:
                continue
            for j, a in enumerate(items):
                if a == b or a not in A:
                    continue
                d = abs(j - i)
                v = c.setdefault((a, b), [0, 0, 0, 0.0])
                v[0] += 1
                v[1] += d <= 100
                v[2] += d <= 50
                v[3] += 0.5 ** (d / HALF)
    feats = {}
    for fid, _, _, cands, h, _ in split_rows:
        first = {}
        for i, a in enumerate(h):
            first.setdefault(a, i)
        for b in set(cands):
            row = dict.fromkeys(COLUMNS_FULL, 0.0)
            for a, i in first.items():
                v = c.get((a, b))
                if not v:
                    continue
                row['n256'] += 1
                row['n100'] += v[1] > 0
                row['n50'] += v[2] > 0
                row['rn256'] += 0.5 ** (i / 32.0)
                row['l256'] += math.log1p(v[0])
                row['ld256'] += math.log1p(v[3])
            feats[(fid, b)] = row
    return c, feats


def _as_dict(df):
    return {(r['feed_id'], r['item_id']): {c: r[c] for c in COLUMNS_FULL} for r in df.iter_rows(named=True)}


def _assert_equal(got, want):
    assert set(got) == set(want)
    for k, w in want.items():
        for c in COLUMNS_FULL:
            assert got[k][c] == pytest.approx(w[c], rel=1e-5, abs=1e-6), (k, c, got[k][c], w[c])


def _random_world(tmp_path, seed=0, n_train=60, n_files=4, vocab=40):
    rng = np.random.default_rng(seed)
    train = []
    for f in range(n_train):
        user = int(rng.integers(0, 25))
        n = int(rng.choice([0, 3, 40, 130, 256]))
        items = rng.integers(1, vocab, n).tolist()
        train.append(
            (
                1000 + f,
                user,
                _ts(DAY - int(rng.integers(0, 6)), int(rng.integers(0, 24))),
                [1],
                items,
                rng.integers(0, 3, n).tolist(),
            )
        )
    files = [_write(tmp_path / f't{i}.parquet', train[i::n_files]) for i in range(n_files)]
    split = []
    for f in range(6):
        n = int(rng.choice([0, 5, 60, 256]))
        split.append(
            (
                f + 1,
                [3, 7, 0, 0, 77, 78][f],
                _ts(DAY + 4),
                rng.integers(1, vocab + 5, 12).tolist(),
                rng.integers(1, vocab, n).tolist(),
                rng.integers(0, 3, n).tolist(),
            )
        )
    sfile = _write(tmp_path / 'split.parquet', split)
    return train, files, split, sfile


@pytest.mark.parametrize('passes,step,vocab', [(1, 32, 40), (3, 1, 40), (7, 2, 40), (4, 3, 700)])
def test_features_equal_the_brute_force_count_for_any_pass_and_chunk_layout(tmp_path, passes, step, vocab):
    train, files, split, sfile = _random_world(tmp_path, vocab=vocab)
    out = build_split_full([sfile], files, passes=passes, step=step, log=lambda *_: None)
    keep = set(snapshots(train_meta(files), DAY, np.array([r[1] for r in split]))['feed_id'].to_list())
    assert keep and len(keep) < len(train)
    pairs, want = _brute(train, keep, split)
    assert max(v[0] for v in pairs.values()) > 1 and any(v[0] > v[1] > v[2] for v in pairs.values())
    if vocab > 100:
        assert any(v[2] == 0 for v in pairs.values()) and any(
            0 < w['n50'] < w['n100'] < w['n256'] for w in want.values()
        )
    _assert_equal(_as_dict(out), want)
    assert out.height == len(want) and out.schema == {
        'feed_id': pl.Int64,
        'item_id': pl.Int64,
        **{c: pl.Float32 for c in COLUMNS_FULL},
    }
    assert (out['n256'] >= out['n100']).all() and (out['n100'] >= out['n50']).all() and (out['n256'] > 0).any()


def test_the_n50_column_is_the_n50_of_the_window_50_module(tmp_path):
    _, files, split, sfile = _random_world(tmp_path, seed=3, vocab=700)
    imp = pl.read_parquet(sfile)
    keep = snapshots(train_meta(files), DAY, imp['user_id'].to_numpy())
    parts = target_parts(imp)
    old = build_groups([{**parts, 'keep': keep}], files, window=50, passes=3, log=lambda *_: None)[0]
    new = build_full(parts, keep, files, passes=2, log=lambda *_: None)
    j = old.select('feed_id', 'item_id', pl.col('n50').alias('old')).join(
        new, on=['feed_id', 'item_id'], how='full', coalesce=True
    )
    assert j.height == old.height == new.height and (j['old'] == j['n50']).all() and (j['n50'] > 0).any()
    assert (j['n256'] > j['n50']).any()


def test_distance_bands_far_pairs_count_only_in_the_whole_history(tmp_path):
    hist = [0] * 256
    hist[0], hist[40], hist[90], hist[250] = 5, 6, 7, 8
    hist = [x if x else 900 + i for i, x in enumerate(hist)]
    f = _write(tmp_path / 't.parquet', [(1, 11, _ts(DAY), [1], hist, [1] * 256)])
    s = _write(tmp_path / 's.parquet', [(50, 99, _ts(DAY + 3), [5, 4], [6, 7, 8], [1, 1, 1])])
    out = build_split_full([s], [f], passes=2, log=lambda *_: None)
    r = _as_dict(out)
    assert r[(50, 4)] == dict.fromkeys(COLUMNS_FULL, 0.0)
    got = r[(50, 5)]
    assert (got['n50'], got['n100'], got['n256']) == (1.0, 2.0, 3.0)
    assert got['rn256'] == pytest.approx(1 + 0.5 ** (1 / 32) + 0.5 ** (2 / 32), rel=1e-6)
    assert got['l256'] == pytest.approx(3 * math.log(2), rel=1e-6)
    assert got['ld256'] == pytest.approx(sum(math.log1p(0.5 ** (d / HALF)) for d in (40, 90, 250)), rel=1e-6)


def test_repeated_items_give_occurrence_pairs_and_an_item_never_links_to_itself(tmp_path):
    f = _write(tmp_path / 't.parquet', [(1, 11, _ts(DAY), [1], [5, 6, 5, 6, 6], [1] * 5)])
    s = _write(tmp_path / 's.parquet', [(50, 99, _ts(DAY + 3), [5, 6], [6, 5], [1, 1])])
    keep = snapshots(train_meta([f]), DAY)
    tot = pair_totals(pl.DataFrame({'item_id': [5, 6]}), pl.DataFrame({'item_id': [5, 6]}), keep, [f]).sort('a', 'b')
    assert tot.select('a', 'b', 'call').rows() == [(5, 6, 6), (6, 5, 6)]
    r = _as_dict(build_split_full([s], [f], passes=1, log=lambda *_: None))
    assert (
        r[(50, 5)]['n256'] == 1.0
        and r[(50, 6)]['n256'] == 1.0
        and r[(50, 5)]['l256'] == pytest.approx(math.log(7), rel=1e-6)
    )


def test_leak_rules_split_persons_late_snapshots_and_earlier_snapshots_never_contribute(tmp_path):
    link = [5, 6]
    rows = [
        (1, 7, _ts(DAY - 3), [1], link, [1, 1]),
        (2, 8, _ts(DAY + 1), [1], link, [1, 1]),
        (3, 8, _ts(DAY - 2), [1], [9, 9], [1, 1]),
        (4, 9, _ts(DAY - 4), [1], link, [1, 1]),
        (5, 9, _ts(DAY - 1), [1], [9, 9], [1, 1]),
    ]
    f = _write(tmp_path / 't.parquet', rows)
    s = _write(tmp_path / 's.parquet', [(50, 7, _ts(DAY + 3), [5], [6], [1])])
    out = build_split_full([s], [f], passes=1, cutoff_day=DAY, log=lambda *_: None)
    assert _as_dict(out)[(50, 5)] == dict.fromkeys(COLUMNS_FULL, 0.0)

    f2 = _write(tmp_path / 't2.parquet', rows + [(6, 10, _ts(DAY), [1], link, [1, 1])])
    assert _as_dict(build_split_full([s], [f2], passes=1, cutoff_day=DAY, log=lambda *_: None))[(50, 5)]['n256'] == 1.0
    with pytest.raises(ValueError, match='after the last train day'):
        build_split_full([s], [f], cutoff_day=DAY + 9, log=lambda *_: None)


def test_every_candidate_row_is_present_once_and_empty_inputs_give_zeros(tmp_path):
    f = _write(tmp_path / 't.parquet', [(1, 11, _ts(DAY), [1], [], [])])
    s = _write(
        tmp_path / 's.parquet', [(50, 99, _ts(DAY + 3), [5, 5, 6], [], []), (51, 0, _ts(DAY + 3), [5], [6, 6], [1, 1])]
    )
    out = build_split_full([s], [f], passes=3, log=lambda *_: None).sort('feed_id', 'item_id')
    assert out.select('feed_id', 'item_id').rows() == [(50, 5), (50, 6), (51, 5)]
    assert out.select(COLUMNS_FULL).to_numpy().sum() == 0.0
    with pytest.raises(ValueError, match='passes'):
        build_split_full([s], [f], passes=0, log=lambda *_: None)


def test_design_full_forms():
    v = {
        'n50': np.array([0.0, 1, 2]),
        'n100': np.array([0.0, 1, 3]),
        'n256': np.array([0.0, 2, 4]),
        'rn256': np.array([0.0, 1.5, 2.0]),
        'l256': np.array([0.0, 1.4, 6.0]),
        'ld256': np.array([0.0, 0.3, 1.1]),
    }
    widths = {'w1': 2, 'w2': 3, 'w3': 4, 'w4': 1, 'w5': 6}
    for form in FORMS_FULL:
        X = design_full(v, form)
        assert X.shape == (3, widths[form]) and np.all(X[0] == 0) and np.isfinite(X).all()
    X = design_full(pl.DataFrame(v), 'w5')
    assert np.allclose(X[2], [1.0, math.log(5), math.log(3), 1.5, math.log(4), math.log(2.1)])
    with pytest.raises(ValueError, match='form'):
        design_full(v, 'w9')
    with pytest.raises(ValueError, match='finite'):
        design_full({**v, 'n256': np.array([0.0, np.nan, 1.0])}, 'w1')
