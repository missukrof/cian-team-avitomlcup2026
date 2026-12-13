import numpy as np

from avito_ranker.features import _translate, gather_rows


def test_gather_rows_matches_fancy_indexing():
    rng = np.random.default_rng(0)
    table = rng.integers(-127, 127, (10_000, 8)).astype(np.int8)
    uniq = np.unique(rng.integers(0, 10_000, 3_000))
    sub = gather_rows(table, uniq, chunk_rows=777)
    assert np.array_equal(sub, table[uniq])


def test_translate_maps_indices_and_keeps_missing():
    uniq = np.array([3, 10, 42, 100])
    raw = np.array([42, -1, 3, 100, 10])
    assert np.array_equal(_translate(raw, uniq), [2, -1, 0, 3, 1])
