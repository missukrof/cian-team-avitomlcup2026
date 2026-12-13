import os
from collections import namedtuple

import numpy as np
import pytest

from avito_ranker.nn import storage
from avito_ranker.nn.histories import HistoryStore
from avito_ranker.nn.storage import npz_size, save_npz_atomic

Usage = namedtuple('Usage', 'total used free')


def _arrays():
    rng = np.random.default_rng(0)
    return {
        'x': rng.random((1000, 7)).astype(np.float16),
        'ids': np.arange(1000, dtype=np.int64),
        'cols': np.array(['a', 'b']),
    }


def test_atomic_save_roundtrip_leaves_no_temporary(tmp_path):
    path = tmp_path / 'feeds_train.npz'
    a = _arrays()
    save_npz_atomic(path, a)
    with np.load(path) as z:
        for k, v in a.items():
            np.testing.assert_array_equal(z[k], v)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['feeds_train.npz']
    assert os.path.getsize(path) <= npz_size(a)


def test_not_enough_space_fails_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(storage.shutil, 'disk_usage', lambda p: Usage(10**12, 10**12, 10**6))
    with pytest.raises(OSError, match='not enough disk space'):
        save_npz_atomic(tmp_path / 'feeds_train.npz', _arrays())
    assert list(tmp_path.iterdir()) == []


def test_failed_write_keeps_the_previous_store_and_removes_the_temporary(tmp_path, monkeypatch):
    path = tmp_path / 'feeds_train.npz'
    save_npz_atomic(path, {'v': np.arange(3)})
    real_savez = np.savez

    def disk_full(file, **arrays):
        real_savez(file, **{k: v for k, v in list(arrays.items())[:1]})
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(storage.np, 'savez', disk_full)
    with pytest.raises(OSError, match='No space left'):
        save_npz_atomic(path, _arrays())
    with np.load(path) as z:
        np.testing.assert_array_equal(z['v'], np.arange(3))
    assert sorted(p.name for p in tmp_path.iterdir()) == ['feeds_train.npz']


def test_truncated_npz_does_not_open(tmp_path):
    path = tmp_path / 's.npz'
    np.savez(path, **_arrays())
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(Exception):
        np.load(path).files


def test_history_store_save_goes_through_the_atomic_writer(tmp_path):
    h = HistoryStore(
        feed_id=np.arange(4, dtype=np.int64),
        tok=np.full((4, 3), -1, np.int32),
        etype=np.zeros((4, 3), np.int8),
        source=np.zeros((4, 3), np.int8),
        cat=np.zeros((4, 3), np.int8),
        length=np.zeros(4, np.int16),
        emb=np.zeros((2, 128), np.int8),
    )
    h.save(tmp_path / 'hist_val.npz')
    back = HistoryStore.load(tmp_path / 'hist_val.npz')
    np.testing.assert_array_equal(back.feed_id, h.feed_id)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['hist_val.npz']
