"""Small-data input integrity only; these tests never fit a model."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json

import numpy as np

from avito_repro.training.smoke import embedding_rows


class SmallDataEmbeddingTests(TestCase):
    def test_reads_complete_parts_without_modifying_incomplete_shared_copy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "competition"
            folder = data / "train/item_embeddings"
            folder.mkdir(parents=True)
            values = np.arange(8 * 128).reshape(8, 128).astype(np.int8)
            partial = folder / "data.memmap"
            values[:6].tofile(partial)
            (folder / "data.meta").write_text(
                json.dumps(dict(dtype="int8", shape=[8, 128], order="C"))
            )
            parts = root / "train_item_embeddings_parts"
            parts.mkdir()
            values[:4].tofile(parts / "data.memmap.part_00")
            values[4:].tofile(parts / "data.memmap.part_01")
            before = partial.read_bytes()
            index = np.array([0, 3, 6, 7])
            actual, report = embedding_rows(data, "train", index)
            np.testing.assert_array_equal(actual, values[index])
            self.assertEqual(report["missing_bytes"], 256)
            self.assertEqual(report["overlap_vectors_verified"], 2)
            self.assertEqual(report["selected_vectors_in_missing_tail"], 2)
            self.assertEqual(partial.read_bytes(), before)
            bad = bytearray((parts / "data.memmap.part_00").read_bytes())
            bad[0] = 99
            (parts / "data.memmap.part_00").write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "disagree"):
                embedding_rows(data, "train", index)
