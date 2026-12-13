"""File integrity checks only; these tests never train or access a server."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from avito_repro.training.data_copy import copy_verified, embedding_sources, restore


class IsolatedCopyTests(unittest.TestCase):
    def test_reconstructs_complete_parts_and_preserves_truncated_source(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "shared/competition"
            folder = data / "train/item_embeddings"
            folder.mkdir(parents=True)
            (folder / "data.meta").write_text(
                json.dumps({"dtype": "int8", "shape": [8, 4], "order": "C"})
            )
            original = folder / "data.memmap"
            original.write_bytes(bytes(range(12)))
            parts = data.parent / "train_item_embeddings_parts"
            parts.mkdir()
            for i in range(2):
                (parts / f"data.memmap.part_{i:02d}").write_bytes(
                    bytes(range(16 * i, 16 * (i + 1)))
                )
            inputs, size = embedding_sources(data, "train")
            self.assertEqual(size, 32)
            target = root / "ours/data.memmap"
            result = copy_verified(inputs, target, 1024**3, lambda _: None)
            self.assertEqual(target.read_bytes(), bytes(range(32)))
            self.assertEqual(
                result["sha256"], hashlib.sha256(bytes(range(32))).hexdigest()
            )
            self.assertEqual(original.read_bytes(), bytes(range(12)))
            self.assertFalse(target.is_symlink())
            with self.assertRaises(FileExistsError):
                copy_verified(inputs, target, 1024**3, lambda _: None)
            (parts / "data.memmap.part_01").unlink()
            with self.assertRaises(ValueError):
                embedding_sources(data, "train")

    def test_rejects_overlapping_or_existing_destination(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            with self.assertRaises(ValueError):
                restore(source, source / "ours")
            other = Path(tmp) / "existing"
            other.mkdir()
            with self.assertRaises(FileExistsError):
                restore(source, other)
