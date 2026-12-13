"""Check the independent replay against the frozen original implementation."""

from pathlib import Path
import importlib.util
import sys
import types
import unittest
import numpy as np
from avito_repro.core import transforms, integer_ranks


class OriginalParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only the original array arithmetic is needed; no torch/model/data loading.
        stub = types.ModuleType("train_nn")
        stub.CODEX_TUNE = (0, 0)
        stub.Split = object
        stub.ndcg_feed = lambda *a: None
        old = sys.modules.get("train_nn")
        sys.modules["train_nn"] = stub
        try:
            p = Path(__file__).resolve().parents[1] / "vendor/original/blend.py"
            spec = importlib.util.spec_from_file_location("original_blend", p)
            cls.original = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.original)
        finally:
            if old is None:
                sys.modules.pop("train_nn", None)
            else:
                sys.modules["train_nn"] = old

    def test_rank_and_z_ties_constants_singleton(self):
        class Packed:
            c_off = np.array([0, 1, 3, 8, 19])

            def __len__(self):
                return len(self.c_off) - 1

        sp = Packed()
        s = np.array(
            [3, 1, 1, 2, 2, 2, 2, 2, 4, -1, 0, 0, 0, 3, 2, 1, 3, 4, 9], np.float32
        )
        r, z = transforms(s, sp.c_off)
        self.original.MODE = "rank"
        np.testing.assert_array_equal(r, self.original.feed_rank(sp, s))
        self.original.MODE = "z"
        np.testing.assert_array_equal(z, self.original.feed_rank(sp, s))

    def test_final_integer_rank_ties(self):
        class Packed:
            c_off = np.array([0, 4, 10])

            def __len__(self):
                return len(self.c_off) - 1

        s = np.array([10, 10 + 1e-10, 11, 9, 1, 1, 2, -2, 3, 2], float)
        np.testing.assert_array_equal(
            integer_ranks(s, Packed.c_off), self.original.int_ranks(Packed(), s)
        )

    def test_random_exact_transform_parity(self):
        class Packed:
            c_off = np.array([0, 5, 22, 53, 353])

            def __len__(self):
                return len(self.c_off) - 1

        rng = np.random.default_rng(1109)
        sp = Packed()
        for _ in range(20):
            s = rng.integers(-5, 6, 353).astype(np.float32)
            r, z = transforms(s, sp.c_off)
            self.original.MODE = "rank"
            np.testing.assert_array_equal(r, self.original.feed_rank(sp, s))
            self.original.MODE = "z"
            np.testing.assert_array_equal(z, self.original.feed_rank(sp, s))


if __name__ == "__main__":
    unittest.main()
