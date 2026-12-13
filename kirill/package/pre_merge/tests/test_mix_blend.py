"""The mix package against the original blend.py on a small synthetic split."""

from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import types
import unittest

import numpy as np

from avito_repro.mix import blend, metric
from avito_repro.mix.build import load_manifest
from avito_repro.mix.packed import PackedSplit

REPO = Path(__file__).resolve().parents[1]


def original_blend():
    stub = types.ModuleType("train_nn")
    stub.CODEX_TUNE = metric.CODEX_TUNE
    stub.Split = object
    stub.ndcg_feed = metric.ndcg_feed
    old = sys.modules.get("train_nn")
    sys.modules["train_nn"] = stub
    try:
        spec = importlib.util.spec_from_file_location(
            "original_blend_for_mix", REPO / "vendor/original/blend.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if old is None:
            sys.modules.pop("train_nn", None)
        else:
            sys.modules["train_nn"] = old
    return module


class OriginalSplit:
    """The few attributes of the original Split that blend.py reads."""

    def __init__(self, packed):
        self.a = {k: packed[k] for k in packed.keys}
        self.n_cand, self.c_off, self.h_off = packed.n_cand, packed.c_off, packed.h_off

    def __len__(self):
        return len(self.n_cand)


def write_split(root, name, rng, n_feeds=40):
    d = root / "packed" / name
    d.mkdir(parents=True)
    n_cand = rng.integers(1, 9, n_feeds).astype(np.int32)
    n_hist = rng.integers(0, 6, n_feeds).astype(np.int32)
    arrays = {
        "n_cand": n_cand,
        "n_hist": n_hist,
        "user_id": rng.integers(0, 12, n_feeds).astype(np.int64),
        "timestamp": rng.integers(1790000000, 1790300000, n_feeds).astype(np.int64),
        "feed_id": np.arange(n_feeds, dtype=np.int32),
        "c_item": rng.integers(0, 30, int(n_cand.sum())).astype(np.int32),
        "h_item": rng.integers(0, 30, int(n_hist.sum())).astype(np.int32),
        "c_y": (rng.random(int(n_cand.sum())) < 0.2).astype(np.int8),
    }
    for key, value in arrays.items():
        np.save(d / f"{key}.npy", value)
    (d / "meta.json").write_text(
        json.dumps({k: 1 for k in arrays} | {"feeds": n_feeds})
    )
    return int(n_cand.sum())


class MixAgainstOriginal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        rng = np.random.default_rng(7)
        rows = write_split(root, "val", rng)
        cls.members = [("a", 1.0), ("b", 2.0), ("c", 6.0)]
        for name, _ in cls.members:
            (root / "runs" / name).mkdir(parents=True)
            scores = rng.normal(size=rows).astype(np.float32)
            scores[::5] = scores[1::5][: len(scores[::5])]  # ties
            np.save(root / "runs" / name / "val_scores.npy", scores)
        cls.root = root
        cls.split = PackedSplit(root / "packed", "val")
        cls.original = original_blend()
        cls.original.RUNS = str(root / "runs")
        cls.osplit = OriginalSplit(cls.split)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rank_z_and_flags_are_bit_identical(self):
        rank, z, wsum = blend.weighted_rank_and_z(
            self.split, self.root / "runs", self.members
        )
        flags = blend.future_flags(self.split)
        mine = blend.mix_scores(rank, z, flags[:2], 0.6)
        self.original.MODE = "rank"
        vs, info = self.original.combine(self.osplit, "val", self.members, True)
        self.original.MODE = "z"
        oz, _ = self.original.combine(self.osplit, "val", self.members, False)
        self.original.MODE = "rank"
        self.assertEqual(wsum, 9.0)
        self.assertEqual(info["future_feeds"], flags[2])
        self.assertGreater(int(flags[0].sum()) + int(flags[1].sum()), 0)
        np.testing.assert_array_equal(mine, vs + 0.6 * oz)

    def test_metric_matches_original(self):
        rank, z, _ = blend.weighted_rank_and_z(
            self.split, self.root / "runs", self.members
        )
        nd = metric.ndcg_per_feed(self.split, rank)
        summary, original_nd = self.original.evaluate(self.osplit, rank)
        np.testing.assert_array_equal(nd, original_nd)
        self.assertEqual(metric.summary(self.split, nd), summary)

    def test_last_feed_mask_picks_latest_feed_of_each_user(self):
        last = metric.last_feed_mask(self.split)
        user = np.asarray(self.split["user_id"])
        ts = np.asarray(self.split["timestamp"])
        self.assertEqual(int(last.sum()), len(np.unique(user)))
        for u in np.unique(user):
            self.assertEqual(ts[last & (user == u)][0], ts[user == u].max())


class Manifests(unittest.TestCase):
    def test_candidate_manifest(self):
        name, members, extras, cfg, ref = load_manifest(
            REPO / "configs/mixes/u49_t43_h49w6.json"
        )
        self.assertEqual(name, "u49_t43_h49w6")
        self.assertEqual(len(members), 70)
        self.assertEqual(sum(w for _, w in members), 284.0)
        self.assertEqual(extras, [("ext/codex_v11.parquet", 1.5556)])
        self.assertEqual(cfg["z_eps"], 0.6)
        self.assertEqual(ref["submission_md5"], "4e97569c612dd5b49bb781369235b02b")

    def test_all_manifests_load(self):
        for path in sorted((REPO / "configs/mixes").glob("*.json")):
            name, members, _, cfg, ref = load_manifest(path)
            self.assertEqual(name, path.stem)
            self.assertTrue(members)
            self.assertIn("val_corr", ref)
            self.assertIn("k", cfg)


if __name__ == "__main__":
    unittest.main()
