"""Tiny raw-data fixture exercises preprocessing only, never an optimizer."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from avito_repro.training.runtime import REPO


class RawPreprocessingTests(TestCase):
    def test_raw_to_packed_stats_future_and_f5_without_any_saved_artifact(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("Fixture collator imports Torch; no fit or GPU is used")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, work = root / "raw", root / "training"
            for k, split in enumerate(["train", "val", "test"]):
                folder = data / split
                (folder / "impressions").mkdir(parents=True)
                emb = folder / "item_embeddings"
                emb.mkdir()
                values = (
                    np.arange(6 * 128, dtype=np.int64).reshape(6, 128).astype(np.int8)
                )
                values.tofile(emb / "data.memmap")
                (emb / "data.meta").write_text(
                    json.dumps({"dtype": "int8", "shape": [6, 128], "order": "C"})
                )
                rows = []
                for i in range(3):
                    row = {
                        "feed_id": k * 10 + i + 1,
                        "timestamp": 1788642048 + k * 8 * 86400 + i * 7200,
                        "user_id": i + 1,
                        "user_embedding": [1] * 128,
                        "item_id": [1, 2],
                        "item_id__embedding_idx": [0, 1],
                        "category_id": [0, 1],
                        "history__item_id": [2, 3],
                        "history__item_id__embedding_idx": [1, -1],
                        "history__category_id": [1, 0],
                        "history__event_type": [1, 3],
                        "history__event_source": [1, 2],
                    }
                    row.update(
                        {f"f{j}": [float(i + j), float(j - i)] for j in range(1, 6)}
                    )
                    if split != "test":
                        row.update(target=[1, 0], pos=[0, 1])
                    rows.append(row)
                pq.write_table(
                    pa.Table.from_pylist(rows),
                    folder / "impressions/part-00000.parquet",
                )
            pq.write_table(
                pa.table(
                    {
                        "feed_id": pa.array([21, 21, 22, 22, 23, 23], pa.int32()),
                        "item_id": pa.array([1, 2] * 3, pa.int32()),
                        "score": pa.array([0.0] * 6, pa.float32()),
                    }
                ),
                data / "sample_submission.parquet",
            )
            env = dict(
                os.environ, PYTHONPATH=str(REPO / "src"), CUDA_VISIBLE_DEVICES=""
            )

            def command(*args):
                result = subprocess.run(
                    [sys.executable, "-m", "avito_repro.training.pipeline", *args],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(
                    result.returncode, 0, result.stdout[-1200:] + result.stderr[-2400:]
                )

            command("init", "--data", str(data), "--work", str(work))
            for stage in [
                "raw_manifest",
                "pack",
                "stats",
                "stats_lag",
                "future_features",
            ]:
                command("run", "--work", str(work), "--stage", stage)
            for split in ["train", "val", "test"]:
                np.testing.assert_array_equal(
                    np.load(work / f"packed/{split}/c_emb.npy"), [0, 1] * 3
                )
                self.assertTrue(
                    np.isfinite(np.load(work / f"packed/{split}/c_stats.npy")).all()
                )
            features = np.load(work / "project/research_claude/futX_test.npy")
            self.assertEqual(features.shape, (6, 30))
            code = (
                "from pathlib import Path; from avito_repro.training.worker import f5_buckets; f5_buckets(Path("
                + repr(str(work / "project"))
                + "))"
            )
            env["PYTHONPATH"] += os.pathsep + str(work / "project")
            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=work / "project",
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2400:])
            bucket = np.load(work / "project/research_fable/f5_bucket_ext_test.npy")
            self.assertEqual(bucket.shape, (6,))
            self.assertTrue(((bucket >= -1) & (bucket <= 17)).all())
            self.assertFalse(list((work / "project/runs").rglob("*.pt")))
            self.assertEqual(len(list((work / "stages").rglob("initial_rng.pt"))), 5)
            self.assertFalse((work / "complete.json").exists())
            # Exercise the real final assembler with explicitly synthetic predictions.
            # This is not evidence of model fitting or quality.
            cfg = json.loads((REPO / "configs/s42_q41_h40w6_h42w6.json").read_text())
            for name, _ in cfg["runs"]:
                folder = work / "project/runs" / name
                folder.mkdir(parents=True)
                for split in ["val", "test"]:
                    np.save(
                        folder / (split + "_scores.npy"),
                        np.array([0.1, 0.2] * 3, np.float32),
                    )
            for version in [3, 4, 5]:
                folder = work / "project/research_fable"
                np.save(folder / f"leak{version}_adj_val.npy", np.zeros(6, np.float32))
                np.save(folder / f"leak{version}_adj_test.npy", np.zeros(6, np.float32))
                np.save(
                    folder / f"leak{version}_X_val.npy", np.zeros((6, 30), np.float32)
                )
                np.save(folder / f"leak{version}_hasfut_test.npy", np.ones(6, bool))
            sample = pq.read_table(data / "sample_submission.parquet")
            pq.write_table(sample, work / "project/ext/codex_v11.parquet")
            attempt = work / "synthetic_assembly"
            attempt.mkdir()
            code = (
                "from pathlib import Path; from avito_repro.training.worker import dispatch; "
                "dispatch(Path("
                + repr(str(work))
                + "),Path("
                + repr(str(attempt))
                + "),"
                "{'id':'assemble','kind':'assemble','seed':42,'target':'best'})"
            )
            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=work / "project",
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-3000:])
            from avito_repro.training.inputs import validate_submission

            target = work / "project/research_claude/subs/fresh_best.parquet"
            self.assertEqual(validate_submission(target, data)["rows"], 6)
            output = pq.read_table(target)
            self.assertEqual(output["score"].type, pa.float32())
            self.assertFalse((work / "complete.json").exists())
