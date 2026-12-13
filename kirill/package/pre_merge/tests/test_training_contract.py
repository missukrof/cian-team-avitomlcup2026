"""No fitting, GPU use or access to competition datasets in these tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import importlib.util
import json
import random
import types
import io
from contextlib import redirect_stdout

import numpy as np

from avito_repro.training.pipeline import graph
from avito_repro.training.pipeline import compare
from avito_repro.training.runtime import REPO, materialize
from avito_repro.training.worker import arguments, dispatch, suppress_quality_metrics


class TrainingContractTests(TestCase):
    def test_incomplete_raw_embedding_copy_is_rejected_before_training(self):
        from avito_repro.training.runtime import validate_raw_embeddings

        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            for split in ["train", "val", "test"]:
                folder = data / split / "item_embeddings"
                folder.mkdir(parents=True)
                (folder / "data.meta").write_text(
                    json.dumps({"dtype": "int8", "shape": [2, 128], "order": "C"})
                )
                (folder / "data.memmap").write_bytes(
                    bytes(128 if split == "train" else 256)
                )
            with self.assertRaisesRegex(ValueError, "Incomplete train embedding file"):
                validate_raw_embeddings(data)

    def test_repeat_certificate_rejects_different_raw_data_even_with_same_file(self):
        from avito_repro.training.runtime import digest, write_json

        with TemporaryDirectory() as tmp:
            roots = [Path(tmp) / "left", Path(tmp) / "right"]
            for i, root in enumerate(roots):
                root.mkdir()
                target = root / "fresh.parquet"
                target.write_bytes(b"identical-output-container")
                write_json(root / "raw_manifest.json", {"input_sha256": str(i)})
                write_json(
                    root / "plan.json",
                    {"stages": [{"id": "fixture"}], "training_code": []},
                )
                write_json(
                    root / "complete.json",
                    {
                        "status": "FRESH_TRAINING_CHAIN_COMPLETED_ONCE",
                        "stages": 1,
                        "submission": target.name,
                        "submission_sha256": digest(target),
                    },
                )
            with (
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(ValueError, "Legacy plan"),
            ):
                compare(*roots)

    def test_waiting_claude_launcher_is_respected_even_without_gpu_use(self):
        from avito_repro.training.worker import refuse_active_claude_launchers

        with TemporaryDirectory() as tmp, mock.patch("sys.platform", "linux"):
            proc = Path(tmp) / "123456789"
            proc.mkdir()
            (proc / "cwd").symlink_to("work/avito_claude", target_is_directory=True)
            (proc / "cmdline").write_bytes(b"bash\0research_claude/big_line.sh\0")
            with self.assertRaisesRegex(RuntimeError, "active job or launcher"):
                refuse_active_claude_launchers(Path(tmp))

    def test_complete_graph_has_all_trained_members_and_parents(self):
        for secondary, count in [(False, 58), (True, 64)]:
            nodes = graph(secondary)
            done = set()
            for n in nodes:
                self.assertTrue(set(n["deps"]) <= done, n["id"])
                done.add(n["id"])
                self.assertNotIn("artifacts/", json.dumps(n))
            adapted = [n for n in nodes if n["id"].startswith("adapt:")]
            self.assertEqual(len(adapted), count)
            self.assertEqual(
                sum(n["kind"] == "future_adapter" for n in nodes), count - 16
            )
            self.assertTrue(
                {"v11_tree", "v11_neural", "v11_combine", "raw_manifest"} <= done
            )

    def test_every_captured_recipe_parses_without_importing_a_trainer(self):
        for n in graph(True):
            if n["kind"] in ["configured_source", "future_adapter"]:
                argv = arguments(
                    REPO / "vendor/source_snapshot/avito_claude" / n["script"],
                    n["config"],
                )
                self.assertIn("--run", argv)
                self.assertNotIn("--resume", argv)
                self.assertNotIn("--compile-layers", argv)

    def test_source_materialization_copies_no_models_or_predictions(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            data, work = base / "raw", base / "new_training"
            for name in ["train", "val", "test"]:
                (data / name / "impressions").mkdir(parents=True)
            project = materialize(work, data)
            self.assertFalse(list(project.rglob("*.pt")))
            self.assertFalse(list(project.rglob("*.npy")))
            self.assertFalse(list(project.rglob("*.parquet")))
            source = project / "research_claude/ft_fut2.py"
            self.assertIn(str(project), source.read_text())
            self.assertNotIn('"~/avito_claude"', source.read_text())
            self.assertEqual(
                (project / "upstream_v11/work/data/competition").resolve(),
                data.resolve(),
            )
            with self.assertRaises(FileExistsError):
                materialize(work, data)
            with self.assertRaises(ValueError):
                materialize(data / "nested_outputs", data)

    def test_occupied_gpu_is_rejected_before_import_or_seed(self):
        with (
            TemporaryDirectory() as tmp,
            mock.patch("sys.platform", "linux"),
            mock.patch(
                "subprocess.run", return_value=types.SimpleNamespace(stdout="12345\n")
            ),
            mock.patch("avito_repro.training.worker.seed_all") as seed,
        ):
            work = Path(tmp)
            (work / "project").mkdir()
            old = Path.cwd()
            try:
                with self.assertRaisesRegex(RuntimeError, "GPU is occupied"):
                    dispatch(work, work, {"kind": "future_adapter", "seed": 42})
                seed.assert_not_called()
            finally:
                import os

                os.chdir(old)

    def test_disabled_metrics_do_not_read_targets(self):
        callback = suppress_quality_metrics(REPO)

        class Split:
            def __len__(self):
                return 3

            @property
            def a(self):
                raise AssertionError("Labels must not be read")

        metrics, per_feed = callback(Split(), np.ones(5))
        self.assertTrue(metrics["quality_evaluation_disabled"])
        np.testing.assert_array_equal(per_feed, np.zeros(3))


class RandomStateTests(TestCase):
    def setUp(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest(
                "Torch is only installed in the separate training environment"
            )

    def test_python_numpy_torch_random_state_roundtrip(self):
        import torch
        from avito_repro.training.runtime import (
            random_state,
            restore_random_state,
            seed_all,
        )

        seed_all(20261109)
        state = random_state()
        expected = random.random(), np.random.rand(3), torch.rand(3)
        restore_random_state(state)
        actual = random.random(), np.random.rand(3), torch.rand(3)
        self.assertEqual(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])
        self.assertTrue(torch.equal(expected[2], actual[2]))

    def test_checkpoint_is_atomic_has_rng_and_rejects_external_weights(self):
        import torch
        from avito_repro.training.runtime import install_checkpoint_provenance

        save, load = torch.save, torch.load
        try:
            with TemporaryDirectory() as tmp:
                work = Path(tmp)
                install_checkpoint_provenance(work, "unit_test_no_fit", 42)
                target = work / "model.pt"
                torch.save({"state_dict": {"weight": torch.arange(3)}}, target)
                payload = torch.load(target)
                self.assertEqual(payload["repro_training"]["stage"], "unit_test_no_fit")
                self.assertIn("torch_cpu", payload["repro_training"]["rng"])
                self.assertTrue(
                    torch.equal(payload["state_dict"]["weight"], torch.arange(3))
                )
                self.assertFalse(target.with_name("model.pt.writing").exists())
                with self.assertRaisesRegex(ValueError, "only checkpoints"):
                    torch.load(REPO / "artifacts/models/upstream_v11/model.pt")
        finally:
            torch.save, torch.load = save, load
