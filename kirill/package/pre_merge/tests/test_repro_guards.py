"""Failure-oriented checks using synthetic files only. Never optimize a model."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import pyarrow as pa
import pyarrow.parquet as pq
from avito_repro.training import bundle, contracts, precision
from avito_repro.training.pipeline import initialize, verify_plan, compare
from avito_repro.training.runtime import write_json, digest
from avito_repro.training.inputs import validate_sample, validate_submission
from avito_repro.training.source_adapters import arguments
from avito_repro.training.lifecycle import leases, new_attempt


def raw_fixture(root):
    data = root / "data"
    for split in ["train", "val", "test"]:
        emb = data / split / "item_embeddings"
        emb.mkdir(parents=True)
        (emb / "data.memmap").write_bytes(bytes(256))
        write_json(
            emb / "data.meta", {"dtype": "int8", "shape": [2, 128], "order": "C"}
        )
        folder = data / split / "impressions"
        folder.mkdir()
        pq.write_table(
            pa.table(
                {
                    "feed_id": pa.array([1], pa.int32()),
                    "item_id": pa.array([[10, 20]], pa.list_(pa.int32())),
                }
            ),
            folder / "part.parquet",
        )
    sample = pa.table(
        {
            "feed_id": pa.array([1, 1], pa.int32()),
            "item_id": pa.array([10, 20], pa.int32()),
            "score": pa.array([0, 0], pa.float32()),
        }
    )
    pq.write_table(sample, data / "sample_submission.parquet")
    return data


def evidence(folder, node):
    folder.mkdir(parents=True, exist_ok=True)
    for name, value in [
        ("node.json", node),
        ("attempt.json", {"number": 1}),
        ("environment.json", {"synthetic": True}),
        ("precision_after.json", {}),
    ]:
        write_json(folder / name, value)


def completed_fixture(root):
    data = raw_fixture(root)
    work = root / "run"
    plan = initialize(data, work)
    plan["stages"] = [
        {"id": "raw_manifest", "kind": "raw_manifest", "deps": [], "seed": 42},
        {
            "id": "assemble",
            "kind": "assemble",
            "deps": ["raw_manifest"],
            "seed": 42,
            "target": "best",
        },
    ]
    write_json(work / "plan.json", plan)
    write_json(work / "plan_integrity.json", {"sha256": digest(work / "plan.json")})
    write_json(
        work / "raw_manifest.json",
        {
            "files": [
                {
                    "path": str(p.relative_to(data)),
                    "sha256": digest(p),
                    "bytes": p.stat().st_size,
                }
                for p in sorted(data.rglob("*"))
                if p.is_file()
            ]
        },
    )
    target = work / "project/research_claude/subs/fresh_best.parquet"
    pq.write_table(pq.read_table(data / "sample_submission.parquet"), target)
    write_json(target.with_suffix(".json"), {"synthetic": True})
    for node in plan["stages"]:
        stage = work / "stages" / node["id"]
        folder = stage / "attempts/0001"
        evidence(folder, node)
        cert = contracts.certify(work, folder, node, plan)
        write_json(stage / "complete.json", cert)
    write_json(
        work / "complete.json",
        {
            "status": "FRESH_TRAINING_CHAIN_COMPLETED_ONCE",
            "run_id": plan["run_id"],
            "plan_sha256": digest(work / "plan.json"),
            "stages": 2,
            "submission": str(target.relative_to(work)),
            "submission_sha256": digest(target),
        },
    )
    return work


class InputGuards(TestCase):
    def test_sample_missing_mismatch_duplicate_and_valid(self):
        with TemporaryDirectory() as tmp:
            data = raw_fixture(Path(tmp))
            self.assertEqual(validate_sample(data)["rows"], 2)
            sample = data / "sample_submission.parquet"
            sample.unlink()
            with self.assertRaises(FileNotFoundError):
                validate_sample(data)
            for items in [[10, 10], [10, 99]]:
                pq.write_table(
                    pa.table(
                        {
                            "feed_id": pa.array([1, 1], pa.int32()),
                            "item_id": pa.array(items, pa.int32()),
                        }
                    ),
                    sample,
                )
                with self.assertRaises(ValueError):
                    validate_sample(data)

    def test_submission_wrong_keys_nan_and_type(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = raw_fixture(root)
            for scores, dtype in [
                ([float("nan"), 0], pa.float32()),
                ([1, 0], pa.float64()),
            ]:
                target = root / "pred.parquet"
                pq.write_table(
                    pa.table(
                        {
                            "feed_id": pa.array([1, 1], pa.int32()),
                            "item_id": pa.array([10, 20], pa.int32()),
                            "score": pa.array(scores, dtype),
                        }
                    ),
                    target,
                )
                with self.assertRaises(ValueError):
                    validate_submission(target, data)


class FrozenRunGuards(TestCase):
    def test_mutating_frozen_recipe_and_plan_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = raw_fixture(root)
            work = root / "run"
            initialize(data, work)
            verify_plan(work)
            recipe = work / "bundle/configs/s42_q41_h40w6_h42w6.json"
            original = recipe.read_bytes()
            recipe.write_text("{}")
            with self.assertRaisesRegex(ValueError, "bundle changed"):
                verify_plan(work)
            recipe.write_bytes(original)
            plan = json.loads((work / "plan.json").read_text())
            plan["stages"][0]["seed"] = 17
            write_json(work / "plan.json", plan)
            with self.assertRaisesRegex(ValueError, "Plan changed"):
                verify_plan(work)

    def test_recipe_reads_bundle_not_live_repo(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "run"
            initialize(raw_fixture(root), work)
            expected = bundle.recipe(work, "configs/s42_q41_h40w6_h42w6.json")
            with mock.patch.object(bundle, "REPO", root / "nonexistent_live_repo"):
                self.assertEqual(
                    bundle.recipe(work, "configs/s42_q41_h40w6_h42w6.json"), expected
                )
                verify_plan(work)

    def test_same_directory_or_copy_cannot_certify_two_runs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.mkdir(exist_ok=True)
            with self.assertRaisesRegex(ValueError, "distinct"):
                compare(root, root)
            work = completed_fixture(root / "a")
            alias = root / "alias"
            alias.symlink_to(work, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "distinct"):
                compare(work, alias)

    def test_compare_valid_records_and_rejects_missing_stage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = completed_fixture(root / "a")
            right = completed_fixture(root / "b")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compare(left, right), 0)
            (right / "stages/raw_manifest/complete.json").unlink()
            with self.assertRaises(FileNotFoundError):
                compare(left, right)

    def test_compare_detects_corrupted_required_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = completed_fixture(root / "a")
            right = completed_fixture(root / "b")
            (right / "project/research_claude/subs/fresh_best.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "output changed"):
                compare(left, right)

    def test_metadata_does_not_complete_training_stage(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            folder = work / "stages/adapt/attempts/0001"
            node = {
                "id": "adapt:fixture",
                "kind": "future_adapter",
                "config": {"run": "fixture"},
            }
            evidence(folder, node)
            with self.assertRaisesRegex(ValueError, "required output"):
                contracts.certify(
                    work, folder, node, {"stages": [node], "run_id": "fixture"}
                )
            self.assertFalse((folder / "complete.json").exists())

    def test_misspelled_config_parameter_is_not_ignored(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "trainer.py"
            p.write_text(
                "import argparse\np=argparse.ArgumentParser()\np.add_argument('--lr',type=float,default=0.01)\n"
            )
            with self.assertRaisesRegex(ValueError, "learning_rate"):
                arguments(p, {"learning_rate": 123})
            self.assertEqual(arguments(p, {"lr": 0.02}), ["--lr", "0.02"])

    def test_precision_profile_roundtrip_without_gpu(self):
        import torch

        before = precision.current()
        try:
            for kind in ["future_adapter", "v11_neural"]:
                wanted = precision.profile_for({"kind": kind})
                precision.apply(wanted)
                self.assertEqual(precision.current(), wanted)
                self.assertEqual(
                    torch.backends.cuda.matmul.allow_tf32, kind == "future_adapter"
                )
        finally:
            precision.apply(before)


class AttemptGuards(TestCase):
    def test_explicit_retry_preserves_partial_and_prior_outputs(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "project").mkdir()
            parent = work / "project/parent"
            parent.write_text("keep")
            node = {"id": "adapt:x", "kind": "future_adapter"}
            first = new_attempt(work, node)
            out = work / "project/runs/x"
            out.mkdir(parents=True)
            (out / "model.pt").write_bytes(b"partial")
            with self.assertRaises(FileExistsError):
                new_attempt(work, node)
            second = new_attempt(work, node, retry=True, reason="explicit test")
            self.assertEqual(second.name, "0002")
            self.assertEqual(
                (first / "quarantine/project/runs/x/model.pt").read_bytes(), b"partial"
            )
            self.assertFalse(out.exists())
            self.assertEqual(parent.read_text(), "keep")

    def test_retry_refuses_modified_parent(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "project").mkdir()
            p = work / "project/parent"
            p.write_text("original")
            node = {"id": "x", "kind": "source"}
            new_attempt(work, node)
            p.write_text("changed")
            with self.assertRaisesRegex(ValueError, "existing file"):
                new_attempt(work, node, retry=True, reason="test")

    def test_child_keeps_lease_after_parent_releases_its_descriptor(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            with leases(work) as fds:
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        "import sys; print('ready',flush=True); sys.stdin.read()",
                    ],
                    pass_fds=fds,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
                self.assertEqual(child.stdout.readline().strip(), "ready")
            try:
                with self.assertRaises(RuntimeError):
                    with leases(work):
                        pass
            finally:
                child.communicate("", timeout=10)
            with leases(work):
                pass


class SampleRepairTests(TestCase):
    def test_additive_sample_repair_preserves_previous_manifest(self):
        from avito_repro.training.data_copy import complete_sample

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = raw_fixture(root)
            official = root / "official.parquet"
            (data / "sample_submission.parquet").rename(official)
            rows = [
                {
                    "path": str(p.relative_to(data)),
                    "bytes": p.stat().st_size,
                    "sha256": digest(p),
                }
                for p in sorted(data.rglob("*"))
                if p.is_file()
            ]
            old = root / "copy.json"
            new = root / "copy_with_sample.json"
            write_json(
                old,
                {
                    "status": "COMPLETE",
                    "files": rows,
                    "bytes": sum(r["bytes"] for r in rows),
                },
            )
            before = old.read_bytes()
            result = complete_sample(official, data, old, new)
            self.assertEqual(old.read_bytes(), before)
            self.assertEqual(len(result["files"]), len(rows) + 1)
            self.assertEqual(
                (data / "sample_submission.parquet").read_bytes(), official.read_bytes()
            )
            self.assertEqual(validate_sample(data)["rows"], 2)
            with self.assertRaises(FileExistsError):
                complete_sample(official, data, old, new)
