"""Registry/alignment only: no quality evaluation on competition data."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import json
import pyarrow as pa
import pyarrow.parquet as pq
from avito_repro import experiments as e
from avito_repro.training.runtime import digest


def spec():
    return {
        "experiment_id": "pilot1",
        "hypothesis": "Test one structural difference",
        "baseline_id": "fixed1",
        "baseline_config": {"model": {"depth": 2}},
        "variant_config": {"model": {"depth": 3}},
        "changed_parameters": ["model.depth"],
        "data_sha256": "a" * 64,
        "split_id": "used_tune_1",
        "evaluation_role": "reused_tune",
        "label_policy": "earlier train labels only",
        "seed_policy": "same 42",
        "budget": {"max_seconds": 60, "max_trials": 1},
        "promotion_rule": "fixed paired gate before metrics",
    }


class ExperimentTests(TestCase):
    def test_unknown_fields_mismatched_change_and_forbidden_split(self):
        for change in [
            {"typo": 1},
            {"changed_parameters": ["wrong"]},
            {"evaluation_role": "old_holdout"},
            {"budget": {"max_seconds": float("nan"), "max_trials": 1}},
            {"budget": {"max_seconds": 60, "max_trials": True}},
        ]:
            with self.assertRaises(ValueError):
                e.validate_spec(dict(spec(), **change))

    @mock.patch.object(e, "append")
    def test_preregistration_is_immutable_and_failed_metrics_are_null(self, _):
        with TemporaryDirectory() as tmp:
            folder = e.create(Path(tmp), spec())
            result = {
                "status": "NOT_EVALUATED",
                "reason": "no fit",
                "metrics": None,
                "evidence": [],
            }
            with self.assertRaises(ValueError):
                e.record(folder, dict(result, metrics={"ndcg": 0}))
            self.assertEqual(e.record(folder, result)["metrics"], None)
            with self.assertRaises(FileExistsError):
                e.record(folder, result)
            s = spec()
            s["hypothesis"] = "changed"
            (folder / "spec.json").write_text(json.dumps(s))
            with self.assertRaisesRegex(ValueError, "changed"):
                e.read_spec(folder)

    def test_prediction_alignment_rejects_reorder_and_stale_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "a.parquet", root / "b.parquet"]
            for p in paths:
                pq.write_table(
                    pa.table(
                        {
                            "feed_id": pa.array([1, 1], pa.int32()),
                            "item_id": pa.array([10, 20], pa.int32()),
                            "score": pa.array([1.0, 2.0], pa.float32()),
                        }
                    ),
                    p,
                )

            def manifest(p, split="same"):
                return e.prediction_manifest(
                    p, model_sha256="b" * 64, data_sha256="a" * 64, split_id=split
                )

            a, b = map(manifest, paths)
            e.check_alignment(a, b)
            with self.assertRaises(ValueError):
                e.check_alignment(a, manifest(paths[1], "other"))
            table = pq.read_table(paths[1])
            pq.write_table(table.take(pa.array([1, 0])), paths[1])
            with self.assertRaisesRegex(ValueError, "changed"):
                e.check_alignment(a, b)
            with self.assertRaisesRegex(ValueError, "aligned"):
                e.check_alignment(a, manifest(paths[1]))

    def test_prediction_keys_cannot_be_silently_truncated(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fractional.parquet"
            pq.write_table(
                pa.table({"feed_id": [1.5], "item_id": [10], "score": [0.4]}), path
            )
            with self.assertRaisesRegex(ValueError, "Int32"):
                e.prediction_manifest(
                    path, model_sha256="a" * 64, data_sha256="b" * 64, split_id="tune"
                )

    @mock.patch.object(e, "append")
    def test_measured_result_requires_finite_complete_evidence(self, _):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = e.create(root, spec())
            artifact = root / "metrics.json"
            artifact.write_text("{}")
            m = dict(
                baseline_ndcg=0.4,
                variant_ndcg=0.401,
                ensemble_delta=0.001,
                early_delta=0.001,
                late_delta=0.001,
                ci_low=-0.001,
                ci_high=0.003,
            )
            result = {
                "status": "MEASURED",
                "reason": "synthetic report, CI ignores search",
                "metrics": m,
                "evidence": [],
            }
            with self.assertRaises(ValueError):
                e.record(folder, result)
            result["evidence"] = [{"path": str(artifact), "sha256": digest(artifact)}]
            report = e.record(folder, result)
            self.assertTrue(report["adaptive_validation"])
            self.assertFalse(report["automatic_promotion"])
