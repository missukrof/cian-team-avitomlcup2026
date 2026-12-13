"""Small local experiment registry. No trainers, remote jobs or submissions."""

import argparse
import json
import math
from pathlib import Path
import re
from .training.bundle import fingerprint
from .training.runtime import digest, write_json
from .journal import append

FIELDS = {
    "experiment_id",
    "hypothesis",
    "baseline_id",
    "baseline_config",
    "variant_config",
    "changed_parameters",
    "data_sha256",
    "split_id",
    "evaluation_role",
    "label_policy",
    "seed_policy",
    "budget",
    "promotion_rule",
}
ROLES = {"reused_tune", "temporal_oof", "user_oof", "forward_validation"}


def differences(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for k in sorted(a.keys() | b.keys()):
            p = prefix + "." + k if prefix else k
            if k not in a or k not in b:
                result.append(p)
            else:
                result += differences(a[k], b[k], p)
        return result
    return [] if a == b else [prefix]


def validate_spec(spec):
    if set(spec) != FIELDS:
        raise ValueError("Experiment fields differ: " + str(set(spec) ^ FIELDS))
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", spec["experiment_id"]):
        raise ValueError("Invalid experiment id")
    for key in [
        "hypothesis",
        "baseline_id",
        "split_id",
        "label_policy",
        "seed_policy",
        "promotion_rule",
    ]:
        if not isinstance(spec[key], str) or not spec[key].strip():
            raise ValueError("Missing experiment field: " + key)
    if not re.fullmatch(r"[a-f0-9]{64}", spec["data_sha256"]):
        raise ValueError("Expected data fingerprint")
    if spec["evaluation_role"] not in ROLES:
        raise ValueError(
            "No test/full-val/old-holdout quality selection in this registry"
        )
    if not isinstance(spec["baseline_config"], dict) or not isinstance(
        spec["variant_config"], dict
    ):
        raise ValueError("Effective configurations must be objects")
    changed = differences(spec["baseline_config"], spec["variant_config"])
    if not changed or sorted(spec["changed_parameters"]) != changed:
        raise ValueError("Declared change does not match effective configurations")
    budget = spec["budget"]
    if (
        not isinstance(budget, dict)
        or set(budget) != {"max_seconds", "max_trials"}
        or isinstance(budget["max_seconds"], bool)
        or not isinstance(budget["max_seconds"], (int, float))
        or not math.isfinite(budget["max_seconds"])
        or budget["max_seconds"] <= 0
        or type(budget["max_trials"]) is not int
        or budget["max_trials"] != 1
    ):
        raise ValueError("Specify one bounded pilot; no implicit grid")
    return spec


def create(root, spec):
    validate_spec(spec)
    folder = Path(root) / spec["experiment_id"]
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "spec.json", spec)
    write_json(
        folder / "identity.json",
        {"spec_sha256": digest(folder / "spec.json"), "fingerprint": fingerprint(spec)},
    )
    append(
        "experiment_registered",
        spec["experiment_id"],
        {"fingerprint": fingerprint(spec)},
    )
    return folder


def read_spec(folder):
    spec = json.loads((folder / "spec.json").read_text())
    identity = json.loads((folder / "identity.json").read_text())
    if (
        digest(folder / "spec.json") != identity["spec_sha256"]
        or fingerprint(spec) != identity["fingerprint"]
    ):
        raise ValueError("Preregistered experiment changed")
    return validate_spec(spec)


def record(folder, result):
    import fcntl

    with (folder / ".record.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _record_locked(folder, result)


def _record_locked(folder, result):
    spec = read_spec(folder)
    if (folder / "result.json").exists():
        raise FileExistsError("Existing results are preserved")
    if set(result) != {"status", "reason", "metrics", "evidence"} or result[
        "status"
    ] not in {"MEASURED", "NOT_EVALUATED", "FAILED"}:
        raise ValueError("Invalid result schema")
    if result["status"] != "MEASURED" and result["metrics"] is not None:
        raise ValueError("Unmeasured metrics must be null, never zero")
    if result["status"] == "MEASURED":
        metrics = result["metrics"]
        required = {
            "baseline_ndcg",
            "variant_ndcg",
            "ensemble_delta",
            "early_delta",
            "late_delta",
            "ci_low",
            "ci_high",
        }
        if (
            not isinstance(metrics, dict)
            or set(metrics) != required
            or not all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                for v in metrics.values()
            )
        ):
            raise ValueError("Incomplete/nonfinite paired quality report")
        if (
            not 0 <= metrics["baseline_ndcg"] <= 1
            or not 0 <= metrics["variant_ndcg"] <= 1
            or metrics["ci_low"] > metrics["ci_high"]
        ):
            raise ValueError("Invalid NDCG/interval")
    if not isinstance(result["reason"], str) or not result["reason"].strip():
        raise ValueError("Record outcome and limitations")
    evidence = []
    for row in result["evidence"]:
        path = Path(row["path"]).resolve()
        if digest(path) != row["sha256"]:
            raise ValueError("Evidence hash differs")
        evidence.append({"path": str(path), "sha256": row["sha256"]})
    if result["status"] == "MEASURED" and not evidence:
        raise ValueError("Measured result needs evidence")
    payload = dict(
        result,
        evidence=evidence,
        experiment_id=spec["experiment_id"],
        spec_fingerprint=fingerprint(spec),
        adaptive_validation=spec["evaluation_role"] == "reused_tune",
        confidence_interval_accounts_for_search=False,
        automatic_promotion=False,
    )
    write_json(folder / "result.json", payload)
    append(
        "experiment_result",
        spec["experiment_id"],
        {"status": result["status"], "sha256": digest(folder / "result.json")},
    )
    return payload


def prediction_manifest(path, *, model_sha256, data_sha256, split_id):
    """Validate named, keyed scores; metadata binds alignment to data/model."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from .training.inputs import key_array

    for sha in [model_sha256, data_sha256]:
        if not re.fullmatch(r"[a-f0-9]{64}", sha):
            raise ValueError("Invalid lineage SHA")
    table = pq.read_table(path, columns=["feed_id", "item_id", "score"])
    if any(table[k].type != pa.int32() for k in ["feed_id", "item_id"]):
        raise ValueError("Prediction keys must be Int32; implicit casts are forbidden")
    if table["score"].type not in [pa.float32(), pa.float64()]:
        raise ValueError("Prediction scores must be floating point")
    if not isinstance(split_id, str) or not split_id.strip():
        raise ValueError("Missing prediction split")
    if any(table[k].null_count for k in table.column_names):
        raise ValueError("Null prediction value")
    keys = key_array(table["feed_id"], table["item_id"])
    scores = table["score"].to_numpy()
    if (
        len(keys) == 0
        or len(np.unique(keys)) != len(keys)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid prediction keys or scores")
    import hashlib

    return {
        "path": str(Path(path).resolve()),
        "sha256": digest(path),
        "model_sha256": model_sha256,
        "data_sha256": data_sha256,
        "split_id": split_id,
        "rows": len(keys),
        "dtype": str(scores.dtype),
        "ordered_keys_sha256": hashlib.sha256(keys.astype("<i8").tobytes()).hexdigest(),
    }


def check_alignment(left, right):
    for row in [left, right]:
        if digest(row["path"]) != row["sha256"]:
            raise ValueError("Predictions changed after manifest")
        actual = prediction_manifest(
            row["path"],
            model_sha256=row["model_sha256"],
            data_sha256=row["data_sha256"],
            split_id=row["split_id"],
        )
        if actual != row:
            raise ValueError("Prediction manifest differs")
    for key in ["data_sha256", "split_id", "rows", "ordered_keys_sha256"]:
        if left[key] != right[key]:
            raise ValueError("Predictions not aligned: " + key)


def summarize(root):
    rows = []
    for path in sorted(Path(root).glob("*/result.json")):
        spec = read_spec(path.parent)
        result = json.loads(path.read_text())
        rows.append(
            {
                "experiment_id": spec["experiment_id"],
                "baseline_id": spec["baseline_id"],
                "split_id": spec["split_id"],
                "role": spec["evaluation_role"],
                "status": result["status"],
                "metrics": result["metrics"],
                "reason": result["reason"],
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("create")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--spec", type=Path, required=True)
    p = sub.add_parser("record")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--result", type=Path, required=True)
    p = sub.add_parser("list")
    p.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "create":
        out = str(create(args.root, json.loads(args.spec.read_text())))
    elif args.command == "record":
        out = record(args.run, json.loads(args.result.read_text()))
    else:
        out = summarize(args.root)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
