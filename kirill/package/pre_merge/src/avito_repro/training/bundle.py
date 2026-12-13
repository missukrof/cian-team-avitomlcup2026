"""Versioned run snapshots. Execution never reads mutable live recipes."""

import hashlib
import importlib.metadata
import json
import platform
import shutil
from .runtime import digest, write_json, REPO


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def environment():
    names = [
        "numpy",
        "pyarrow",
        "torch",
        "scipy",
        "polars",
        "lightgbm",
        "threadpoolctl",
    ]
    packages = {}
    for name in names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": packages,
    }


def freeze(work):
    root = work / "bundle"
    root.mkdir()
    paths = sorted(
        {
            *REPO.glob("requirements*"),
            *REPO.glob("pyproject.toml"),
            *REPO.glob("src/**/*.py"),
            *REPO.glob("configs/*"),
            *REPO.glob("vendor/original/upstream_v11/*.json"),
        }
    )
    records = []
    for path in paths:
        if not path.is_file():
            continue
        rel = path.relative_to(REPO)
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        records.append({"path": str(rel), "sha256": digest(target)})
    source = json.loads((work / "source_manifest.json").read_text())
    origin = [
        {"path": r["source"], "sha256": r["source_sha256"]} for r in source["files"]
    ]
    record = {"files": records, "vendor_origins": origin}
    record["fingerprint"] = fingerprint(record)
    write_json(work / "bundle_manifest.json", record)
    return record["fingerprint"]


def verify(work):
    record = json.loads((work / "bundle_manifest.json").read_text())
    if (
        fingerprint({k: v for k, v in record.items() if k != "fingerprint"})
        != record["fingerprint"]
    ):
        raise ValueError("Bundle manifest changed")
    for row in record["files"]:
        path = (work / "bundle" / row["path"]).resolve()
        if (
            not path.is_relative_to((work / "bundle").resolve())
            or digest(path) != row["sha256"]
        ):
            raise ValueError("Frozen run bundle changed: " + row["path"])
    source = json.loads((work / "source_manifest.json").read_text())
    origins = [
        {"path": r["source"], "sha256": r["source_sha256"]} for r in source["files"]
    ]
    if origins != record["vendor_origins"]:
        raise ValueError("Source origins changed")
    for row in source["files"]:
        path = (work / row["materialized"]).resolve()
        if not path.is_relative_to(work.resolve()) or digest(path) != row["sha256"]:
            raise ValueError("Materialized source changed")
    return record["fingerprint"]


def recipe(work, relative):
    path = work / "bundle" / relative
    if not path.resolve().is_relative_to((work / "bundle").resolve()):
        raise ValueError("Recipe escapes bundle")
    return json.loads(path.read_text())
