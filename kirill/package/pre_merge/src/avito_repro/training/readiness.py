"""Read-only preparation checks. This module never starts a training stage."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .pipeline import graph
from .runtime import digest, validate_raw_embeddings
from .worker import refuse_active_claude_launchers

# Working-space allowance, NOT a measured full-run peak. Raw data already exists.
DEFAULT_FREE_GIB = 100
EXPECTED_PACKAGES = {
    "torch": "2.6.0+cu124",
    "numpy": "1.26.4",
    "pyarrow": "15.0.2",
    "polars": "2.0.0",
    "lightgbm": "4.7.0",
    "scipy": "1.15.3",
    "threadpoolctl": "3.7.0",
}


def inspect(data, work_parent, minimum_free_gib=DEFAULT_FREE_GIB, copy_manifest=None):
    """Inspect input bytes, installed versions and host capacity without GPU allocation."""
    data, work_parent = data.resolve(), work_parent.resolve()
    blockers = []
    report = {
        "data": str(data),
        "work_parent": str(work_parent),
        "training_started": False,
        "gpu_allocation_attempted": False,
        "minimum_free_gib": minimum_free_gib,
        "disk_allowance_is_estimate": True,
        "primary_stages": len(graph()),
        "splits": {},
    }
    try:
        validate_raw_embeddings(data)
        from .inputs import validate_sample

        report["sample"] = validate_sample(data)
        for split, expected in [("train", 512), ("val", 64), ("test", 64)]:
            paths = sorted((data / split / "impressions").glob("*.parquet"))
            report["splits"][split] = {
                "shards": len(paths),
                "expected_shards": expected,
                "embedding_bytes": (data / split / "item_embeddings/data.memmap")
                .stat()
                .st_size,
            }
            if len(paths) != expected:
                blockers.append("Incomplete raw impression shards: " + split)
        report["embedding_sizes_valid"] = True
    except (OSError, ValueError, KeyError) as error:
        report["embedding_sizes_valid"] = False
        blockers.append("Raw input check: " + str(error))
    if copy_manifest is not None:
        manifest = json.loads(copy_manifest.read_text())
        if manifest["status"] != "COMPLETE":
            blockers.append("Isolated data copy is not complete")
        else:
            mismatch = []
            for record in manifest["files"]:
                path = data / record["path"]
                if not path.resolve().is_relative_to(data):
                    raise ValueError("Copy manifest path escapes raw directory")
                if (
                    not path.is_file()
                    or path.stat().st_size != record["bytes"]
                    or digest(path) != record["sha256"]
                ):
                    mismatch.append(record["path"])
            report["copy_integrity"] = {
                "files_checked": len(manifest["files"]),
                "mismatches": mismatch,
            }
            if mismatch:
                blockers.append("Raw copy SHA256 mismatch")
    versions = {}
    for name, wanted in EXPECTED_PACKAGES.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        versions[name] = {"expected": wanted, "actual": actual}
        if actual != wanted:
            blockers.append(f"Environment: {name} expected {wanted}, found {actual}")
    report["packages"] = versions
    report["python"] = sys.version
    if sys.version_info[:2] != (3, 10):
        blockers.append("Full training environment requires Python 3.10")
    report["free_bytes"] = shutil.disk_usage(work_parent).free
    if report["free_bytes"] < minimum_free_gib * 1024**3:
        blockers.append(
            "Insufficient free space for the configured working-space allowance"
        )
    report["cpu_affinity"] = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )
    if sys.platform == "linux":
        from .resources import inspect_budget

        try:
            report["container_resources"] = inspect_budget(requested_cores=4)
            blockers.extend(report["container_resources"]["blockers"])
        except (OSError, ValueError, KeyError) as error:
            blockers.append("Container resource check: " + str(error))
    try:
        refuse_active_claude_launchers()
        report["other_training_launcher_detected"] = False
    except RuntimeError as error:
        report["other_training_launcher_detected"] = True
        blockers.append(str(error))
    try:
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        processes = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        report["gpu_inventory"] = gpu.stdout.strip()
        report["gpu_compute_pids"] = processes.stdout.strip().splitlines()
        if gpu.returncode or processes.returncode or not gpu.stdout.strip():
            blockers.append("GPU inventory could not be verified")
        elif processes.stdout.strip():
            blockers.append("GPU is occupied; leave existing work untouched")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        report["gpu_inventory"] = None
        blockers.append("No accessible NVIDIA GPU inventory")
    report["blockers"] = blockers
    report["status"] = (
        "PREPARATION_CHECK_PASSED_NOT_STARTED"
        if not blockers
        else "NOT_READY_FOR_FULL_GPU_RUN"
    )
    report["cuda_deterministic_operations_validated"] = False
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--work-parent", required=True, type=Path)
    parser.add_argument("--copy-manifest", type=Path)
    parser.add_argument("--minimum-free-gib", type=float, default=DEFAULT_FREE_GIB)
    args = parser.parse_args()
    if args.minimum_free_gib <= 0:
        parser.error("--minimum-free-gib must be positive")
    print(
        json.dumps(
            inspect(
                args.data, args.work_parent, args.minimum_free_gib, args.copy_manifest
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
