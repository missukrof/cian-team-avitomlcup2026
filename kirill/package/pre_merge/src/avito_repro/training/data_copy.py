"""Create an isolated, verified raw-data copy without modifying shared inputs.

An incomplete embedding file is reconstructed from its complete numbered parts.
Every output is read back and SHA256-checked before it receives its final name.
This command never imports a model or starts training.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

BLOCK_BYTES = 4 * 1024**2


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def signature(path):
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns, stat.st_ino)


def embedding_sources(source, split):
    folder = source / split / "item_embeddings"
    meta = json.loads((folder / "data.meta").read_text())
    if meta["dtype"] != "int8" or meta["order"] != "C" or len(meta["shape"]) != 2:
        raise ValueError("Expected official C-order int8 embedding matrix")
    expected = math.prod(meta["shape"])
    original = folder / "data.memmap"
    if original.stat().st_size == expected:
        return [original], expected
    parts = sorted(
        (source.parent / (split + "_item_embeddings_parts")).glob("data.memmap.part_*")
    )
    if not parts or [p.name for p in parts] != [
        f"data.memmap.part_{i:02d}" for i in range(len(parts))
    ]:
        raise ValueError("Missing or non-contiguous embedding parts: " + split)
    if sum(p.stat().st_size for p in parts) != expected:
        raise ValueError("Embedding parts do not match the metadata size: " + split)
    if any(p.stat().st_size % meta["shape"][1] for p in parts):
        raise ValueError("An embedding part ends inside a vector")
    return parts, expected


def copy_verified(inputs, target, rate_bytes, progress):
    """Hash source bytes while copying, then independently hash destination bytes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".partial")
    if target.exists() or temporary.exists():
        raise FileExistsError(target)
    combined = hashlib.sha256()
    records, total = [], 0
    started = time.monotonic()
    with temporary.open("xb") as output:
        for source in inputs:
            before = signature(source)
            individual = hashlib.sha256()
            with source.open("rb") as stream:
                for block in iter(lambda: stream.read(BLOCK_BYTES), b""):
                    output.write(block)
                    individual.update(block)
                    combined.update(block)
                    total += len(block)
                    progress(total)
                    delay = total / rate_bytes - (time.monotonic() - started)
                    if delay > 0:
                        time.sleep(delay)
            if signature(source) != before:
                raise RuntimeError("Source changed during copy: " + str(source))
            records.append(
                {
                    "path": str(source),
                    "bytes": before[0],
                    "sha256": individual.hexdigest(),
                    "size_mtime_inode_unchanged": True,
                }
            )
        output.flush()
        os.fsync(output.fileno())
    verification = hashlib.sha256()
    with temporary.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_BYTES), b""):
            verification.update(block)
    if temporary.stat().st_size != total or verification.digest() != combined.digest():
        raise RuntimeError("Destination verification failed: " + str(target))
    temporary.replace(target)
    return {
        "bytes": total,
        "sha256": verification.hexdigest(),
        "sources": records,
        "destination_readback_verified": True,
    }


def restore(source, destination, rate_mib=32):
    source, destination = source.resolve(), destination.resolve()
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Source and destination must be disjoint")
    if destination.exists():
        raise FileExistsError(
            "A fresh destination is required; existing copies are preserved"
        )
    if rate_mib <= 0:
        raise ValueError("Copy rate must be positive")
    from .inputs import validate_sample

    validate_sample(source)
    sample = source / "sample_submission.parquet"
    tasks = [([sample], Path(sample.name), sample.stat().st_size)]
    for split, count in [("train", 512), ("val", 64), ("test", 64)]:
        inputs, size = embedding_sources(source, split)
        tasks.append((inputs, Path(split) / "item_embeddings/data.memmap", size))
        meta = source / split / "item_embeddings/data.meta"
        tasks.append(([meta], meta.relative_to(source), meta.stat().st_size))
        shards = sorted((source / split / "impressions").glob("*.parquet"))
        if len(shards) != count:
            raise ValueError(f"Expected {count} {split} shards, found {len(shards)}")
        for shard in shards:
            tasks.append(([shard], shard.relative_to(source), shard.stat().st_size))
    total = sum(size for _, _, size in tasks)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < total + 4 * 1024**3:
        raise RuntimeError("Insufficient space for isolated raw copy plus 4 GiB margin")
    destination.mkdir()
    started, last_update = time.monotonic(), [0.0]
    results = []
    status_path = destination / "_copy_status.json"
    try:
        for inputs, relative, expected in tasks:

            def progress(written):
                now = time.monotonic()
                if now - last_update[0] > 5:
                    write_json(
                        status_path,
                        {
                            "status": "COPYING",
                            "file": str(relative),
                            "current_bytes": written,
                            "completed_files": len(results),
                            "total_files": len(tasks),
                            "total_bytes": total,
                            "seconds": now - started,
                            "training_started": False,
                        },
                    )
                    last_update[0] = now

            result = copy_verified(
                inputs, destination / relative, rate_mib * 1024**2, progress
            )
            if result["bytes"] != expected:
                raise ValueError("Unexpected output size: " + str(relative))
            results.append(dict(path=str(relative), **result))
            write_json(
                destination / "_copy_manifest.json",
                {"status": "IN_PROGRESS", "files": results},
            )
        report = {
            "status": "COMPLETE",
            "files": results,
            "bytes": total,
            "seconds": time.monotonic() - started,
            "source": str(source),
            "destination": str(destination),
            "training_started": False,
            "shared_inputs_modified": False,
            "symlinks_created": 0,
            "integrity_scope": "Source stream SHA256 equals independent destination readback; not a publisher checksum",
        }
        write_json(destination / "_copy_manifest.json", report)
        write_json(status_path, {k: v for k, v in report.items() if k != "files"})
        return report
    except Exception as error:
        write_json(
            status_path,
            {
                "status": "FAILED",
                "error": type(error).__name__,
                "message": str(error),
                "completed_files": len(results),
                "training_started": False,
                "partial_files_preserved": True,
            },
        )
        raise


def complete_sample(source_file, destination, previous_manifest, output_manifest):
    """Explicit additive repair for old 646-file copies; keep the old manifest."""
    from .inputs import validate_sample
    from .runtime import digest

    source_file, destination = source_file.resolve(), destination.resolve()
    target = destination / "sample_submission.parquet"
    if target.exists() or output_manifest.exists():
        raise FileExistsError(
            "Sample or new manifest already exists; inspect before retry"
        )
    if output_manifest.resolve().is_relative_to(destination):
        raise ValueError("Keep service manifests outside raw training inputs")
    previous = json.loads(previous_manifest.read_text())
    if previous.get("status") != "COMPLETE" or not previous.get("files"):
        raise ValueError("A completed original copy manifest is required")
    for row in previous["files"]:
        path = destination / row["path"]
        if (
            not path.resolve().is_relative_to(destination)
            or not path.is_file()
            or digest(path) != row["sha256"]
        ):
            raise ValueError("Existing raw copy differs: " + row["path"])
    validate_sample(destination, sample_path=source_file)
    copied = copy_verified([source_file], target, 32 * 1024**2, lambda _: None)
    result = dict(
        previous,
        files=[*previous["files"], dict(path=target.name, **copied)],
        bytes=previous["bytes"] + copied["bytes"],
        predecessor_manifest_sha256=digest(previous_manifest),
        sample_added_without_recopy=True,
    )
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_manifest, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--rate-mib", type=float, default=32)
    parser.add_argument(
        "--complete-sample",
        action="store_true",
        help="Source is the official sample file; destination is an existing isolated raw copy",
    )
    parser.add_argument("--previous-manifest", type=Path)
    parser.add_argument("--output-manifest", type=Path)
    args = parser.parse_args()
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, [max(os.sched_getaffinity(0))])
    os.nice(19)
    if args.complete_sample:
        if args.previous_manifest is None or args.output_manifest is None:
            parser.error("--complete-sample requires both manifest paths")
        result = complete_sample(
            args.source, args.destination, args.previous_manifest, args.output_manifest
        )
    else:
        result = restore(args.source, args.destination, args.rate_mib)
    print(json.dumps({k: v for k, v in result.items() if k != "files"}), flush=True)


if __name__ == "__main__":
    main()
