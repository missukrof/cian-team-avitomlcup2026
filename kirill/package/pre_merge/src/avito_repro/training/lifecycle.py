"""Attempt isolation and cooperating host leases; never signal other processes."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile
import sys
from .runtime import write_json


@contextmanager
def leases(work):
    """Children inherit descriptors so an orphan worker retains both leases."""
    paths = [
        (Path("/tmp") if sys.platform == "linux" else Path(tempfile.gettempdir()))
        / f"avito-repro-host-{os.getuid()}.lock",
        work / "training.lock",
    ]
    streams = []
    try:
        for path in paths:
            stream = path.open("a+")
            streams.append(stream)
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "Another cooperating run/worker still owns the host or run lease"
                ) from None
        yield tuple(s.fileno() for s in streams)
    finally:
        # Do not LOCK_UN: an inherited worker may still be alive.
        for stream in streams:
            stream.close()


def inventory(work):
    result = {"files": {}, "dirs": []}
    for root in [work / "project", work / "packed"]:
        if not root.exists():
            continue
        for p in [root, *root.rglob("*")]:
            rel = str(p.relative_to(work))
            if p.is_symlink():
                result["files"][rel] = ["symlink", os.readlink(p)]
            elif p.is_file():
                st = p.stat()
                result["files"][rel] = [st.st_size, st.st_mtime_ns]
            elif p.is_dir():
                result["dirs"].append(rel)
    if (work / "raw_manifest.json").exists():
        p = work / "raw_manifest.json"
        st = p.stat()
        result["files"][p.name] = [st.st_size, st.st_mtime_ns]
    return result


def quarantine_partial(work, previous):
    """Move only newly created outputs; refuse modifications to prior inputs."""
    before = json.loads((previous / "before.json").read_text())
    after = inventory(work)
    for name, stamp in before["files"].items():
        if after["files"].get(name) != stamp:
            raise ValueError(
                "Failed stage changed an existing file; manual recovery required: "
                + name
            )
    target = previous / "quarantine"
    if target.exists():
        # A completed quarantine is reusable if there are no unaccounted outputs.
        recorded = json.loads((previous / "quarantine.json").read_text())
        if set(after["files"]) != set(before["files"]):
            raise ValueError("Outputs appeared after quarantine")
        return recorded
    target.mkdir()
    moved = []
    for name in sorted(after["files"].keys() - before["files"].keys()):
        source = work / name
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
        moved.append(name)
    for name in sorted(
        set(after["dirs"]) - set(before["dirs"]),
        key=lambda s: len(Path(s).parts),
        reverse=True,
    ):
        (work / name).rmdir()
    write_json(previous / "quarantine.json", {"preserved_outputs": moved})
    return {"preserved_outputs": moved}


def new_attempt(work, node, retry=False, reason=None):
    root = work / "stages" / node["id"].replace(":", "_")
    attempts = root / "attempts"
    existing = sorted(attempts.glob("[0-9]*"))
    if existing:
        if not retry or not reason or not reason.strip():
            raise FileExistsError(
                "Partial stage preserved; use explicit retry --stage ... --reason ..."
            )
        if (existing[-1] / "complete.json").exists():
            raise ValueError("Completed attempt must be verified, not retrained")
        quarantine_partial(work, existing[-1])
    elif retry:
        raise ValueError("No failed attempt to retry")
    folder = attempts / f"{len(existing) + 1:04d}"
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "before.json", inventory(work))
    write_json(
        folder / "attempt.json",
        {"number": len(existing) + 1, "reason": reason, "stage": node["id"]},
    )
    write_json(folder / "node.json", node)
    return folder
