"""Reject datasets, models, predictions and binary blobs in Git, including history."""

import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".py",
    ".cpp",
    ".sh",
    ".md",
    ".json",
    ".csv",
    ".toml",
    ".lock",
    ".yml",
    ".yaml",
}
TEXT_NAMES = {".gitignore", ".gitattributes", "LICENSE", "NOTICE"}
FORBIDDEN_DIRS = {
    "artifacts",
    "data",
    "datasets",
    "models",
    "weights",
    "checkpoints",
    "outputs",
    ".local",
    ".venv",
    "__pycache__",
}


def allowed_path(name):
    path = Path(name)
    # Vendored packages have source modules in folders such as avito_ranker/data.
    vendored_source = path.parts[0] == "vendor" and path.suffix == ".py"
    if not vendored_source and any(part in FORBIDDEN_DIRS for part in path.parts):
        return False
    return (
        path.suffix in TEXT_SUFFIXES
        or path.name in TEXT_NAMES
        or (path.suffix == ".txt" and path.name.startswith("requirements"))
    )


def check(root=ROOT):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])

    records = set()
    for line in git("ls-files", "--stage", "-z").split(b"\0"):
        if line:
            head, name = line.split(b"\t", 1)
            mode, object_id, _ = head.decode().split()
            records.add((mode, object_id, name.decode()))
    refs = git("rev-list", "--all").decode().splitlines()
    for commit in refs:
        for line in git("ls-tree", "-r", "-z", commit).split(b"\0"):
            if line:
                head, name = line.split(b"\t", 1)
                mode, kind, object_id = head.decode().split()
                if kind == "blob":
                    records.add((mode, object_id, name.decode()))
    failures, checked_blobs = [], set()
    for mode, object_id, name in sorted(records):
        if mode == "120000" or not allowed_path(name):
            failures.append(
                {"path": name, "reason": "Disallowed path/type, including history"}
            )
            continue
        if object_id in checked_blobs:
            continue
        checked_blobs.add(object_id)
        size = int(git("cat-file", "-s", object_id))
        if size > 2 * 1024**2:
            failures.append(
                {"path": name, "reason": "Text file exceeds 2 MiB review limit"}
            )
            continue
        content = git("cat-file", "-p", object_id)
        try:
            content.decode("utf-8")
            if b"\0" in content:
                raise ValueError("NUL byte")
        except (UnicodeDecodeError, ValueError):
            failures.append({"path": name, "reason": "Binary content"})
    return {
        "status": "PASS" if records and not failures else "FAILED",
        "git_file_versions_checked": len(records),
        "commits_checked": len(refs),
        "failures": failures,
        "scope": "index and all reachable Git history; not a secret scanner",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report = check()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
