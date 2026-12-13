"""Import SHA-pinned artifacts from another complete local copy of this repository."""

from pathlib import Path
import argparse
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--models", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    runtime = json.loads((ROOT / "manifests/runtime.json").read_text())
    files = runtime["files"] + runtime["source_files"]
    if args.models:
        models = json.loads((ROOT / "manifests/models_sources.json").read_text())
        files += models["files"] + [models["source_archive"]]
        upstream = json.loads(
            (ROOT / "manifests/external_v11_provenance.json").read_text()
        )
        files += [dict(e, local=e["path"]) for e in upstream["files"]]
    copied = existing = 0
    for entry in files:
        rel = entry["local"]
        src, dst = source / rel, ROOT / rel
        if not src.resolve().is_relative_to(source) or not dst.resolve().is_relative_to(
            ROOT
        ):
            raise ValueError(f"Path outside bundle: {rel}")
        if dst.exists():
            if dst.stat().st_size != entry["bytes"] or digest(dst) != entry["sha256"]:
                raise ValueError(f"Existing different file preserved: {rel}")
            existing += 1
            continue
        if (
            not src.is_file()
            or src.stat().st_size != entry["bytes"]
            or digest(src) != entry["sha256"]
        ):
            raise ValueError(f"Missing or invalid source: {rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".partial")
        shutil.copyfile(src, tmp)
        if digest(tmp) != entry["sha256"]:
            raise ValueError(f"Copy checksum failed: {rel}")
        tmp.replace(dst)
        copied += 1
    print(
        json.dumps({"status": "PASS", "copied": copied, "existing_verified": existing})
    )


if __name__ == "__main__":
    main()
