from pathlib import Path
import argparse
import json
import platform
import sys
from .core import verify_inputs, reproduce, compare, read_json


def main():
    p = argparse.ArgumentParser(
        description="Exact frozen-component replay; no network or training."
    )
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    q = sub.add_parser("reproduce")
    q.add_argument("--target", default="best")
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--no-compare", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--candidate", type=Path, required=True)
    c.add_argument("--reference", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    if a.command == "verify":
        out = verify_inputs(root)
    elif a.command == "compare":
        out = compare(a.candidate, a.reference)
    else:
        if a.output.exists():
            raise FileExistsError(f"Refusing to overwrite: {a.output}")
        check = verify_inputs(root)
        out = reproduce(root, a.target, a.output)
        if not a.no_compare:
            ref = next(
                r
                for r in read_json(root / "manifests/reference.json")["references"]
                if r["name"] == out["target"]
            )
            out["comparison"] = compare(a.output, root / ref["path"])
        out["input_verification"] = check
        import numpy
        import pyarrow

        out["local_environment"] = {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pyarrow": pyarrow.__version__,
            "platform": platform.platform(),
        }
        report = a.output.with_suffix(".reproduction.json")
        report.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    comparison = out if a.command == "compare" else out.get("comparison")
    if comparison is not None and not comparison["parquet_bytes_equal"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
