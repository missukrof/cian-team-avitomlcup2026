"""One explicit, no-training command for tests, style and code-only Git checks."""

import argparse
from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
import subprocess
import sys

from .journal import action, append

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict", action="store_true", help="Fail if any required test is skipped"
    )
    args = parser.parse_args()
    output = (
        ROOT
        / ".local/checks"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    )
    output.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTHONPATH=str(ROOT / "src"),
        AVITO_ACTION_JOURNAL=str(output / "test_actions.jsonl"),
    )
    ruff = [sys.executable, "-m", "ruff"]
    commands = [
        ("tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]),
        (
            "style",
            [
                *ruff,
                "check",
                "src",
                "scripts/check_code_only.py",
            ],
        ),
        ("format", [*ruff, "format", "--check", "src"]),
        ("git_code_only", [sys.executable, "scripts/check_code_only.py"]),
        (
            "diff",
            [
                "git",
                "diff",
                "--check",
                "--",
                ".",
                ":(exclude)vendor",
                ":(exclude)configs",
            ],
        ),
        (
            "staged_diff",
            [
                "git",
                "diff",
                "--cached",
                "--check",
                "--",
                ".",
                ":(exclude)vendor",
                ":(exclude)configs",
            ],
        ),
    ]
    results = []
    with action(
        "Repository checks; no training", {"output": str(output.relative_to(ROOT))}
    ):
        for label, command in commands:
            with (output / (label + ".log")).open("x") as log:
                result = subprocess.run(
                    command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                )
            results.append(
                {"check": label, "exit_code": result.returncode, "log": label + ".log"}
            )
        test_log = (output / "tests.log").read_text()
        skipped = re.search(r"OK \(skipped=(\d+)\)", test_log)
        report = {
            "unit_tests_skipped": int(skipped.group(1)) if skipped else 0,
            "status": "PASS"
            if all(r["exit_code"] == 0 for r in results)
            and not (args.strict and skipped)
            else "FAILED",
            "strict_no_skips": args.strict,
            "checks": results,
            "training_started": False,
            "GPU_used": False,
        }
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        append(
            "result",
            "Repository checks: " + report["status"],
            {"report": str((output / "result.json").relative_to(ROOT))},
        )
        print(json.dumps(dict(report, report=str(output / "result.json")), indent=2))
        if report["status"] != "PASS":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
