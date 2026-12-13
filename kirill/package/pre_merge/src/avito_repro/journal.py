"""Append-only local action journal. No credentials, raw rows or environment dumps."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

DEFAULT_PATH = Path(
    os.environ.get(
        "AVITO_ACTION_JOURNAL",
        str(Path(__file__).resolve().parents[2] / ".local/actions.jsonl"),
    )
)


def event_hash(event):
    value = {k: v for k, v in event.items() if k != "sha256"}
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def validate(events):
    """Detect changed/reordered/interior-missing records; not a signed audit trail."""
    previous = None
    for index, event in enumerate(events, 1):
        if (
            event["sequence"] != index
            or event["previous_sha256"] != previous
            or event["sha256"] != event_hash(event)
        ):
            raise ValueError("Journal chain mismatch at event " + str(index))
        previous = event["sha256"]
    return previous


def append(kind, summary, details=None, path=DEFAULT_PATH):
    """Append under a file lock and fsync; leave existing evidence unchanged."""
    import fcntl
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        events = [json.loads(line) for line in stream if line.strip()]
        previous = validate(events)
        event = {
            "sequence": len(events) + 1,
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            "summary": summary,
            "details": details or {},
            "previous_sha256": previous,
        }
        event["sha256"] = event_hash(event)
        stream.seek(0, 2)
        stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return event


@contextmanager
def action(summary, details=None, path=DEFAULT_PATH):
    """Record start and terminal outcome of an explicit operation, including failures."""
    begin = append("started", summary, details, path)
    try:
        yield
    except BaseException as error:
        append(
            "failed",
            summary,
            {"started_sequence": begin["sequence"], "error_type": type(error).__name__},
            path,
        )
        raise
    else:
        append("completed", summary, {"started_sequence": begin["sequence"]}, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument(
        "--kind", choices=["note", "decision", "result", "blocker"], default="note"
    )
    add.add_argument("--summary", required=True)
    sub.add_parser("verify")
    args = parser.parse_args()
    if args.command == "add":
        print(
            json.dumps(
                append(args.kind, args.summary, path=args.path), ensure_ascii=False
            )
        )
    else:
        events = [
            json.loads(line)
            for line in args.path.read_text().splitlines()
            if line.strip()
        ]
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "events": len(events),
                    "last_sha256": validate(events),
                }
            )
        )


if __name__ == "__main__":
    main()
