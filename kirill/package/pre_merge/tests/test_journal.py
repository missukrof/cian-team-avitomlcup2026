import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from avito_repro.journal import action, append, validate


class ActionJournalTests(unittest.TestCase):
    def test_chain_detects_tampering_and_failure_is_recorded(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            append("note", "No training", path=path)
            with self.assertRaisesRegex(RuntimeError, "fixture"):
                with action("Fixture operation", path=path):
                    raise RuntimeError("fixture")
            events = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([e["kind"] for e in events], ["note", "started", "failed"])
            self.assertEqual(validate(events), events[-1]["sha256"])
            events[0]["summary"] = "changed"
            with self.assertRaises(ValueError):
                validate(events)

    def test_success_is_recorded(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            with action("Fixture", path=path):
                pass
            events = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(events[-1]["kind"], "completed")
            validate(events)
