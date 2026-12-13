from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest


class ArtifactImport(unittest.TestCase):
    def test_copy_verify_and_preserve_existing_different_file(self):
        script = Path(__file__).resolve().parents[1] / "scripts/import_artifacts.py"
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source, destination = base / "source", base / "destination"
            rel = "artifacts/runtime/example.dat"
            payload = b"frozen component bytes"
            (source / rel).parent.mkdir(parents=True)
            (source / rel).write_bytes(payload)
            (destination / "scripts").mkdir(parents=True)
            (destination / "manifests").mkdir()
            shutil.copy2(script, destination / "scripts/import_artifacts.py")
            manifest = {
                "files": [
                    {
                        "local": rel,
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ],
                "source_files": [],
            }
            (destination / "manifests/runtime.json").write_text(json.dumps(manifest))
            command = [
                sys.executable,
                str(destination / "scripts/import_artifacts.py"),
                "--source",
                str(source),
            ]
            first = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual((destination / rel).read_bytes(), payload)
            second = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            self.assertEqual(second.returncode, 0, second.stderr)
            (destination / rel).write_bytes(b"existing user bytes")
            third = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertNotEqual(third.returncode, 0)
            self.assertEqual((destination / rel).read_bytes(), b"existing user bytes")

    def test_reproduce_refuses_existing_output_before_loading_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            protected = Path(temporary) / "reference.parquet"
            protected.write_bytes(b"keep me")
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "avito_repro.cli",
                    "--root",
                    temporary,
                    "reproduce",
                    "--output",
                    str(protected),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("Refusing to overwrite", process.stderr)
            self.assertEqual(protected.read_bytes(), b"keep me")


if __name__ == "__main__":
    unittest.main()
