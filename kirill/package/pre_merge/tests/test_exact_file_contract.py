from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from avito_repro.core import compare


class ExactFileContract(unittest.TestCase):
    def test_identical_table_different_container_is_not_success(self):
        table = pa.table(
            {
                "feed_id": pa.array([1, 1], pa.int32()),
                "item_id": pa.array([10, 20], pa.int32()),
                "score": pa.array([0, 1], pa.float32()),
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.parquet", Path(directory) / "b.parquet"
            pq.write_table(table, a, compression="zstd")
            pq.write_table(table, b, compression=None)
            result = compare(a, b)
            self.assertFalse(result["parquet_bytes_equal"])
            self.assertTrue(all(v["bitwise_equal"] for v in result["columns"].values()))
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "avito_repro.cli",
                    "compare",
                    "--candidate",
                    str(a),
                    "--reference",
                    str(b),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(process.returncode, 2)


if __name__ == "__main__":
    unittest.main()
