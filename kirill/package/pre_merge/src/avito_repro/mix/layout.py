"""Where the saved inputs of a mix live. Read from a JSON file, never hard-coded."""

from dataclasses import dataclass
import json
import os
from pathlib import Path

REQUIRED = ("packed", "runs", "adjustments", "f5_buckets", "extra_root")


@dataclass(frozen=True)
class Layout:
    """Folders of one working copy of the solution.

    packed       packed arrays: <packed>/{val,test}/<name>.npy (n_cand, user_id, timestamp, ...)
    runs         one folder per run with val_scores.npy and test_scores.npy
    adjustments  future-correction models: <ver>_adj_{val,test}.npy, <ver>_X_val.npy,
                 <ver>_hasfut_test.npy
    f5_buckets   f5_bucket_ext_{val,test}.npy for the bucket part of the correction
    extra_root   root for test-only external scores named in a mix manifest
    sample_submission  optional parquet with the expected (feed_id, item_id) keys
    """

    packed: Path
    runs: Path
    adjustments: Path
    f5_buckets: Path
    extra_root: Path
    sample_submission: Path | None = None

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text())
        missing = [k for k in REQUIRED if k not in raw]
        if missing:
            raise KeyError(f"Layout {path} lacks keys: {missing}")

        def expand(value):
            return Path(os.path.expandvars(os.path.expanduser(value)))

        sample = raw.get("sample_submission")
        return cls(
            **{k: expand(raw[k]) for k in REQUIRED},
            sample_submission=expand(sample) if sample else None,
        )
