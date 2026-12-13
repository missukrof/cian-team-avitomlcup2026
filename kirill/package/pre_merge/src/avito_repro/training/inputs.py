"""Official input and submission contracts; no model imports or training."""

from pathlib import Path
import hashlib


def key_array(feed, item):
    import numpy as np

    return (np.asarray(feed, np.int64) << 32) | np.asarray(item, np.int64)


def validate_sample(data, check_test=True, sample_path=None):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    data = Path(data)
    table = pq.read_table(sample_path or data / "sample_submission.parquet")
    for name, dtype in [("feed_id", pa.int32()), ("item_id", pa.int32())]:
        if (
            name not in table.column_names
            or table[name].type != dtype
            or table[name].null_count
        ):
            raise ValueError("Invalid sample column: " + name)
    keys = key_array(table["feed_id"], table["item_id"])
    ordered = np.sort(keys)
    if len(keys) == 0 or len(np.unique(keys)) != len(keys):
        raise ValueError("Sample keys must be nonempty and unique")
    if check_test:
        parts = []
        for shard in sorted((data / "test/impressions").glob("*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(
                columns=["feed_id", "item_id"]
            ):
                frame = pa.Table.from_batches([batch])
                counts = pc.list_value_length(frame["item_id"]).to_numpy()
                parts.append(
                    key_array(
                        np.repeat(frame["feed_id"].to_numpy(), counts),
                        pc.list_flatten(frame["item_id"]).to_numpy(),
                    )
                )
        actual = np.sort(np.concatenate(parts)) if parts else np.array([], np.int64)
        if not np.array_equal(ordered, actual):
            raise ValueError("Sample keys do not match test candidates")
    return {
        "rows": len(keys),
        "key_set_sha256": hashlib.sha256(ordered.astype("<i8").tobytes()).hexdigest(),
    }


def validate_submission(path, data):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    frame = pq.read_table(path)
    if frame.column_names != ["feed_id", "item_id", "score"]:
        raise ValueError("Submission columns differ")
    if [frame[n].type for n in frame.column_names] != [
        pa.int32(),
        pa.int32(),
        pa.float32(),
    ]:
        raise ValueError("Submission dtypes differ")
    if (
        any(frame[n].null_count for n in frame.column_names)
        or not np.isfinite(frame["score"].to_numpy()).all()
    ):
        raise ValueError("Submission contains missing/nonfinite values")
    sample = pq.read_table(
        Path(data) / "sample_submission.parquet", columns=["feed_id", "item_id"]
    )
    keys = key_array(frame["feed_id"], frame["item_id"])
    expected = key_array(sample["feed_id"], sample["item_id"])
    if len(np.unique(keys)) != len(keys) or not np.array_equal(
        np.sort(keys), np.sort(expected)
    ):
        raise ValueError("Submission keys differ from sample")
    return {
        "rows": len(keys),
        "ordered_keys_sha256": hashlib.sha256(keys.astype("<i8").tobytes()).hexdigest(),
    }
