"""Independently reconstruct the V11 input values from NN+V4 components."""

from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
from .core import read_json, sha256


def main():
    root = Path(__file__).resolve().parents[2]
    m = read_json(root / "manifests/external_v11_provenance.json")
    for e in m["files"]:
        if sha256(root / e["path"]) != e["sha256"]:
            raise ValueError("V11 upstream checksum mismatch")
    base = root / "artifacts/models/upstream_v11"
    nn = pq.read_table(base / "test_components.parquet")
    v4 = pq.read_table(base / "submission_prior_residual.parquet")
    v11 = pq.read_table(root / "artifacts/runtime/ext/codex_v11.parquet")

    def sorted_arrays(t):
        f = t["feed_id"].to_numpy()
        i = t["item_id"].to_numpy()
        key = f.astype(np.int64) << 32 | i.astype(np.int64)
        o = np.argsort(key)
        return key[o], o

    key, o = sorted_arrays(nn)
    k4, o4 = sorted_arrays(v4)
    k11, o11 = sorted_arrays(v11)
    assert np.array_equal(key, k4) and np.array_equal(key, k11)
    fid = nn["feed_id"].to_numpy()[o]
    z = nn["nn_score"].to_numpy()[o].astype(np.float64)
    a = v4["score"].to_numpy()[o4].astype(np.float64)
    off = np.r_[0, np.flatnonzero(fid[1:] != fid[:-1]) + 1, len(fid)]
    center = np.concatenate(
        [a[start:stop] - a[start:stop].mean() for start, stop in zip(off[:-1], off[1:])]
    )
    s = (z + 2.0640996865098367 * center).astype(np.float32)
    expected = v11["score"].to_numpy()[o11]
    assert s.tobytes() == expected.tobytes()
    out = {
        "status": "V11_VALUES_BITWISE_RECONSTRUCTED",
        "rows": len(s),
        "different_values": int(np.count_nonzero(s != expected)),
        "maximum_absolute_error": float(abs(s - expected).max()),
        "source_files_SHA_verified": True,
        "formula": m["formula"],
        "note": "No retraining or inference; reconstruct scores from independently frozen NN and V4. Serialization of the intermediate Polars container is not regenerated.",
    }
    p = root / "outputs/v11_upstream_verification.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
