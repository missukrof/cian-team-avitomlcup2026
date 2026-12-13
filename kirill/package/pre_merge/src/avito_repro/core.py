"""Faithful Float64 ensemble arithmetic; preserve original operation ordering."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ALIASES = {"best": "s42_q41_h40w6_h42w6", "m43": "t43_s42_h43w6"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def verify_inputs(root):
    manifest = read_json(root / "manifests/runtime.json")
    rows = []
    for e in manifest["files"] + manifest["source_files"]:
        p = root / e["local"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing artifact: {e['local']}")
        actual = sha256(p)
        if p.stat().st_size != e["bytes"] or actual != e["sha256"]:
            raise ValueError(f"Artifact SHA/size mismatch: {e['local']}")
        rows.append(e["local"])
    return {
        "status": "PASS",
        "files": len(rows),
        "bytes": sum(e["bytes"] for e in manifest["files"] + manifest["source_files"]),
    }


def transforms(scores, offsets):
    rank = np.empty(len(scores), np.float64)
    zs = np.empty(len(scores), np.float64)
    for a, b in zip(offsets[:-1], offsets[1:]):
        x = scores[a:b].astype(np.float64)
        z = (x - x.mean()) / (x.std() + 1e-9)
        rank[a:b] = x.argsort(kind="stable").argsort() / max(b - a - 1, 1) + 1e-7 * z
        zs[a:b] = z
    return rank, zs


def integer_ranks(scores, offsets):
    out = np.empty(len(scores), np.float64)
    for a, b in zip(offsets[:-1], offsets[1:]):
        out[a:b] = np.searchsorted(np.sort(scores[a:b]), scores[a:b], side="left")
    return out


def align_extra(path, feed_ids, item_ids):
    t = pq.read_table(path)
    key = t["feed_id"].to_numpy().astype(np.int64) << 32 | t[
        "item_id"
    ].to_numpy().astype(np.int64)
    own = feed_ids.astype(np.int64) << 32 | item_ids.astype(np.int64)
    order = np.argsort(key)
    idx = np.searchsorted(key[order], own)
    if (
        len(np.unique(key)) != len(key)
        or np.any(idx >= len(key))
        or not np.array_equal(key[order][idx], own)
    ):
        raise ValueError("External V11 key mismatch")
    return t["score"].to_numpy().astype(np.float64)[order][idx]


def correction(root, cfg, rows):
    rt = root / "artifacts/runtime"
    versions = [cfg.get("ver", "leak3")]
    avg = cfg.get("avg_with") or []
    versions += [avg] if isinstance(avg, str) else list(avg)
    total = None
    centers = {}
    for v in versions:
        val = np.load(rt / "adjustments" / f"{v}_adj_val.npy").astype(np.float64)
        mask = np.load(rt / f"{v}_val_covered.npy")
        test = np.load(rt / "adjustments" / f"{v}_adj_test.npy").astype(np.float64)
        has = np.load(rt / "adjustments" / f"{v}_hasfut_test.npy")
        c = val[mask].mean()
        centers[v] = float(c)
        a = np.where(has, test - c, 0.0)
        if len(a) != rows:
            raise ValueError(f"{v} adjustment row mismatch")
        total = a if total is None else total + a
    total = total / len(versions)
    if cfg.get("tanh"):
        t = cfg["tanh"]
        corr = cfg["k"] * t * np.tanh(total / t)
    else:
        c = cfg.get("clip", 99.0)
        corr = cfg["k"] * np.clip(total, -c, c)
    lift = None
    if cfg.get("ext"):
        y = np.load(rt / "val_targets.npy").astype(np.float64)
        base = y.mean()
        bv = np.load(rt / "f5_bucket_ext_val.npy")
        bt = np.load(rt / "f5_bucket_ext_test.npy")
        lift = np.zeros(19)
        groups = {
            "<30m": [0, 1, 2],
            "30m-24h": [3, 4, 5, 6, 7, 8],
            "1-2d": [9, 10, 11],
            "2-4d": [12, 13, 14],
        }
        kg = cfg.get("ext_k", {"<30m": 0.1, "30m-24h": 0.07, "1-2d": 0.1, "2-4d": 0.1})
        for group, ks in groups.items():
            for k in ks:
                m = bv == k
                lift[k] = kg[group] * (y[m].mean() / base - 1) if m.sum() > 50 else 0.0
        corr = corr + lift[bt]
    if cfg.get("min_h") or cfg.get("f5_6"):
        raise NotImplementedError(
            "This snapshot does not use min_h/f5_6; new inputs must be explicitly frozen first"
        )
    return corr, {
        "adjustment_centers_full_precision": centers,
        "f5_lift_full_precision": None if lift is None else lift.tolist(),
    }


def reproduce(root, target, output, progress=print):
    target = ALIASES.get(target, target)
    cfg = read_json(root / "configs" / f"{target}.json")
    rt = root / "artifacts/runtime"
    idx = np.load(rt / "test_index.npz", allow_pickle=False)
    nc = idx["n_cand"]
    off = np.r_[0, np.cumsum(nc, dtype=np.int64)]
    item = idx["c_item"]
    feed = np.repeat(idx["feed_id"], nc)
    rows = len(item)
    if off[-1] != rows or len(feed) != rows:
        raise ValueError("Packed test index mismatch")
    total_rank = total_z = None
    wsum = 0.0
    start = time.monotonic()
    parts = cfg["runs"] + cfg["extra"]
    for j, (name, w) in enumerate(parts):
        if j < len(cfg["runs"]):
            scores = np.load(rt / "runs" / name / "test_scores.npy", mmap_mode="r")
        else:
            scores = align_extra(rt / name, feed, item)
        if len(scores) != rows or not np.isfinite(scores).all():
            raise ValueError(f"Invalid scores: {name}")
        r, z = transforms(scores, off)
        wr = r * w
        wz = z * w
        total_rank = wr if total_rank is None else total_rank + wr
        total_z = wz if total_z is None else total_z + wz
        wsum += w
        if (j + 1) % 8 == 0 or j + 1 == len(parts):
            progress(
                json.dumps(
                    {
                        "stage": "blend",
                        "member": j + 1,
                        "total": len(parts),
                        "seconds": round(time.monotonic() - start, 2),
                    }
                )
            )
    flags = np.load(rt / "test_future_flags.npz", allow_pickle=False)
    rank = total_rank / wsum
    rank = rank + 10.0 * flags["in_history"] - 0.5 * flags["in_candidates"]
    z = total_z / wsum
    if cfg["cfg"].get("z_eps"):
        rank = rank + cfg["cfg"]["z_eps"] * z
    corr, calibration = correction(root, cfg["cfg"], rows)
    scores = integer_ranks(rank + corr, off).astype(np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite final scores")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "feed_id": pa.array(feed, pa.int32()),
            "item_id": pa.array(item, pa.int32()),
            "score": pa.array(scores, pa.float32()),
        }
    )
    pq.write_table(table, output, compression="zstd")
    return {
        "target": target,
        "rows": rows,
        "feeds": len(nc),
        "members": len(cfg["runs"]),
        "extra_members": len(cfg["extra"]),
        "sum_weights_including_V11": wsum,
        "output": str(output),
        "sha256": sha256(output),
        "seconds": time.monotonic() - start,
        **calibration,
    }


def compare(candidate, reference):
    a = pq.read_table(candidate)
    b = pq.read_table(reference)
    if a.schema != b.schema:
        raise AssertionError(f"Schema mismatch: {a.schema} vs {b.schema}")
    result = {
        "candidate_sha256": sha256(candidate),
        "reference_sha256": sha256(reference),
        "rows": len(a),
        "schema_equal": True,
        "columns": {},
    }
    for k in ["feed_id", "item_id", "score"]:
        x = a[k].to_numpy()
        y = b[k].to_numpy()
        if len(x) != len(y):
            raise AssertionError("Row count mismatch")
        exact = np.array_equal(x, y)
        bits = x.tobytes() == y.tobytes()
        result["columns"][k] = {
            "exact_equal": exact,
            "bitwise_equal": bits,
            "different_rows": int(np.count_nonzero(x != y)),
        }
        if not bits:
            raise AssertionError(f"{k} differs: {result['columns'][k]}")
    result["parquet_bytes_equal"] = (
        result["candidate_sha256"] == result["reference_sha256"]
    )
    result["status"] = (
        "BYTE_IDENTICAL"
        if result["parquet_bytes_equal"]
        else "TABLE_BITWISE_IDENTICAL_CONTAINER_BYTES_DIFFER"
    )
    return result
