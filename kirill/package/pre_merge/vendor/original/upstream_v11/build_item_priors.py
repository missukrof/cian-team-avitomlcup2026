"""Past-only item statistics from every historical impression, no row sampling."""

import os

for k, v in {
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "POLARS_MAX_THREADS": "4",
}.items():
    os.environ[k] = v
import argparse, json, pathlib, time, hashlib, fcntl, shutil, traceback

ROOT = pathlib.Path(__file__).resolve().parent
W = ROOT / "work"
OUT = ROOT / "runs_next/item_priors"
FIELDS = {
    "exposures": "int32",
    "positives": "int32",
    "recent_exposures": "int32",
    "recent_positives": "int32",
    "last_seen": "int32",
    "position_sum": "float64",
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def status(stage, **kw):
    dump(
        W / "item_prior_status.json", dict(stage=stage, updated_unix=time.time(), **kw)
    )


def aggregate(arrays, ids, y, pos, timestamps, recent_cut):
    import numpy as np

    known = ids > 0
    ids, y, pos, timestamps = ids[known], y[known], pos[known], timestamps[known]
    if not len(ids):
        return
    unique, inverse, count = np.unique(ids, return_inverse=True, return_counts=True)
    arrays["exposures"][unique] += count.astype(np.int32)
    arrays["positives"][unique] += np.bincount(inverse, weights=y).astype(np.int32)
    arrays["position_sum"][unique] += np.bincount(inverse, weights=pos)
    last = np.zeros(len(unique), np.int32)
    np.maximum.at(last, inverse, timestamps)
    arrays["last_seen"][unique] = np.maximum(arrays["last_seen"][unique], last)
    recent = timestamps >= recent_cut
    arrays["recent_exposures"][unique] += np.bincount(inverse, weights=recent).astype(
        np.int32
    )
    arrays["recent_positives"][unique] += np.bincount(
        inverse, weights=y * recent
    ).astype(np.int32)


def features(frame, arrays, meta):
    import numpy as np
    import polars as pl

    ids = frame["item_id"].to_numpy()
    n = len(arrays["exposures"])
    in_range = (ids > 0) & (ids < n)
    safe = np.clip(ids, 0, n - 1)
    v = {
        k: np.where(in_range, a[safe], 0).astype(np.float64) for k, a in arrays.items()
    }
    e, p = v["exposures"], v["positives"]
    re, rp = v["recent_exposures"], v["recent_positives"]
    cats = frame["category_id"].to_numpy().astype(int)
    ce = np.asarray(meta["category_exposures"])
    cp = np.asarray(meta["category_positives"])
    g = meta["positive_impressions"] / meta["rows"]
    prior = (cp[cats] + 100 * g) / (ce[cats] + 100)
    t = frame["timestamp"].to_numpy()
    assert int(t.min()) > meta["max_train_timestamp"], "Prior uses future interactions"
    data = {
        "prior_log_exposures": np.log1p(e),
        "prior_log_positives": np.log1p(p),
        "prior_smoothed_rate20": (p + 20 * prior) / (e + 20),
        "prior_smoothed_rate200": (p + 200 * prior) / (e + 200),
        "prior_log_recent_exposures": np.log1p(re),
        "prior_log_recent_positives": np.log1p(rp),
        "prior_recent_rate20": (rp + 20 * prior) / (re + 20),
        "prior_recent_exposure_fraction": re / np.maximum(e, 1),
        "prior_mean_observed_position": v["position_sum"] / np.maximum(e, 1),
        "prior_recency_at_cutoff_days": np.where(
            e > 0, (meta["max_train_timestamp"] - v["last_seen"]) / 86400, 0
        ),
        "prior_unseen": (e == 0).astype(float),
    }
    assert all(np.isfinite(value).all() for value in data.values())
    return frame.select("feed_id", "item_id").with_columns(
        [pl.Series(k, value.astype(np.float32)) for k, value in data.items()]
    )


def wait_for_previous():
    while True:
        d = json.loads((W / "full_finalize_driver.json").read_text())
        proc = pathlib.Path("/proc") / str(d["pid"]) / "cmdline"
        try:
            alive = b"finalize_full.py" in proc.read_bytes()
        except FileNotFoundError:
            alive = False
        if not alive:
            s = json.loads((W / "full_finalize_status.json").read_text())
            if s.get("status") != "complete":
                raise RuntimeError(
                    "Previous finalizer did not complete; refusing concurrent work"
                )
            return
        time.sleep(15)


def main(wait):
    lock = (W / "item_prior.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if wait:
        status("waiting_previous_series", status="waiting")
        wait_for_previous()
    serial = (W / "next_series.lock").open("a")
    fcntl.flock(serial, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import numpy as np
    import polars as pl
    import pyarrow.parquet as pq
    import pyarrow.compute as pc

    data = W / "data/competition"
    files = sorted((data / "train/impressions").glob("part-*.parquet"))
    assert len(files) == 512
    chosen = json.loads((ROOT / "runs_next/selection.json").read_text())["variant"]
    audit_path = ROOT / "runs_next/full_data" / chosen / "data_audit.json"
    audit = json.loads(audit_path.read_text())
    assert audit["shards"] == 512 and audit["smoke"] is False
    audit_hash = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    code_hash = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "complete.json").exists():
        old = json.loads((OUT / "complete.json").read_text())
        assert (
            old["source_audit_sha256"] == audit_hash and old["code_sha256"] == code_hash
        )
        status("complete", status="complete", manifest=str(OUT / "complete.json"))
        return
    max_item = 0
    footer_fallbacks = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.metadata.num_row_groups):
            cols = [
                pf.metadata.row_group(rg).column(i)
                for i in range(pf.metadata.num_columns)
            ]
            column = next(c for c in cols if c.path_in_schema.startswith("item_id."))
            stats = column.statistics
            if stats is None or not stats.has_min_max:
                footer_fallbacks += 1
                a = pc.list_flatten(
                    pf.read_row_group(rg, columns=["item_id"])["item_id"]
                )
                lo, hi = pc.min(a).as_py(), pc.max(a).as_py()
            else:
                lo, hi = stats.min, stats.max
            assert lo >= 0
            max_item = max(max_item, hi)
    bytes_needed = (max_item + 1) * sum(np.dtype(t).itemsize for t in FIELDS.values())
    limit = int(pathlib.Path("/sys/fs/cgroup/memory.max").read_text())
    assert bytes_needed < limit * 0.4, "Dense statistics exceed the reserved RAM budget"
    assert shutil.disk_usage(OUT).free > bytes_needed * 1.2
    arrays = {
        k: np.lib.format.open_memmap(
            OUT / (k + ".npy"), mode="w+", dtype=t, shape=(max_item + 1,)
        )
        for k, t in FIELDS.items()
    }
    for a in arrays.values():
        a[:] = 0
    last = max(pair[1] for pair in audit["per_shard_timestamp_ranges"])
    recent_cut = last - 7 * 86400
    ce = np.zeros(256, np.int64)
    cp = np.zeros(256, np.int64)
    rows = feeds = positive = unknown_items = 0
    started = time.time()
    for i, f in enumerate(files):
        tab = pq.read_table(
            f,
            columns=["item_id", "target", "pos", "timestamp", "category_id"],
            use_threads=False,
        )
        ids = pc.list_flatten(tab["item_id"]).to_numpy()
        y = pc.list_flatten(tab["target"]).to_numpy()
        pos = pc.list_flatten(tab["pos"]).to_numpy()
        cats = pc.list_flatten(tab["category_id"]).to_numpy()
        times = np.repeat(
            tab["timestamp"].to_numpy(), pc.list_value_length(tab["item_id"]).to_numpy()
        )
        assert len(ids) == len(y) == len(pos) == len(cats) == len(times)
        assert np.all((y == 0) | (y == 1))
        assert cats.min() >= 0 and cats.max() < 256
        aggregate(arrays, ids, y, pos, times, recent_cut)
        ce += np.bincount(cats, minlength=256)
        cp += np.bincount(cats, weights=y, minlength=256).astype(np.int64)
        rows += len(ids)
        feeds += len(tab)
        positive += int(y.sum())
        unknown_items += int((ids == 0).sum())
        status(
            "building_statistics",
            status="running",
            shards_done=i + 1,
            shards_total=512,
            rows=rows,
            seconds=time.time() - started,
        )
        if (i + 1) % 16 == 0:
            print(
                "item statistics",
                i + 1,
                512,
                rows,
                round(time.time() - started, 1),
                flush=True,
            )
    assert rows == audit["all_train_rows"] and feeds == audit["all_train_feeds"]
    for a in arrays.values():
        a.flush()
    meta = {
        "shards": 512,
        "rows": rows,
        "feeds": feeds,
        "positive_impressions": positive,
        "unknown_item_rows": unknown_items,
        "indexed_item_rows": rows - unknown_items,
        "max_train_timestamp": last,
        "recent_cut": recent_cut,
        "max_item_id": max_item,
        "category_exposures": ce.tolist(),
        "category_positives": cp.tolist(),
        "source_audit_sha256": audit_hash,
        "code_sha256": code_hash,
        "footer_fallbacks": footer_fallbacks,
        "statistics_bytes": bytes_needed,
        "label_source": "Binary positive impressions from historical train only; not counts of individual actions; no val/test labels",
        "zero_id_policy": "ID 0 is always unseen and is never aggregated into an item identity",
        "recency_definition": "Days from last observed impression to fixed historical cutoff; invariant to prediction timestamp",
        "caution": "Observed historical rates are affected by position and selection; not unbiased CTR estimates",
        "splits": {},
    }
    for split in ["val", "test"]:
        dest = OUT / split
        dest.mkdir(exist_ok=True)
        nrows = seen = clicked = 0
        feed_parts = []
        parts = sorted((W / "features/5d4894b458" / split).glob("part-*.parquet"))
        assert len(parts) == 64
        for f in parts:
            frame = pl.read_parquet(
                f, columns=["feed_id", "item_id", "timestamp", "category_id"]
            )
            new = features(frame, arrays, meta)
            new.write_parquet(dest / f.name, compression="zstd")
            nrows += len(frame)
            seen += int((new["prior_unseen"] == 0).sum())
            clicked += int((new["prior_log_positives"] > 0).sum())
            feed_parts.append(
                new.with_columns(frame["timestamp"])
                .group_by("feed_id")
                .agg(
                    pl.col("timestamp").first(),
                    pl.len().alias("rows"),
                    (pl.col("prior_unseen") == 0).sum().alias("seen"),
                    (pl.col("prior_log_positives") > 0).sum().alias("positive_prior"),
                )
            )
        meta["splits"][split] = {
            "parts": len(parts),
            "rows": nrows,
            "seen_fraction": seen / nrows,
            "historically_positive_fraction": clicked / nrows,
        }
        feed_coverage = pl.concat(feed_parts).sort(["timestamp", "feed_id"])
        feed_coverage.write_parquet(OUT / ("feed_coverage_" + split + ".parquet"))

        def summarize(part):
            return {
                "feeds": len(part),
                "rows": int(part["rows"].sum()),
                "row_seen_fraction": float(part["seen"].sum() / part["rows"].sum()),
                "mean_feed_seen_fraction": float((part["seen"] / part["rows"]).mean()),
                "mean_feed_positive_prior_fraction": float(
                    (part["positive_prior"] / part["rows"]).mean()
                ),
            }

        meta["splits"][split]["feed_weighted"] = summarize(feed_coverage)
        if split == "test":
            threshold = int(feed_coverage["timestamp"][int(0.3 * len(feed_coverage))])
            meta["splits"][split]["chronological_proxy"] = {
                "threshold": threshold,
                "note": "Approximate early30%/late70% based only on public timestamps; actual leaderboard membership is unknown",
                "early": summarize(
                    feed_coverage.filter(pl.col("timestamp") < threshold)
                ),
                "late": summarize(
                    feed_coverage.filter(pl.col("timestamp") >= threshold)
                ),
            }

    assert (
        meta["splits"]["val"]["rows"] == 1389971
        and meta["splits"]["test"]["rows"] == 2904806
    )
    meta["seconds"] = time.time() - started
    dump(OUT / "complete.json", meta)
    status(
        "complete",
        status="complete",
        manifest=str(OUT / "complete.json"),
        splits=meta["splits"],
    )
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    try:
        main(a.wait)
    except Exception:
        status("error", status="error", traceback=traceback.format_exc())
        raise
