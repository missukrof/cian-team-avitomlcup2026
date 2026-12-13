"""Build a mix from a manifest: val metrics, last-feed metrics and the submission file."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import blend, corrections, metric
from .packed import PackedSplit


def load_manifest(path):
    """Mix manifest -> (name, [(run, weight)], [(extra path, weight)], correction cfg, reference)."""
    m = json.loads(Path(path).read_text())
    members = [
        (run, float(line["weight"])) for line in m["lines"] for run in line["runs"]
    ]
    extras = [(e["path"], float(e["weight"])) for e in m.get("extra_test", [])]
    cfg = dict(m["correction"], z_eps=m.get("z_eps", 0.0))
    return m["name"], members, extras, cfg, m.get("reference", {})


def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def val_scores(layout, members, cfg, workers=1):
    """Val scores of the mix without and with the future correction, plus correction info."""
    va = PackedSplit(layout.packed, "val")
    rank, z, _ = blend.weighted_rank_and_z(va, layout.runs, members, workers=workers)
    in_hist, in_cand, _ = blend.future_flags(va)
    base = blend.mix_scores(rank, z, (in_hist, in_cand), cfg.get("z_eps", 0.0))
    y = np.asarray(va["c_y"]).astype(np.float64)
    corr, info = corrections.build(cfg, layout, y, with_test=False)
    return va, base, base + corr["val"], info


def evaluate(layout, members, cfg, workers=1):
    """Val summaries of a mix: all feeds and last feeds of users, before and after correction."""
    va, base, corrected, info = val_scores(layout, members, cfg, workers)
    nd0 = metric.ndcg_per_feed(va, base)
    nd1 = metric.ndcg_per_feed(va, corrected)
    return {
        "val_base": metric.summary(va, nd0),
        "val_corr": metric.summary(va, nd1),
        "last_feeds_base": metric.last_feed_summary(va, nd0),
        "last_feeds_corr": metric.last_feed_summary(va, nd1),
        **info,
    }, {"base": base, "corr": corrected}


def build(layout, manifest_path, out_dir, workers=1, save_val=False):
    """Evaluate the mix on val and write <out_dir>/<name>.parquet and <name>.json.

    Existing files are never overwritten. Returns the report that is also written as json.
    """
    name, members, extras, cfg, reference = load_manifest(manifest_path)
    out_dir = Path(out_dir)
    sub_path = out_dir / f"{name}.parquet"
    report_path = out_dir / f"{name}.json"
    for p in (sub_path, report_path):
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite {p}")
    out_dir.mkdir(parents=True, exist_ok=True)

    va = PackedSplit(layout.packed, "val")
    te = PackedSplit(layout.packed, "test")
    y = np.asarray(va["c_y"]).astype(np.float64)
    corr, info = corrections.build(cfg, layout, y, with_test=True)
    z_eps = cfg.get("z_eps", 0.0)

    rank, z, _ = blend.weighted_rank_and_z(va, layout.runs, members, workers=workers)
    in_hist, in_cand, _ = blend.future_flags(va)
    base = blend.mix_scores(rank, z, (in_hist, in_cand), z_eps)
    nd0 = metric.ndcg_per_feed(va, base)
    nd1 = metric.ndcg_per_feed(va, base + corr["val"])

    extra_paths = [(layout.extra_root / p, w) for p, w in extras]
    rank, z, wsum = blend.weighted_rank_and_z(
        te, layout.runs, members, extra_paths, workers
    )
    in_hist, in_cand, n_future = blend.future_flags(te)
    test = blend.mix_scores(rank, z, (in_hist, in_cand), z_eps)
    final = blend.integer_ranks(test + corr["test"], te.c_off)
    if not np.isfinite(final).all():
        raise ValueError("Non-finite final scores")

    feed = te.candidate_feed_ids()
    item = np.asarray(te["c_item"])
    keys = np.sort(np.asarray(feed, np.int64) << 32 | np.asarray(item, np.int64))
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Duplicate (feed_id, item_id) keys")
    if layout.sample_submission is not None:
        sample = pq.read_table(layout.sample_submission, columns=["feed_id", "item_id"])
        expected = np.sort(
            sample["feed_id"].to_numpy().astype(np.int64) << 32
            | sample["item_id"].to_numpy().astype(np.int64)
        )
        if not np.array_equal(keys, expected):
            raise ValueError("Keys differ from the sample submission")

    table = pa.table(
        {
            "feed_id": pa.array(feed, pa.int32()),
            "item_id": pa.array(item, pa.int32()),
            "score": pa.array(final.astype(np.float32), pa.float32()),
        }
    )
    pq.write_table(table, sub_path, compression="zstd")
    if save_val:
        np.save(out_dir / f"{name}_val_base.npy", base.astype(np.float32))
        np.save(
            out_dir / f"{name}_val_corr.npy", (base + corr["val"]).astype(np.float32)
        )

    report = {
        "name": name,
        "runs": members,
        "extra": extras,
        "cfg": cfg,
        "weight_sum_with_extra": wsum,
        "val_base": metric.summary(va, nd0),
        "val_corr": metric.summary(va, nd1),
        "last_feeds_base": metric.last_feed_summary(va, nd0),
        "last_feeds_corr": metric.last_feed_summary(va, nd1),
        **info,
        "future_feeds": n_future,
        "future_hist_cands": int(in_hist.sum()),
        "future_cand_repeats": int(in_cand.sum()),
        "rows": len(keys),
        "submission_md5": md5(sub_path),
    }
    report["matches_reference"] = compare_with_reference(report, reference)
    report_path.write_text(json.dumps(report, indent=1) + "\n")
    return report


def compare_with_reference(report, reference):
    """Which reference numbers of the manifest the new build reproduces."""
    out = {}
    for key in ("val_base", "val_corr"):
        if key in reference:
            out[key] = report[key] == reference[key]
    if "last_feeds_corr" in reference:
        out["last_feeds_corr"] = (
            report["last_feeds_corr"] == reference["last_feeds_corr"]
        )
    if "submission_md5" in reference and "submission_md5" in report:
        out["submission_md5"] = report["submission_md5"] == reference["submission_md5"]
    return out
