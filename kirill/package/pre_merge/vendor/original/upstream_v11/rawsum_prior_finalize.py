"""Compose existing verified NN+V4 tree-with-prior at fixed V10 input-only alpha."""

import os

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"]:
    os.environ[k] = "4"
from pathlib import Path
import json, time, fcntl, hashlib, traceback
import numpy as np, polars as pl

P = Path("work/avito_jupyter_bundle")
W = P / "work"
O = P / "runs_next/rawsum_prior_finalize_v1"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2))
    t.replace(p)


def status(stage, **kw):
    dump(
        W / "rawsum_prior_finalize_status.json",
        dict(stage=stage, updated_unix=time.time(), **kw),
    )


def main():
    lock = (W / "next_series.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (O / "submission_rawsum_existing_prior.parquet").exists()
    start = time.monotonic()
    files = {
        "NN": (
            "runs_next/gpu_micro32_finalize_v1/test_components.parquet",
            "36d19b8018309bef41dc5bd8196798ff419ef7e5d79bfe53ec56f284634280a8",
        ),
        "V4": (
            "runs_next/prior_residual/submission_prior_residual.parquet",
            "520b862b0d172bd5dfee3ee5113b10def09ecf421ccbb25a1c66bd9687f08c51",
        ),
        "T": (
            "runs_next/full_data/control/submission_full_candidate.parquet",
            "d52b5de504f4665016e98207ef3d75ed1bc22061ccb1592e45be77028387cd88",
        ),
        "V10": (
            "runs_next/score_magnitude_finalize_v1/submission_score_magnitude.parquet",
            "766d8c6fc3f08e86fa5d8ae332d2271803a0674b40645b861ade3336a3169350",
        ),
    }
    for n, (f, digest) in files.items():
        assert sha(P / f) == digest, (n, sha(P / f))
    selection = json.loads((P / "work/rawsum_prior_transport_results.json").read_text())
    assert selection["all_three_primary_positive"]
    scale = json.loads(
        (P / "runs_next/score_magnitude_finalize_v1/protocol.json").read_text()
    )
    alpha = scale["fullval_alpha"]
    assert alpha == 2.0640996865098367
    source = {
        n: pl.read_parquet(P / f).sort(["feed_id", "item_id"])
        for n, (f, d) in files.items()
    }
    nn = source["NN"]
    keys = nn.select("feed_id", "item_id")
    assert all(keys.equals(v.select("feed_id", "item_id")) for v in source.values())
    sample = W / "data/competition/sample_submission.parquet"
    official = (
        pl.read_parquet(sample)
        .select("feed_id", "item_id")
        .sort(["feed_id", "item_id"])
    )
    assert keys.equals(official)
    assert keys.n_unique() == 2904806 and len(keys) == 2904806
    ids = nn["feed_id"].to_numpy()
    off = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(nn)]
    assert len(off) - 1 == 28595
    z = nn["nn_score"].to_numpy().astype(np.float64)
    v4 = source["V4"]["score"].to_numpy().astype(np.float64)
    centered = np.concatenate(
        [v4[a:b] - v4[a:b].mean() for a, b in zip(off[:-1], off[1:])]
    )
    score = (z + alpha * centered).astype(np.float32)
    assert np.isfinite(score).all()
    # Reproduce exact oldV10 construction, including its old float32 mean convention.
    t = source["T"].with_columns(pl.col("score").mean().over("feed_id").alias("mean"))
    base = (
        z + alpha * (t["score"].to_numpy().astype(np.float64) - t["mean"].to_numpy())
    ).astype(np.float32)
    assert np.array_equal(base, source["V10"]["score"].to_numpy()), (
        "V10 source components do not reproduce"
    )
    rng = np.random.default_rng(666)
    maximum = 0.0
    for i in rng.choice(len(off) - 1, 100, replace=False):
        a, b = off[i : i + 2]
        ix = rng.permutation(b - a)
        q = z[a:b] + alpha * (v4[a:b] - v4[a:b].mean())
        r = z[a:b][ix] + alpha * (v4[a:b][ix] - v4[a:b][ix].mean())
        maximum = max(maximum, float(np.max(np.abs(q[ix] - r))))
    assert maximum < 1e-10
    O.mkdir(parents=True, exist_ok=True)
    dest = O / "submission_rawsum_existing_prior.parquet"
    out = keys.with_columns(pl.Series("score", score))
    assert str(out.schema["score"]) == "Float32"
    out.write_parquet(dest)
    protocol = {
        "source_sha256": sha(Path(__file__)),
        "selection_sha256": sha(P / "work/rawsum_prior_transport_results.json"),
        "selection_deltas": {
            k: v["effect_vs_V10"]["delta"] for k, v in selection["folds"].items()
        },
        "formula": "SameimmutableV9/V10COMPLETE NN +alpha*feedcenter(COMPLETEV4teacher31plus12treeR). AlgebraequalsV10+alpha*centerR; T/R/NN eachONCE. Directcomponentdoublecentering avoids oldV10 Float32 intermediate rounding; no secondNN/extraT/weightgrid.",
        "alpha_fixed_existing_V10_fullval": alpha,
        "new_calibration": False,
        "new_training": False,
        "test_labels_read": False,
        "old_holdout_labels_read": False,
        "upload_authorized": False,
        "source_files": files,
        "fullvalNN_model_sha256": scale["fixed_fullval_NN_model_sha256"],
        "cautions": "All3windowsadaptive/reused; allCIinclude0 and originaldeltaweak. No public/privategainclaim. Priorwasnegativeinoldrankblendpublicroute; rawmarginroute differs.",
    }
    dump(O / "protocol.json", protocol)
    flips = sum(
        int(np.argmax(score[a:b]) != np.argmax(base[a:b]))
        for a, b in zip(off[:-1], off[1:])
    )
    validation = {
        "file": str(dest),
        "sha256": sha(dest),
        "size": dest.stat().st_size,
        "rows": len(out),
        "feeds": len(off) - 1,
        "schema": {k: str(v) for k, v in out.schema.items()},
        "exact_official_sample_keys": True,
        "unique_keys": True,
        "finite_no_NaN": True,
        "score_Float32": True,
        "source_SHAs_verified": True,
        "V10_components_reproduce_bitwise": True,
        "formula_candidate_permutation_max_error": maximum,
        "top1_changed_feeds_vs_V10": flips,
        "new_model_training": False,
        "uploaded": False,
        "separate_permission_required": True,
        "seconds": time.monotonic() - start,
    }
    dump(O / "submission_validation.json", validation)
    dump(O / "run.json", {"protocol": protocol, "validation": validation})
    status(
        "complete",
        status="complete",
        sha256=validation["sha256"],
        seconds=time.monotonic() - start,
    )
    print(json.dumps(validation), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        status("error", status="error", traceback=traceback.format_exc())
        raise
