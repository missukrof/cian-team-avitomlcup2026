"""Predeclared FP32 scoring of fixed fifth epoch; no fit or test predictions."""

import os

for k, v in {
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "4",
    "POLARS_MAX_THREADS": "4",
}.items():
    os.environ[k] = v
from pathlib import Path
import json, time, fcntl, traceback, hashlib
import numpy as np, polars as pl, torch
from scipy.stats import rankdata
import gpu_official_stream as s

P = s.P
W = s.W
OUT = s.OUT


def status(stage, **kw):
    s.dump(
        W / "gpu_official_audit_status.json",
        dict(stage=stage, updated_unix=time.time(), **kw),
    )


def summarize(f, score, control):
    a = s.ranker.per_feed_ndcg(f["target"].to_numpy(), score, f["feed_id"].to_numpy())
    b = s.ranker.per_feed_ndcg(f["target"].to_numpy(), control, f["feed_id"].to_numpy())
    feed = (
        f.group_by("feed_id", maintain_order=True)
        .agg(pl.col("user_id").first(), pl.col("timestamp").first())
        .sort("feed_id")
    )
    assert np.array_equal(
        feed["feed_id"].to_numpy(), f["feed_id"].unique(maintain_order=True).to_numpy()
    )
    uid = feed["user_id"].to_numpy()
    ids = np.where(uid > 0, uid, -1 - feed["feed_id"].to_numpy())
    _, inv = np.unique(ids, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=a - b)
    rng = np.random.default_rng(20261031)
    boot = []
    for _ in range(2000):
        ix = rng.integers(0, len(counts), len(counts))
        boot.append(sums[ix].sum() / counts[ix].sum())
    times = feed["timestamp"].to_numpy()
    cut = np.sort(times)[len(times) // 2]
    early = times < cut
    return {
        "ndcg": float(a.mean()),
        "V4_control_ndcg": float(b.mean()),
        "delta": float((a - b).mean()),
        "conditional_bootstrap95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "early_half_delta": float((a - b)[early].mean()),
        "late_half_delta": float((a - b)[~early].mean()),
        "resampling": "known users clustered;missing userID0 treated as separate feeds, actual hidden user dependence unknown. Conditional on reused/adaptive tune; no search-bias correction.",
    }


def equal_rank_blend(frame, score, control, refine=True):
    fid = frame["feed_id"].to_numpy()
    off = np.r_[0, np.flatnonzero(fid[1:] != fid[:-1]) + 1, len(fid)]
    out = np.empty(len(fid), np.float64)
    for a, b in zip(off[:-1], off[1:]):
        n = b - a
        r1 = rankdata(score[a:b], method="average")
        r2 = rankdata(control[a:b], method="average")
        primary = r1 + r2
        if refine:
            value = primary * (4 * n) + r2
            assert np.all(np.diff(primary[np.argsort(value)]) >= 0)
            assert np.array_equal(value.astype(np.float32).astype(np.float64), value)
        else:
            value = 0.5 * primary / max(n - 1, 1)
        out[a:b] = value
    return out


def main():
    status("waiting_training", status="waiting")
    driver = json.loads((W / "gpu_official_driver.json").read_text())
    assert driver["mode"] == "train"
    pid = driver["pid"]
    proc = Path("/proc") / str(pid)
    while proc.exists():
        try:
            stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            if stat[0] == "Z":
                break
            assert (
                int(stat[19]) == driver["start_ticks"]
                and (proc / "cwd").resolve() == P
                and b"gpu_official_stream.py" in (proc / "cmdline").read_bytes()
            ), "PID identity changed"
        except FileNotFoundError:
            break
        time.sleep(15)
    state = json.loads((W / "gpu_official_status.json").read_text())
    assert state["status"] == "complete" and (OUT / "run.json").exists(), (
        "training not successfully complete; no scoring"
    )
    lock = (W / "next_series.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUT / "comparison_fp32.json").exists():
        status("complete", status="complete")
        return
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    status("fp32_prediction", status="running")
    start = time.monotonic()
    q = torch.load(OUT / "model_epoch5.pt", map_location="cpu", weights_only=False)
    assert q["epoch"] == 5
    lookup = np.asarray(q["lookup"], np.int64)
    seen = q["protocol"]["category_values_fit_all_historical_train"]
    model = s.Ranker(len(seen)).cuda()
    model.load_state_dict(q["model"])
    model.eval()
    curve = [
        json.loads(x)
        for x in (OUT / "curve.jsonl").read_text().splitlines()
        if x.strip()
    ]
    assert len(curve) == 5 and all(
        r["train_feeds"] == 3151208 and r["train_rows"] == 246745836 for r in curve
    )
    raw = (
        pl.scan_parquet(W / "data/competition/val/impressions/part-*.parquet")
        .filter(
            (pl.col("timestamp") >= 1790106752) & (pl.col("timestamp") < 1790237824)
        )
        .select(s.FIELDS + ["item_id", "timestamp", "user_id"])
        .collect()
        .sort("feed_id")
    )
    rows = raw.to_dicts()
    groups = [np.arange(i, min(i + 128, len(rows))) for i in range(0, len(rows), 128)]
    emb = s.ranker.open_embeddings(W / "data/competition/val")
    pred = []
    with torch.inference_mode():
        for arrays, n in s.prefetched(rows, groups, emb, lookup):
            b = s.gpu_batch(arrays)
            a = s.forward(model, b)
            assert a.dtype == torch.float32
            pred.append(a[~b[3]].cpu().numpy())
    f = (
        raw.select("feed_id", "item_id", "target", "timestamp", "user_id")
        .explode("item_id", "target")
        .with_columns(pl.Series("score", np.concatenate(pred)))
        .sort(["feed_id", "item_id"])
    )
    assert len(f) == 278515 and np.isfinite(f["score"].to_numpy()).all()
    control = pl.read_parquet(
        P
        / "runs_next/cian_transfer_v1/original_tune/control_96_priors/predictions.parquet"
    ).sort(["feed_id", "item_id"])
    assert f.select("feed_id", "item_id", "target").equals(
        control.select("feed_id", "item_id", "target")
    )
    c = control["score"].to_numpy()
    score = f["score"].to_numpy()
    blend = equal_rank_blend(f, score, c)
    unrefined = equal_rank_blend(f, score, c, refine=False)
    f.with_columns(pl.Series("equal_rank_blend_score", blend)).write_parquet(
        OUT / "tune_predictions_fp32.parquet"
    )
    report = {
        "standalone": summarize(f, score, c),
        "fixed_equal_rank_blend_V4": summarize(f, blend, c),
        "unrefined_equal_rank_blend_V4_diagnostic": summarize(f, unrefined, c),
        "ensemble_tie_rule": "Equal primary average ranks; ties refined by V4rank. Non-tied primary ordering unchanged; exactFloat32 encoding. Correction declared before fifth-epoch/final quality.",
        "epoch": 5,
        "inference": "FP32 without autocast; training AMPFP16 remains unchanged. Avoid FP16 logit rounding/ties. Declared before any epoch quality was observed.",
        "source_sha256": s.sha(Path(__file__)),
        "model_sha256": s.sha(OUT / "model_epoch5.pt"),
        "all_five_epochs_verified_full_rows": True,
        "old_holdout_evaluated": False,
        "test_predictions_generated": False,
        "submission_generated": False,
        "seconds": time.monotonic() - start,
    }
    s.dump(OUT / "comparison_fp32.json", report)
    status("complete", status="complete", report=str(OUT / "comparison_fp32.json"))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        status("error", status="error", traceback=traceback.format_exc())
        raise
