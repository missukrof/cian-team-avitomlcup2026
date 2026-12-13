"""Fixed fullval micro32 refit and checked NN/V4 rank-blend candidate. No upload."""

import os

for k, v in {
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "4",
    "POLARS_MAX_THREADS": "4",
}.items():
    os.environ[k] = v
from pathlib import Path
import json, time, fcntl, traceback
import numpy as np, polars as pl, torch
from torch.nn import functional as F
import gpu_minibatch_adaptation as pilot

j = pilot.j
h = pilot.h
s = pilot.s
P = pilot.P
W = pilot.W
O = P / "runs_next/gpu_micro32_finalize_v1"
V4 = P / "runs_next/prior_residual/submission_prior_residual.parquet"
V4SHA = "520b862b0d172bd5dfee3ee5113b10def09ecf421ccbb25a1c66bd9687f08c51"


def status(stage, **kw):
    s.dump(
        W / "nn_micro32_finalize_status.json",
        dict(
            stage=stage,
            status=kw.pop("status", "running"),
            updated_unix=time.time(),
            **kw,
        ),
    )


def preflight(model, rows, lookup, emb):
    model.eval()
    b = s.gpu_batch(h.cpu_batch(rows, np.arange(len(rows)), emb, lookup)[0])
    order = torch.arange(b[0].shape[1] - 1, -1, -1, device="cuda")
    changed = list(b)
    for index in [0, 1, 3, 4]:
        changed[index] = b[index][:, order]
    with torch.inference_mode():
        z = h.forward(model, b)
        p = h.forward(model, changed)
        err = float((p[~changed[3]] - z[:, order][~changed[3]]).abs().max())
        assert err < 1e-4, err
        other = list(b)
        other[4] = torch.ones_like(b[4])
        assert torch.equal(h.forward(model, other), z), (
            "Dummy targets leaked into inference"
        )
    return {
        "actual_weight_candidate_permutation_max_error": err,
        "dummy_target_exact_invariance": True,
        "FP32_inference": z.dtype == torch.float32,
    }


def main():
    lock = (W / "next_series.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    O.mkdir(exist_ok=True)
    assert not any(
        (O / n).exists() for n in ["run.json", "model.pt", "checkpoint.pt"]
    ), "Existing result or partial refit; inspect exact process, do not restart"
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    began = time.monotonic()
    report = json.loads((pilot.O / "comparison.json").read_text())
    assert set(report["folds"]) == {"original_tune", "early_50_75", "early_75_100"}
    for f in report["folds"].values():
        assert (
            f["models"]["same_stream_micro32"]["fixed_equal_rank_blend_V4"]["delta"] > 0
            and f["microbatch_effect_in_blend"]["delta"] > 0
        )
    assert s.sha(j.HMODEL) == j.HSHA and s.sha(V4) == V4SHA
    protocol = {
        "source_sha256": s.sha(Path(__file__)),
        "selection_report_sha256": s.sha(pilot.O / "comparison.json"),
        "initial_H_sha256": j.HSHA,
        "initial_Set5_sha256": s.sha(h.TEACHER),
        "V4_sha256": V4SHA,
        "historical_NN_training": "FixedSet5 trained5fullpasses/all512shards/all246745836rows; H module then1fullhistoricalpass. Uses neither failedpositionexperiment nor failedsequencepretextmodel.",
        "refit": "All14423randomizedvalfeeds/1389971actualcandidaterows,2fixedepochs,micro32splitofsame128bucketstream,seed42/lr1e-4/wd1e-4. Base+Htrainable,base.eval behavior identical to validated recipe.",
        "holdout_contract": "Previouslyusedholdout nowtrainingONLY after fixedregimechoice; no holdout/validation score or checkpoint selection.",
        "ensemble": "Onefixed50/50sumofwithinfeedaverageranks of COMPLETE NN and COMPLETE V4; primaryties refinedbyV4rank via primary*(4*n)+V4rank. V4score contains historicalteacher+prioronce, NNcontainsSetbase+Honce. No arithmeticdouble residual add orweightgrid.",
        "caution": "Allselectionfolds reused/adaptive. ConditionalCI not search-corrected, public/private gain unknown; smalloriginaltune gain. Numericalcontrolthreshold and continuationgate implementation corrections are recorded in selectionreport lineage.",
        "training_budget_seconds": 300,
        "test_labels_read": False,
        "upload_authorized": False,
    }
    s.dump(O / "protocol.json", protocol)
    q = torch.load(h.TEACHER, map_location="cpu", weights_only=False)
    hist = torch.load(j.HMODEL, map_location="cpu", weights_only=False)
    lookup = np.asarray(q["lookup"], np.int64)
    s.seed()
    model = h.new_model(q)
    model.load_state_dict(hist["model"])
    model.base.requires_grad_(True)
    opt = h.optimizer(model, 0.0001)
    scaler = torch.amp.GradScaler("cuda")
    emb = s.ranker.open_embeddings(W / "data/competition/val")
    train = (
        pl.scan_parquet(W / "data/competition/val/impressions/part-*.parquet")
        .select(h.FIELDS + ["item_id", "timestamp", "user_id"])
        .collect()
        .sort("feed_id")
    )
    assert len(train) == 14423 and int(train["target"].list.len().sum()) == 1389971
    rows = train.to_dicts()
    curve = []
    start = time.monotonic()
    for epoch in range(2):
        model.train()
        loss_sum = torch.zeros((), device="cuda")
        count = feeds = steps = 0
        for arrays, n in h.prefetched(
            rows, pilot.groups_for(rows, epoch, 32), emb, lookup
        ):
            b = s.gpu_batch(arrays)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                z = j.joint_forward(model, b)
                loss = F.binary_cross_entropy_with_logits(z[~b[3]], b[4][~b[3]])
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach() * n
            count += n
            feeds += len(arrays[0])
            steps += 1
            assert time.monotonic() - start < 300, (
                "Fixed refit budget exceeded; no partial candidate"
            )
        assert count == 1389971 and feeds == 14423
        curve.append(
            {
                "epoch": epoch + 1,
                "train_rows": count,
                "train_feeds": feeds,
                "optimizer_steps": steps,
                "overall_training_BCE": float(loss_sum) / count,
                "seconds": time.monotonic() - start,
            }
        )
        torch.save(
            {"model": model.state_dict(), "protocol": protocol, "epoch": epoch + 1},
            O / "checkpoint.pt",
        )
        status("fullval_training", epoch=epoch + 1, rows=count, feeds=feeds)
    torch.save(
        {"model": model.state_dict(), "protocol": protocol, "epochs": 2}, O / "model.pt"
    )
    max_train = int(train["timestamp"].max())
    del rows, train, opt, scaler, b
    torch.cuda.empty_cache()
    model.eval()
    train_seconds = time.monotonic() - start
    cols = [x for x in h.FIELDS if x != "target"] + ["item_id", "timestamp"]
    raw = (
        pl.scan_parquet(W / "data/competition/test/impressions/part-*.parquet")
        .select(cols)
        .collect()
        .sort("feed_id")
    )
    assert len(raw) == 28595 and int(raw["item_id"].list.len().sum()) == 2904806
    assert max_train < int(raw["timestamp"].min())
    rows = raw.to_dicts()
    # Dummytargets only satisfy the existing collator; inference independence checked below.
    for r in rows:
        r["target"] = [0.0] * len(r["item_id"])
    emb = s.ranker.open_embeddings(W / "data/competition/test")
    checks = preflight(model, rows[:8], lookup, emb)
    status("test_prediction")
    score = h.predict(model, rows, lookup, emb)
    assert len(score) == 2904806 and np.isfinite(score).all()
    frame = (
        raw.select("feed_id", "item_id")
        .explode("item_id")
        .with_columns(pl.Series("nn_score", score))
        .sort(["feed_id", "item_id"])
    )
    baseline = pl.read_parquet(V4).sort(["feed_id", "item_id"])
    assert frame.select("feed_id", "item_id").equals(
        baseline.select("feed_id", "item_id")
    )
    c = baseline["score"].to_numpy()
    blend = j.equal_rank_blend(frame, frame["nn_score"].to_numpy(), c).astype(
        np.float32
    )
    assert np.isfinite(blend).all()
    components = frame.with_columns(pl.Series("V4_score", c), pl.Series("score", blend))
    components.write_parquet(O / "test_components.parquet")
    result = components.select("feed_id", "item_id", "score")
    sample = W / "data/competition/sample_submission.parquet"
    reference = sample if sample.exists() else V4
    s.ranker.validate_submission(result, reference)
    dest = O / "submission_nn_micro32_rankblend.parquet"
    result.write_parquet(dest)
    ids = result["feed_id"].to_numpy()
    off = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    flips = int(
        sum(
            np.argmax(blend[a:b]) != np.argmax(c[a:b])
            for a, b in zip(off[:-1], off[1:])
        )
    )
    validation = {
        "file": str(dest),
        "sha256": s.sha(dest),
        "rows": len(result),
        "feeds": len(off) - 1,
        "schema": {k: str(v) for k, v in result.schema.items()},
        "exact_reference_keys_unique_finite": True,
        "reference_file": str(reference),
        "actual_weight_checks": checks,
        "max_fullval_timestamp": max_train,
        "min_test_timestamp": int(raw["timestamp"].min()),
        "baseline_sha256": V4SHA,
        "fixed_rank_blend_of_two_complete_models": True,
        "top1_changed_feeds_vs_V4": flips,
        "test_labels_read": False,
        "uploaded": False,
        "upload_permission_required": True,
    }
    s.dump(O / "submission_validation.json", validation)
    s.dump(
        O / "run.json",
        {
            "protocol": protocol,
            "training_curve": curve,
            "training_seconds": train_seconds,
            "total_seconds": time.monotonic() - began,
            "submission_validation": validation,
            "holdout_evaluated": False,
        },
    )
    status("complete", status="complete", sha256=validation["sha256"])
    print(
        json.dumps(
            {"total_seconds": time.monotonic() - began, "validation": validation}
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        status("error", status="error", traceback=traceback.format_exc())
        raise
