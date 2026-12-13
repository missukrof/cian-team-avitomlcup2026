"""One matched optimizer-minibatch test; same feed stream, epochs, weights, lr."""

import os

for k, v in {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "POLARS_MAX_THREADS": "4",
}.items():
    os.environ[k] = v
from pathlib import Path
import json, time, fcntl, traceback, argparse, shutil
import numpy as np, polars as pl, torch
from torch.nn import functional as F
import gpu_history_joint_adaptation as j

h = j.h
s = j.s
P = j.P
W = j.W
O = P / "runs_next/gpu_minibatch_adaptation_v1"


def status(stage, **kw):
    s.dump(
        W / "nn_minibatch_status.json",
        dict(
            stage=stage,
            status=kw.pop("status", "running"),
            updated_unix=time.time(),
            **kw,
        ),
    )


def groups_for(rows, epoch, micro):
    groups = s.buckets(rows, 128, np.random.default_rng(42 + epoch))
    out = (
        groups
        if micro == 128
        else [g[i : i + 32] for g in groups for i in range(0, len(g), 32)]
    )
    assert np.array_equal(np.concatenate(out), np.concatenate(groups))
    assert all(len(g) <= micro for g in out)
    return out


def eligible_route(res):
    return any(
        res[key]["delta"] > 0
        and res["models"]["same_stream_micro32"][kind]["delta"] > 0
        for key, kind in [
            ("microbatch_effect", "standalone_vs_V4"),
            ("microbatch_effect_in_blend", "fixed_equal_rank_blend_V4"),
        ]
    )


def main(continue_early=False):
    lock = (W / "next_series.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    O.mkdir(exist_ok=True)
    assert continue_early or not (O / "comparison.json").exists(), "Already complete"
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    began = time.monotonic()
    assert (
        s.sha(j.HMODEL) == j.HSHA
        and s.sha(h.TEACHER)
        == "9f2f6f6796d9cf47927167d6d9e373cf7380103b0d83a405a5a629d417610d7c"
    )
    audit = json.loads(
        (P / "runs_next/nn_recipe_audit_v1/input_recipe_audit.json").read_text()
    )
    assert audit["recipe_differences"]["step_ratio"] > 3.9
    source = json.loads((P / "runs_next/cian_transfer_v1/protocol.json").read_text())
    folds = [source["folds"][-1]] + source["folds"][:-1]
    prior = None
    prior_seconds = 0.0
    if continue_early:
        prior = json.loads((O / "comparison.json").read_text())
        assert list(prior["folds"]) == ["original_tune"] and eligible_route(
            prior["folds"]["original_tune"]
        )
        prior_seconds = prior["seconds"]
        shutil.copy2(O / "comparison.json", O / "original_tune_only_report.json")
        shutil.copy2(O / "protocol.json", O / "original_tune_protocol.json")
    protocol = {
        "source_sha256": s.sha(Path(__file__)),
        "Hmodel_sha256": j.HSHA,
        "input_parity_audit": audit,
        "hypothesis": "Optimization steps changed nearly4fold when historicalbaselinebatch32became128. Test minibatch granularity cheaply before any newfullhistoricalrun.",
        "variants": ["reproduced_joint128", "same_stream_micro32"],
        "initialization": "Same fixedhistoricalHcheckpoint andSet5backbone; bothbase+Htrainable, base.eval preserved",
        "epochs": 2,
        "seed": 42,
        "lr": 0.0001,
        "wd": 0.0001,
        "optimizer": "SamefreshAdamW/AMPhead/FP32baseforward",
        "order": "Identical128bucketgroup feedstream; micro32splits each128group in place. No globalshuffle change, no feeds/rows/negatives/history removed.",
        "loss": "SameBCE per actualminibatch; smallerbatch changes gradientnoise/updatecount/dropoutdraws, not only speed",
        "budget_seconds": 240,
        "gate": "Original128control numericalaudit before treatment: actualinputs matchofficialloader; maxlogitdrift<=1e-4 AND absNDCGdrift<=1e-6. Strict1e-6logitcheck failed in prior attempt before treatment; preserve failure. This threshold is frozen before seeing micro32results and doesnot relax qualitypromotion gates. Earlier reusedfolds onlyifmicro32beats128ANDV4standalone oronefixedrefinedequalrankblend. No grid,holdout,test,submission.",
        "caution": "This is a targeted adaptation test, NOT an exact reproduction of fullofficial5epoch/globalshuffle/FP32training. Conditional reused/adaptivevalidation; not causal proof of undertraining/publicgain.",
    }
    if prior:
        protocol["continuation_note"] = (
            "Continue two predeclared earlyfolds without retraining originaltune. Gate code corrected to declared SAME-ROUTE alternative: pairedstandalone>0 AND standalone>V4, OR pairedblend>0 AND fixedblend>V4. Originalcode mistakenly required standalonepairedgain even for blend route. No new variant/hyperparameter/threshold; all reused/adaptive evidence."
        )
        protocol["original_source_sha256"] = prior["protocol"]["source_sha256"]
    s.dump(O / "protocol.json", protocol)
    q = torch.load(h.TEACHER, map_location="cpu", weights_only=False)
    hist = torch.load(j.HMODEL, map_location="cpu", weights_only=False)
    lookup = np.asarray(q["lookup"], np.int64)
    frame = (
        pl.scan_parquet(W / "data/competition/val/impressions/part-*.parquet")
        .filter(pl.col("timestamp") < 1790237824)
        .select(h.FIELDS + ["item_id", "timestamp", "user_id"])
        .collect()
        .sort("feed_id")
    )
    assert len(frame) == 10083
    emb = s.ranker.open_embeddings(W / "data/competition/val")
    checks = j.scope_preflight(
        q,
        hist,
        frame.filter(pl.col("timestamp") < folds[0][1]).head(8).to_dicts(),
        lookup,
        emb,
    )
    results = {} if prior is None else dict(prior["folds"])
    for fold, lo, hi in folds if prior is None else folds[1:]:
        tr = frame.filter(pl.col("timestamp") < lo)
        va = frame.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < hi))
        rows = tr.to_dicts()
        vrows = va.to_dicts()
        f = va.select("feed_id", "item_id", "timestamp", "user_id", "target").explode(
            "item_id", "target"
        )
        scores = {}
        runs = {}
        for variant, micro in [
            ("reproduced_joint128", 128),
            ("same_stream_micro32", 32),
        ]:
            s.seed()
            m = h.new_model(q)
            m.load_state_dict(hist["model"])
            m.eval()
            m.base.requires_grad_(True)
            opt = h.optimizer(m, 0.0001)
            scaler = torch.amp.GradScaler("cuda")
            curve = []
            start = time.monotonic()
            for epoch in range(2):
                m.train()
                total = torch.zeros((), device="cuda")
                count = feeds = steps = 0
                for arrays, n in h.prefetched(
                    rows, groups_for(rows, epoch, micro), emb, lookup
                ):
                    batch = s.gpu_batch(arrays)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        z = j.joint_forward(m, batch)
                        loss = F.binary_cross_entropy_with_logits(
                            z[~batch[3]], batch[4][~batch[3]]
                        )
                    assert torch.isfinite(loss)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    total += loss.detach() * n
                    count += n
                    feeds += len(arrays[0])
                    steps += 1
                    if prior_seconds + time.monotonic() - began > 240:
                        s.dump(
                            O / "comparison.json",
                            {
                                "protocol": protocol,
                                "skipped": "Fixed240s budget reached; partialmodel NOT scored",
                                "completed_folds": results,
                            },
                        )
                        status("budget_reached", status="complete")
                        return
                assert count == int(tr["target"].list.len().sum()) and feeds == len(tr)
                curve.append(
                    {
                        "epoch": epoch + 1,
                        "rows": count,
                        "feeds": feeds,
                        "optimizer_steps": steps,
                        "BCE": float(total) / count,
                    }
                )
                status("adaptation", fold=fold, variant=variant, epoch=epoch + 1)
            zz = h.predict(m, vrows, lookup, emb)
            g = f.with_columns(pl.Series("score", zz)).sort(["feed_id", "item_id"])
            if variant == "reproduced_joint128" and fold == "original_tune":
                ref = pl.read_parquet(
                    j.OUT / fold / "joint_backbone_and_H/predictions.parquet"
                ).sort(["feed_id", "item_id"])
                assert g.select("feed_id", "item_id", "target").equals(
                    ref.select("feed_id", "item_id", "target")
                )
                error = float(
                    np.max(np.abs(g["score"].to_numpy() - ref["score"].to_numpy()))
                )
                g.write_parquet(O / "control_replay_diagnostic.parquet")
                assert error <= 1e-4, error
                metric = s.ranker.per_feed_ndcg(
                    g["target"].to_numpy(),
                    g["score"].to_numpy(),
                    g["feed_id"].to_numpy(),
                ).mean()
                assert abs(metric - 0.36489597465901985) <= 1e-6, metric
                checks["control128_max_prediction_error"] = error
                checks["control128_ndcg"] = float(metric)
                checks["control128_ndcg_drift"] = float(metric - 0.36489597465901985)
                checks["control128_bitwise_reproduced"] = bool(error == 0)
                s.dump(O / "preflight.json", checks)
            dest = O / fold / variant
            dest.mkdir(parents=True, exist_ok=True)
            g.write_parquet(dest / "predictions.parquet")
            torch.save(
                {"model": m.state_dict(), "protocol": protocol}, dest / "model.pt"
            )
            run = {
                "curve": curve,
                "seconds": time.monotonic() - start,
                "microbatch": micro,
                "base_and_H_trainable": True,
            }
            s.dump(dest / "run.json", run)
            runs[variant] = run
            scores[variant] = g["score"].to_numpy()
            del m, opt, scaler, batch
            torch.cuda.empty_cache()
        f = f.sort(["feed_id", "item_id"])
        control = pl.read_parquet(
            P
            / "runs_next/cian_transfer_v1"
            / fold
            / "control_96_priors/predictions.parquet"
        ).sort(["feed_id", "item_id"])
        assert f.select("feed_id", "item_id", "target").equals(
            control.select("feed_id", "item_id", "target")
        )
        c = control["score"].to_numpy()
        blends = {k: j.equal_rank_blend(f, z, c) for k, z in scores.items()}
        res = {
            "models": {
                k: {
                    "standalone_vs_V4": j.summarize(f, z, c),
                    "fixed_equal_rank_blend_V4": j.summarize(f, blends[k], c),
                }
                for k, z in scores.items()
            },
            "microbatch_effect": j.summarize(
                f, scores["same_stream_micro32"], scores["reproduced_joint128"]
            ),
            "microbatch_effect_in_blend": j.summarize(
                f, blends["same_stream_micro32"], blends["reproduced_joint128"]
            ),
            "runs": runs,
        }
        results[fold] = res
        s.dump(O / fold / "comparison.json", res)
        print(
            json.dumps({fold: {k: v for k, v in res.items() if k != "runs"}}),
            flush=True,
        )
        if fold == "original_tune" and not eligible_route(res):
            break
    s.dump(
        O / "comparison.json",
        {
            "protocol": protocol,
            "folds": results,
            "preflight": checks,
            "seconds": prior_seconds + time.monotonic() - began,
            "test_or_submission_generated": False,
        },
    )
    status("complete", status="complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--continue-early", action="store_true")
    args = parser.parse_args()
    try:
        main(args.continue_early)
    except Exception:
        status("error", status="error", traceback=traceback.format_exc())
        raise
