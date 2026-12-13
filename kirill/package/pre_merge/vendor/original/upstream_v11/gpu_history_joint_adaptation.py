"""One matched H-only versus joint-backbone adaptation pilot, identical BCE."""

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
import gpu_history_attention as h
from gpu_official_final_audit import summarize, equal_rank_blend

s = h.s
P = h.P
W = h.W
OUT = P / "runs_next/gpu_history_joint_adaptation_v1"
HMODEL = h.OUT / "historical_model.pt"
HSHA = "3c9afd00ae45e845dc97e0a9feb7d08963d844a7785b737bc8a11378d556bd5c"


def status(stage, **kw):
    s.dump(
        W / "nn_joint_status.json", dict(stage=stage, updated_unix=time.time(), **kw)
    )


def joint_forward(m, b):
    features, category, users, padding = b[:4]
    history, hcategory, event, source, hpadding = b[5:]
    with torch.autocast("cuda", enabled=False):
        base = m.base(features.float(), category, users.float(), padding)
    position = m.position(torch.arange(history.shape[1], device=history.device))[
        None, :, :
    ].expand(len(history), -1, -1)
    meta = torch.cat(
        [m.category(hcategory), m.event(event), m.source(source), position], -1
    )
    item = m.item(features[:, :, 5:133])
    hist = m.item(history)
    query = F.normalize((item + m.qcat(m.category(category))).float(), dim=-1, eps=1e-3)
    key = F.normalize((hist + m.hmeta(meta)).float(), dim=-1, eps=1e-3)
    affinity = (8 * torch.bmm(query, key.transpose(1, 2))).masked_fill(
        hpadding[:, None, :], -1e4
    )
    value = m.value(torch.cat([hist, meta], -1))
    context = torch.bmm(torch.softmax(affinity, dim=-1), value)
    has = (~hpadding).any(1).float()[:, None]
    delta = (
        torch.tanh(
            m.head(torch.cat([context, query * context], -1)).squeeze(-1)
        ).float()
        * has
    )
    delta = delta.masked_fill(padding, 0)
    delta = delta - delta.sum(1, keepdim=True) / (~padding).sum(1, keepdim=True)
    delta = delta.masked_fill(padding, 0)
    return base + delta


def scope_preflight(q, hist, rows, lookup, emb):
    s.seed()
    m = h.new_model(q)
    m.load_state_dict(hist["model"])
    m.base.requires_grad_(True)
    m.eval()
    b = s.gpu_batch(h.cpu_batch(rows, np.arange(min(8, len(rows))), emb, lookup)[0])
    with torch.no_grad():
        original = h.forward(m, b)
        joint = joint_forward(m, b)
        error = float((original - joint).abs().max())
        assert error < 2e-5, error
    assert not m.base.training
    loss = F.binary_cross_entropy_with_logits(joint_forward(m, b)[~b[3]], b[4][~b[3]])
    loss.backward()
    norm = sum(
        float(p.grad.abs().sum()) for p in m.base.parameters() if p.grad is not None
    )
    assert norm > 0 and all(
        torch.isfinite(p.grad).all() for p in m.base.parameters() if p.grad is not None
    )
    del m, b
    torch.cuda.empty_cache()
    return {
        "copied_forward_max_error": error,
        "nonzero_finite_base_gradient": True,
        "base_eval_and_dropout_behavior_unchanged": True,
        "unit_optimizer_steps": 0,
    }


def main():
    lock = (W / "next_series.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "comparison.json").exists(), "already complete"
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    began = time.monotonic()
    assert (
        s.sha(HMODEL) == HSHA
        and s.sha(h.TEACHER)
        == "9f2f6f6796d9cf47927167d6d9e373cf7380103b0d83a405a5a629d417610d7c"
    )
    assert (
        s.sha(Path(h.__file__))
        == "8ceaedf0f9d6d68f565e4abf91b24dd1887cd428e9c45747dd8d31ba48f8ee83"
    )
    source = json.loads((P / "runs_next/cian_transfer_v1/protocol.json").read_text())
    folds = [source["folds"][-1]] + source["folds"][:-1]
    protocol = {
        "source_sha256": s.sha(Path(__file__)),
        "H_historical_model_sha256": HSHA,
        "hypothesis": "Measuredf4targetrelationshipshift; adaptbaseweights aswellasH, samehistoricalHcheckpoint/BCE/2epochs, no newinput/architecture",
        "variants": ["reproduced_BCE", "joint_backbone_and_H"],
        "architecture": "ExactlysameSet5+historicalsemanticHattention; controlH-only versusbase+Htrainable; base.eval preservedinboth toisolatescope/dropout, baseforwardFP32inboth",
        "epochs": 2,
        "seed": 42,
        "learning_rate": 0.0001,
        "weight_decay": 0.0001,
        "batch_size": 128,
        "optimizer": "SameAdamW andAMPFP16GradScaler aspreviousHpilot",
        "loss": "Identical allactualcandidateBCE, sameAdamWlr1e-4/wd1e-4/AMPHhead; baseFP32forward/backwardinjoint, evalbehavior preserved; no sampling orgrid",
        "folds": folds,
        "gate": "OriginalH-onlyBCEmustreproduceexisting.363429064735; originaljointmustbeatH-onlyBCE AND eitherV4standaloneorpredefinedequalrankV4blend toopenearlyfolds. No automaticpromotion/refit/test.",
        "caution": "Reused/adaptiveexploratoryvalidation; Base-onlySetNNadaptationwithoutHwastriedearlier; thisisnewfullHcheckpointandoneparameter-scopechange, not a generic claimofnovel fine-tuning. Oldholdoutexcluded; nopublic/privateforecast.",
        "test_or_submission_generated": False,
    }
    s.dump(OUT / "protocol.json", protocol)
    checks = {}
    q = torch.load(h.TEACHER, map_location="cpu", weights_only=False)
    hist = torch.load(HMODEL, map_location="cpu", weights_only=False)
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
    checks = scope_preflight(
        q,
        hist,
        frame.filter(pl.col("timestamp") < folds[0][1]).head(8).to_dicts(),
        lookup,
        emb,
    )
    s.dump(OUT / "scope_preflight.json", checks)
    results = {}
    for name, lo, hi in folds:
        tr = frame.filter(pl.col("timestamp") < lo)
        va = frame.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < hi))
        rows = tr.to_dicts()
        vrows = va.to_dicts()
        f = va.select("feed_id", "item_id", "timestamp", "user_id", "target").explode(
            "item_id", "target"
        )
        scores = {}
        curves = {}
        runs = {}
        for variant in ["reproduced_BCE", "joint_backbone_and_H"]:
            s.seed()
            m = h.new_model(q)
            m.load_state_dict(hist["model"])
            m.eval()
            m.base.requires_grad_(variant == "joint_backbone_and_H")
            opt = h.optimizer(m, 0.0001)
            scaler = torch.amp.GradScaler("cuda")
            curves[variant] = []
            start = time.monotonic()
            for epoch in range(2):
                m.train()
                weighted = torch.zeros((), device="cuda")
                count = feeds = 0
                for arrays, n in h.prefetched(
                    rows,
                    s.buckets(rows, 128, np.random.default_rng(42 + epoch)),
                    emb,
                    lookup,
                ):
                    b = s.gpu_batch(arrays)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        score = (
                            joint_forward(m, b)
                            if variant == "joint_backbone_and_H"
                            else h.forward(m, b)
                        )
                        loss = F.binary_cross_entropy_with_logits(
                            score[~b[3]], b[4][~b[3]]
                        )
                    assert torch.isfinite(loss)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    weight = n
                    weighted += loss.detach() * weight
                    count += n
                    feeds += len(arrays[0])
                assert count == int(tr["target"].list.len().sum()) and feeds == len(tr)
                curves[variant].append(
                    {
                        "epoch": epoch + 1,
                        "rows": count,
                        "feeds": feeds,
                        "objective_mean": float(weighted) / count,
                        "scaler_scale": scaler.get_scale(),
                    }
                )
                status(
                    "randomized_adaptation",
                    status="running",
                    fold=name,
                    variant=variant,
                    epoch=epoch + 1,
                    **s.memory(),
                )

            if variant == "reproduced_BCE":
                h.check_frozen(m, q)
            else:
                assert any(
                    not torch.equal(v.cpu(), q["model"][k])
                    for k, v in m.base.state_dict().items()
                ), "Base didnot update"
            z = h.predict(m, vrows, lookup, emb)
            g = f.with_columns(pl.Series("score", z)).sort(["feed_id", "item_id"])
            if variant == "reproduced_BCE" and name == "original_tune":
                reference = pl.read_parquet(
                    h.OUT / "original_tune/predictions.parquet"
                ).sort(["feed_id", "item_id"])
                assert g.select("feed_id", "item_id", "target").equals(
                    reference.select("feed_id", "item_id", "target")
                )
                error = float(
                    np.max(
                        np.abs(g["score"].to_numpy() - reference["score"].to_numpy())
                    )
                )
                assert error <= 1e-6, error
                a = s.ranker.per_feed_ndcg(
                    g["target"].to_numpy(),
                    g["score"].to_numpy(),
                    g["feed_id"].to_numpy(),
                ).mean()
                assert abs(a - 0.36342906473544034) < 1e-12, a
                checks["original_BCE_max_prediction_error"] = error
                s.dump(OUT / "scope_preflight.json", checks)
            dest = OUT / name / variant
            dest.mkdir(parents=True, exist_ok=True)
            g.write_parquet(dest / "predictions.parquet")
            torch.save(
                {"model": m.state_dict(), "protocol": protocol}, dest / "model.pt"
            )
            run = {
                "curve": curves[variant],
                "seconds": time.monotonic() - start,
                "backbone_bitwise_frozen": variant == "reproduced_BCE",
                "base_eval_behavior_same": True,
            }
            s.dump(dest / "run.json", run)
            runs[variant] = run
            scores[variant] = g["score"].to_numpy()
            del m, opt, scaler, b
            torch.cuda.empty_cache()
        f = f.sort(["feed_id", "item_id"])
        control = pl.read_parquet(
            P
            / "runs_next/cian_transfer_v1"
            / name
            / "control_96_priors/predictions.parquet"
        ).sort(["feed_id", "item_id"])
        assert f.select("feed_id", "item_id", "target").equals(
            control.select("feed_id", "item_id", "target")
        )
        c = control["score"].to_numpy()
        blend = {k: equal_rank_blend(f, z, c) for k, z in scores.items()}
        res = {
            "models": {
                k: {
                    "standalone_vs_V4": summarize(f, z, c),
                    "fixed_equal_rank_blend_V4": summarize(f, blend[k], c),
                }
                for k, z in scores.items()
            },
            "scope_effect": summarize(
                f, scores["joint_backbone_and_H"], scores["reproduced_BCE"]
            ),
            "scope_effect_in_fixed_blend": summarize(
                f, blend["joint_backbone_and_H"], blend["reproduced_BCE"]
            ),
            "runs": runs,
        }
        res["scope_effect"]["BCE_control_ndcg"] = res["scope_effect"].pop(
            "V4_control_ndcg"
        )
        res["scope_effect_in_fixed_blend"]["BCE_blend_control_ndcg"] = res[
            "scope_effect_in_fixed_blend"
        ].pop("V4_control_ndcg")
        results[name] = res
        s.dump(OUT / name / "comparison.json", res)
        print(
            json.dumps({name: {k: v for k, v in res.items() if k != "runs"}}),
            flush=True,
        )
        if name == "original_tune" and not (
            res["scope_effect"]["delta"] > 0
            and max(v["delta"] for v in res["models"]["joint_backbone_and_H"].values())
            > 0
        ):
            break
    s.dump(
        OUT / "comparison.json",
        {
            "protocol": protocol,
            "folds": results,
            "scope_preflight": checks,
            "seconds": time.monotonic() - began,
            "test_or_submission_generated": False,
        },
    )
    status("complete", status="complete")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        status("error", status="error", traceback=traceback.format_exc())
        raise
