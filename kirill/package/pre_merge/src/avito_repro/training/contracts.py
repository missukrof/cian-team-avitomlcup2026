"""Required stage artifacts and independently checked completion certificates."""

import json
from pathlib import Path
from .runtime import digest, write_json
from .bundle import fingerprint
from .inputs import validate_submission


def required_outputs(node, stages):
    kind, ident = node["kind"], node["id"]
    out = []
    if kind == "raw_manifest":
        out = ["raw_manifest.json"]
    elif ident == "pack":
        for split in ["train", "val", "test"]:
            out += [
                f"packed/{split}/{name}.npy"
                for name in [
                    "feed_id",
                    "timestamp",
                    "user_id",
                    "n_cand",
                    "n_hist",
                    "user_emb",
                    "c_emb",
                    "c_item",
                    "c_cat",
                    "c_f",
                    "h_emb",
                    "h_item",
                    "h_cat",
                    "h_et",
                    "h_src",
                ]
            ]
            out += [f"packed/{split}/meta.json"]
            if split != "test":
                out += [f"packed/{split}/c_{name}.npy" for name in ["y", "pos"]]
    elif ident == "stats":
        out = [f"packed/{s}/c_stats.npy" for s in ["train", "val", "test"]]
    elif ident == "stats_lag":
        out = ["packed/train/c_stats_lag.npy"]
    elif kind in ["configured_source", "future_adapter"]:
        root = "project/runs/" + node["config"]["run"]
        if ident.startswith("historical:") and "cycles" in node["config"]:
            out = [root + "/DONE"]
            for cycle in range(1, int(node["config"]["cycles"]) + 1):
                out += [
                    f"{root}/snapshots/c{cycle}/{name}"
                    for name in ["model.pt", "val_scores.npy", "test_scores.npy"]
                ]
            for other in stages:
                cfg = other.get("config", {})
                parent = cfg.get(
                    "src",
                    cfg.get("init", "").removeprefix("runs/").removesuffix("/model.pt"),
                )
                if parent.startswith(node["config"]["run"] + "/"):
                    out += ["project/runs/" + parent + "/model.pt"]
        else:
            out = [
                root + "/" + n
                for n in ["model.pt", "val_scores.npy", "test_scores.npy"]
            ]
        if kind == "future_adapter":
            out += [root + "/" + n for n in ["oof_train_early.pt", "oof_train_late.pt"]]
            out += [root + f"/val_scores_h{h}.npy" for h in [1, 3, 6, 12, 24, 48, 72]]
    elif kind == "calibration":
        for version in [3, 4, 5]:
            out += [
                f"project/research_fable/leak{version}_{n}"
                for n in [
                    "A.txt",
                    "B.txt",
                    "adj_val.npy",
                    "adj_test.npy",
                    "X_val.npy",
                    "hasfut_test.npy",
                ]
            ]
        out += [
            f"project/research_fable/f5_bucket_ext_{s}.npy" for s in ["val", "test"]
        ]
    elif kind == "future_features":
        out = [f"project/research_claude/futX_{s}.npy" for s in ["val", "test"]]
        out += [
            f"project/research_claude/futX_val_h{h}.npy"
            for h in [1, 3, 6, 12, 24, 48, 72]
        ]
    elif kind == "horizon_match":
        out = ["project/horizon_training.json"]
        for n in stages:
            if n["kind"] == "future_adapter":
                out += [
                    f"project/runs/hm_{n['config']['run']}/{s}_scores.npy"
                    for s in ["val", "test"]
                ]
    elif kind == "v11_tree":
        out = [
            "project/upstream_v11/fresh/" + n
            for n in [
                "teacher.txt",
                "residual.txt",
                "val_tree.parquet",
                "test_tree.parquet",
            ]
        ]
    elif kind == "v11_neural":
        out = [
            "project/upstream_v11/fresh/" + n
            for n in [
                "set_epoch5.pt",
                "history.pt",
                "final_nn.pt",
                "val_historical_nn.parquet",
                "test_nn.parquet",
            ]
        ]
    elif kind == "v11_combine":
        out = ["project/ext/codex_v11.parquet", "project/upstream_v11/fresh/scale.json"]
    elif kind == "weight_inference":
        out = [
            "project/weight_inference.json",
            "project/upstream_v11/fresh/inference_verified.json",
        ]
    elif kind == "assemble":
        out = [
            f"project/research_claude/subs/fresh_{node['target']}.{ext}"
            for ext in ["parquet", "json"]
        ]
    else:
        raise ValueError("No output contract: " + ident)
    return sorted(set(out))


def safe_path(work, relative):
    p = work / relative
    if Path(relative).is_absolute() or not p.resolve().is_relative_to(work.resolve()):
        raise ValueError("Artifact escapes run: " + str(relative))
    return p


def file_record(work, path):
    path = Path(path)
    row = {
        "path": str(path.relative_to(work)),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
    }
    if path.is_symlink():
        row["target"] = str(path.resolve().relative_to(work.resolve()))
    return row


def packed_keys(work, split):
    import numpy as np
    from .inputs import key_array

    root = work / "packed" / split
    feeds = np.load(root / "feed_id.npy", mmap_mode="r")
    counts = np.load(root / "n_cand.npy", mmap_mode="r")
    items = np.load(root / "c_item.npy", mmap_mode="r")
    keys = key_array(np.repeat(feeds, counts), items)
    import hashlib

    return {
        "rows": len(keys),
        "ordered_keys_sha256": hashlib.sha256(keys.astype("<i8").tobytes()).hexdigest(),
    }


def validate_outputs(work, node, stages):
    import numpy as np

    required = required_outputs(node, stages)
    details = []
    for relative in required:
        p = safe_path(work, relative)
        if not p.is_file() or p.stat().st_size == 0:
            raise ValueError("Missing/empty required output: " + relative)
        if p.suffix == ".json":
            json.loads(p.read_text())
        if p.suffix == ".pt":
            import torch

            ck = torch.load(p, map_location="cpu", weights_only=False)
            if ck.get("repro_training", {}).get("stage") != node["id"]:
                raise ValueError("Model provenance differs: " + relative)
            run_id = json.loads((work / "plan.json").read_text())["run_id"]
            if ck["repro_training"].get("run_id") != run_id:
                raise ValueError("Model belongs to another run: " + relative)
            state = ck.get("state_dict", ck.get("model"))
            if (
                not isinstance(state, dict)
                or not state
                or not all(
                    torch.is_tensor(t) and torch.isfinite(t).all()
                    for t in state.values()
                )
            ):
                raise ValueError("Invalid model state: " + relative)
            del ck, state
        if p.suffix == ".npy":
            arr = np.load(p, mmap_mode="r", allow_pickle=False)
            if arr.size == 0:
                raise ValueError("Empty array: " + relative)
            score = "scores" in p.name or "_adj_" in p.name
            if score:
                split = "test" if "test" in p.name else "val"
                keys = packed_keys(work, split)
                if (
                    arr.ndim != 1
                    or len(arr) != keys["rows"]
                    or not np.isfinite(arr).all()
                ):
                    raise ValueError("Prediction shape/values differ: " + relative)
                details.append({"path": relative, **keys})
        if p.suffix == ".txt":
            import lightgbm as lgb

            model = lgb.Booster(model_file=str(p))
            if model.num_trees() <= 0:
                raise ValueError("Empty tree model")
            if p.name in ["teacher.txt", "residual.txt"]:
                expected = 260 if p.name == "teacher.txt" else 12
                if model.num_trees() != expected:
                    raise ValueError("Unexpected V11 tree count")
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq

            frame = pq.read_table(p)
            if frame.num_rows == 0 or any(
                frame[c].null_count for c in frame.column_names
            ):
                raise ValueError("Invalid Parquet output: " + relative)
    if node["id"] == "pack":
        for split in ["train", "val", "test"]:
            root = work / "packed" / split
            nc = np.load(root / "n_cand.npy", mmap_mode="r")
            nh = np.load(root / "n_hist.npy", mmap_mode="r")
            if np.any(nc <= 0) or np.any(nh < 0) or len(nc) != len(nh):
                raise ValueError("Invalid packed feed lengths")
            for p in root.glob("*.npy"):
                a = np.load(p, mmap_mode="r")
                expected = (
                    int(nc.sum())
                    if p.name.startswith("c_")
                    else int(nh.sum())
                    if p.name.startswith("h_")
                    else len(nc)
                )
                if len(a) != expected:
                    raise ValueError("Packed row alignment differs: " + p.name)
    if node["kind"] in ["assemble", "v11_combine"]:
        plan = json.loads((work / "plan.json").read_text())
        target = next(p for p in required if p.endswith(".parquet"))
        validate_submission(work / target, Path(plan["data"]))
    if node["kind"] == "weight_inference":
        report = json.loads((work / "project/weight_inference.json").read_text())
        expected = {n["config"]["run"] for n in stages if n["id"].startswith("adapt:")}
        if {m["run"] for m in report["members"]} != expected or not all(
            m["all_values_exact"] for m in report["members"]
        ):
            raise ValueError("Incomplete weight inference evidence")
    return {"required": required, "predictions": details}


def certify(work, folder, node, plan):
    validation = validate_outputs(work, node, plan["stages"])
    records = [file_record(work, safe_path(work, p)) for p in validation["required"]]
    for name in [
        "environment.json",
        "precision_after.json",
        "node.json",
        "attempt.json",
    ]:
        path = folder / name
        if not path.is_file():
            raise ValueError("Missing stage evidence: " + name)
        records.append(file_record(work, path))
    for path in sorted((folder / "executed_sources").glob("*")):
        records.append(file_record(work, path))
    if (folder / "effective_config.json").is_file():
        records.append(file_record(work, folder / "effective_config.json"))
    # Include all stage-owned model artifacts, even when not used by a downstream node.
    if "config" in node:
        root = work / "project/runs" / node["config"]["run"]
        known = {r["path"] for r in records}
        for p in sorted(root.rglob("*")):
            if p.is_file() and str(p.relative_to(work)) not in known:
                records.append(file_record(work, p))
    proof = {
        "version": 2,
        "node": node,
        "run_id": plan["run_id"],
        "plan_sha256": digest(work / "plan.json"),
        "outputs": records,
        "validation": validation,
        "quality": {"status": "NOT_EVALUATED", "ndcg": None},
    }
    proof["fingerprint"] = fingerprint(proof)
    write_json(folder / "complete.json", proof)
    return proof


def verify_certificate(work, folder, node, plan):
    proof = json.loads((folder / "complete.json").read_text())
    if (
        proof.get("version") != 2
        or proof.get("node") != node
        or proof.get("run_id") != plan["run_id"]
        or proof.get("plan_sha256") != digest(work / "plan.json")
    ):
        raise ValueError("Stage certificate identity differs: " + node["id"])
    if fingerprint({k: v for k, v in proof.items() if k != "fingerprint"}) != proof.get(
        "fingerprint"
    ):
        raise ValueError("Stage certificate changed")
    needed = set(required_outputs(node, plan["stages"]))
    recorded = {r["path"] for r in proof["outputs"]}
    if not needed <= recorded:
        raise ValueError("Missing required artifact in certificate")
    for row in proof["outputs"]:
        p = safe_path(work, row["path"])
        if not p.is_file() or file_record(work, p) != row:
            raise ValueError("Certified output changed: " + row["path"])
    return proof
