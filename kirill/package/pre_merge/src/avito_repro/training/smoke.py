"""Bounded CPU training/reload check on a small raw-data subset, never a full run."""

from pathlib import Path
import argparse
import gc
import hashlib
import importlib.util
import json
import os
import resource
import sys
import time

from .runtime import (
    digest,
    install_checkpoint_provenance,
    materialize,
    random_state,
    restore_random_state,
    seed_all,
    write_json,
)
from .worker import (
    execute_source,
    future_features,
    refuse_active_claude_launchers,
    restore_future_model,
)

SEED = 20261109
COUNTS = {"train": 32, "val": 32, "test": 16}
BASE_STEPS, ADAPT_STEPS, BATCH = 4, 4, 4
CFG = dict(
    arch="unified",
    d=64,
    heads=8,
    layers=1,
    dropout=0.1,
    stats=True,
    head="dcn",
    attn_dropout=0.0,
    mlm=0.0,
    nce=0.0,
    span=0.0,
)


def check_root(root):
    """Restrict this opt-in diagnostic to its isolated Linux directory and two CPUs."""
    if sys.platform != "linux":
        raise RuntimeError("This opt-in training check runs on the Linux server only")
    if not root.is_relative_to("work/codex_research_20261109"):
        raise ValueError("Use the dedicated server_2 research directory")
    refuse_active_claude_launchers()
    from .resources import require_small_cpu_budget

    require_small_cpu_budget()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-2:])
    os.nice(19)


def read_rows(data, split):
    """Take a bounded real-data subset; retain whole feeds and their histories."""
    import pyarrow.parquet as pq

    selected, source_files = [], []
    scanned, support = 0, None
    for path in sorted((data / split / "impressions").glob("*.parquet"))[:2]:
        pf = pq.ParquetFile(path)
        schema = pf.schema_arrow
        used = False
        for batch in pf.iter_batches(batch_size=32, use_threads=False):
            for row in batch.to_pylist():
                scanned += 1
                if split == "val" and row["timestamp"] >= 1790106752:
                    continue
                used = True
                if len(selected) < COUNTS[split]:
                    selected.append(row)
                if split == "train" and any(
                    p == 0 and y > 0 for p, y in zip(row["pos"], row["target"])
                ):
                    support = row
                if len(selected) == COUNTS[split] and (
                    split != "train" or support is not None
                ):
                    break
            if len(selected) == COUNTS[split] and (
                split != "train" or support is not None
            ):
                break
            if scanned >= 512:
                break
        if used:
            source_files.append({"path": str(path), "sha256": digest(path)})
        if len(selected) == COUNTS[split] and (split != "train" or support is not None):
            break
    if len(selected) != COUNTS[split] or (split == "train" and support is None):
        raise ValueError(
            "Bounded sample lacks feeds or support for the original position-stat formula"
        )
    replaced = False
    if split == "train" and not any(
        any(p == 0 and y > 0 for p, y in zip(r["pos"], r["target"])) for r in selected
    ):
        selected[-1] = support
        replaced = True
    return (
        selected,
        schema,
        dict(
            source_files=source_files,
            rows_scanned=scanned,
            training_position_zero_support_replacement=replaced,
        ),
    )


def embedding_rows(data, split, indices, cache=None):
    """Read a few actual vectors; never assemble or repair the shared 10GB file."""
    import numpy as np

    path = data / split / "item_embeddings/data.memmap"
    meta = json.loads(path.with_name("data.meta").read_text())
    row_bytes = meta["shape"][1] * np.dtype(meta["dtype"]).itemsize
    expected, actual = (
        int(np.prod(meta["shape"])) * np.dtype(meta["dtype"]).itemsize,
        path.stat().st_size,
    )
    if (
        meta["order"] != "C"
        or np.any(indices < 0)
        or np.any(indices >= meta["shape"][0])
    ):
        raise ValueError("Unsupported embedding layout or index")
    if cache is not None:
        record = json.loads((cache / "result.json").read_text())["splits"][split]
        file = cache / (split + ".npz")
        if (
            record["meta"] != meta
            or record["source_file_bytes"] != expected
            or digest(file) != record["sha256"]
        ):
            raise ValueError("Unverified compact raw-vector extract")
        with np.load(file, allow_pickle=False) as q:
            if not np.array_equal(q["original_indices"], indices):
                raise ValueError("Raw-vector extract has different requested indices")
            values = q["vectors"].copy()
        if values.shape != (len(indices), meta["shape"][1]) or values.dtype != np.dtype(
            meta["dtype"]
        ):
            raise ValueError("Raw-vector extract has wrong shape or dtype")
        return values, dict(
            source="verified_small_extract_from_complete_raw_copy",
            extract_sha256=record["sha256"],
            source_file=record["source_file"],
            source_file_bytes=expected,
            shared_file_bytes=actual,
            shared_file_modified=False,
        )
    if expected == actual:
        emb = np.memmap(
            path, mode="r", dtype=meta["dtype"], shape=tuple(meta["shape"]), order="C"
        )
        return np.asarray(emb[indices]).copy(), dict(
            source="complete_memmap", expected_bytes=expected, actual_bytes=actual
        )
    parts = sorted(
        (data.parent / (split + "_item_embeddings_parts")).glob("data.memmap.part_*")
    )
    sizes = [p.stat().st_size for p in parts]
    if not parts or sum(sizes) != expected or any(n % row_bytes for n in sizes):
        raise ValueError("Incomplete embedding file and no complete aligned parts")
    if [p.name for p in parts] != [
        f"data.memmap.part_{i:02d}" for i in range(len(parts))
    ]:
        raise ValueError("Embedding parts are not a contiguous numbered sequence")
    offsets = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
    bytes_at = indices.astype(np.int64) * row_bytes
    assignment = np.searchsorted(offsets, bytes_at, side="right") - 1
    values = np.empty((len(indices), meta["shape"][1]), dtype=meta["dtype"])
    for i, part in enumerate(parts):
        mask = assignment == i
        if mask.any():
            emb = np.memmap(
                part,
                mode="r",
                dtype=meta["dtype"],
                shape=(sizes[i] // row_bytes, meta["shape"][1]),
            )
            values[mask] = emb[(bytes_at[mask] - offsets[i]) // row_bytes]
    overlap = indices < actual // row_bytes
    if overlap.any():
        prefix = np.memmap(
            path,
            mode="r",
            dtype=meta["dtype"],
            shape=(actual // row_bytes, meta["shape"][1]),
        )
        if not np.array_equal(values[overlap], prefix[indices[overlap]]):
            raise ValueError("Embedding parts disagree with the existing prefix")
    return values, dict(
        source="complete_parts_without_shared_file_repair",
        expected_bytes=expected,
        actual_bytes=actual,
        missing_bytes=expected - actual,
        overlap_vectors_verified=int(overlap.sum()),
        selected_vectors_in_missing_tail=int((~overlap).sum()),
        parts=[dict(name=p.name, bytes=n) for p, n in zip(parts, sizes)],
    )


def prepare(root, data, cache=None):
    """Compact raw vectors and run preprocessing without importing old weights."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    if (root / "smoke_protocol.json").exists():
        raise FileExistsError(
            "Small-run inputs already prepared; do not overwrite evidence"
        )
    sample, manifest = root / "sample_data", {}
    for split in COUNTS:
        rows, schema, meta = read_rows(data, split)
        indices = np.concatenate(
            [
                np.asarray(r[k], np.int64)
                for r in rows
                for k in ["item_id__embedding_idx", "history__item_id__embedding_idx"]
            ]
        )
        valid = np.unique(np.r_[0, indices[indices >= 0]])
        values, storage = embedding_rows(data, split, valid, cache=cache)
        mapping = {int(v): i for i, v in enumerate(valid)}
        old_keys = [(r["feed_id"], item) for r in rows for item in r["item_id"]]
        for row in rows:
            for key in ["item_id__embedding_idx", "history__item_id__embedding_idx"]:
                old = np.asarray(row[key], np.int64)
                row[key] = [mapping[int(v)] if v >= 0 else -1 for v in old]
                keep = old >= 0
                if not np.array_equal(
                    values[np.asarray(row[key])[keep]],
                    values[np.searchsorted(valid, old[keep])],
                ):
                    raise ValueError("Embedding compaction changed an input vector")
        out = sample / split
        (out / "impressions").mkdir(parents=True)
        (out / "item_embeddings").mkdir()
        pq.write_table(
            pa.Table.from_pylist(rows, schema=schema),
            out / "impressions/part-00000.parquet",
        )
        values.tofile(out / "item_embeddings/data.memmap")
        write_json(
            out / "item_embeddings/data.meta",
            dict(dtype=str(values.dtype), shape=list(values.shape), order="C"),
        )
        np.save(out / "original_embedding_indices.npy", valid)
        manifest[split] = dict(
            meta,
            feeds=len(rows),
            candidate_rows=len(old_keys),
            feed_ids=[r["feed_id"] for r in rows],
            embedding_storage=storage,
            embedding_rows_copied=len(valid),
            embedding_vectors_exact=True,
            missing_indices_preserved=int((indices < 0).sum()),
            test_labels_used=False if split == "test" else None,
        )
        del values
    protocol = dict(
        mode="BOUNDED_CPU_TRAINING_SMOKE",
        seed=SEED,
        counts=COUNTS,
        cfg=CFG,
        base_steps=BASE_STEPS,
        adaptation_steps=ADAPT_STEPS,
        batch=BATCH,
        full_run_allowed=False,
        quality_evaluation=False,
        cuda_validated=False,
        source_data=str(data),
        sample=manifest,
    )
    write_json(root / "smoke_protocol.json", protocol)
    work = root / "work"
    project = materialize(work, sample)
    os.chdir(project)
    sys.path.insert(0, str(project))
    execute_source(project / "pack.py", ["train,val,test", "2"])
    execute_source(project / "stats.py")
    execute_source(project / "stats_lag.py")
    future_features(project)
    paths = sorted(p for p in sample.rglob("*") if p.is_file())
    write_json(
        root / "sample_manifest.json",
        {
            "files": [
                {
                    "path": str(p.relative_to(root)),
                    "sha256": digest(p),
                    "bytes": p.stat().st_size,
                }
                for p in paths
            ]
        },
    )
    write_json(
        root / "prepare_complete.json",
        {
            "status": "COMPLETE",
            "source_models_loaded": 0,
            "copied_predictions": 0,
            "optimizer_steps": 0,
        },
    )


def load_module(project):
    """Load the copied original future-adapter implementation."""
    sys.path.insert(0, str(project))
    path = project / "research_claude/ft_fut2.py"
    spec = importlib.util.spec_from_file_location("smoke_future", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def tensors(module, split, ids, rng):
    """Collate one deterministic CPU batch through the original data contract."""
    import torch

    return {
        k: torch.from_numpy(v) for k, v in module.make_batch(split, ids, 0, rng).items()
    }


def state_hash(state):
    """Hash tensor values and names independently of checkpoint metadata."""
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def predict(model, split, module):
    """Predict without gradients and check independence from dummy test targets."""
    import numpy as np
    import torch

    model.eval()
    out = np.empty(int(split.c_off[-1]), np.float32)
    with torch.inference_mode():
        for a in range(0, len(split), 2):
            ids = np.arange(a, min(a + 2, len(split)))
            batch = tensors(module, split, ids, np.random.default_rng(0))
            scores = model(batch)
            changed = dict(batch, c_y=torch.ones_like(batch["c_y"]))
            if not torch.equal(scores, model(changed)):
                raise ValueError("Inference depends on dummy targets")
            for b, feed in enumerate(ids):
                out[split.c_off[feed] : split.c_off[feed + 1]] = scores[
                    b, : split.n_cand[feed]
                ].numpy()
    if not np.isfinite(out).all():
        raise ValueError("Non-finite predictions")
    return out


def save_predictions(folder, name, split, values):
    """Preserve candidate order and write scores with explicit official key dtypes."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    np.save(folder / (name + ".npy"), values)
    frame = pa.table(
        {
            "feed_id": pa.array(
                np.repeat(np.asarray(split.a["feed_id"]), split.n_cand), pa.int32()
            ),
            "item_id": pa.array(np.asarray(split.a["c_item"]), pa.int32()),
            "score": pa.array(values, pa.float32()),
        }
    )
    pq.write_table(frame, folder / (name + ".parquet"), compression="zstd")


def train(root, run, resume=False):
    """Perform only the fixed tiny CPU fit, or resume its saved midpoint."""
    import numpy as np
    import torch

    work, project = root / "work", root / "work/project"
    folder = work / "smoke_runs" / run
    folder.mkdir(parents=True, exist_ok=False)
    environment = seed_all(SEED)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    install_checkpoint_provenance(work, "small_cpu:" + run, SEED)
    module = load_module(project)
    numeric = __import__("train_nn_v10")
    va, te = module.Split("val", True), module.Split("test", True)
    raw_val = np.load(project / "research_claude/futX_val.npy")
    raw_test = np.load(project / "research_claude/futX_test.npy")
    xv, xt = module.prep(raw_val, raw_test)
    transform = dict(
        mean=np.nanmean(raw_val, 0),
        std=np.nanstd(raw_val, 0) + 1e-6,
        nan_columns=[
            i
            for i in range(raw_val.shape[1])
            if np.isnan(raw_val[:, i]).any() or np.isnan(raw_test[:, i]).any()
        ],
        clip=5.0,
    )
    module.G.update(
        val=(
            torch.from_numpy(xv[None]),
            torch.from_numpy(np.asarray(va.c_off, np.int64)),
        ),
        test=(torch.from_numpy(xt), torch.from_numpy(np.asarray(te.c_off, np.int64))),
        ver=torch.zeros(len(va), dtype=torch.int64),
        cur="val",
    )
    began = time.monotonic()
    if not resume:
        base = module.build_model(CFG)
        init_hash = state_hash(base.state_dict())
        tr = module.Split("train", True)
        opt = torch.optim.AdamW(base.parameters(), lr=3e-4, weight_decay=1e-4)
        rng = np.random.default_rng(SEED)
        curve = []
        base.train()
        for step in range(BASE_STEPS):
            ids = rng.choice(len(tr), BATCH, replace=False)
            batch = tensors(module, tr, ids, rng)
            opt.zero_grad(set_to_none=True)
            logits = base(batch) + base.bias(batch["c_pos"])
            loss = module.listwise_loss(
                logits, batch["c_y"], batch["c_mask"]
            ) + 0.1 * numeric.masked_bce(logits, batch["c_y"], batch["c_mask"])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite base loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
            opt.step()
            curve.append(float(loss.detach()))
        if state_hash(base.state_dict()) == init_hash:
            raise ValueError("Base weights were not trained")
        torch.save(
            {
                "state_dict": base.state_dict(),
                "args": CFG,
                "steps": BASE_STEPS,
                "initial_state_sha256": init_hash,
                "rng": random_state(),
            },
            folder / "parent.pt",
        )
        parent = torch.load(folder / "parent.pt", map_location="cpu")
        model = module.FutModel(module.build_model(CFG), xv.shape[1], 64)
        model.base.load_state_dict(parent["state_dict"], strict=True)
        before_base = state_hash(model.base.state_dict())
        before_head = state_hash(model.head.state_dict())
        opt = torch.optim.AdamW(
            [
                {"params": model.base.parameters(), "lr": 1e-5},
                {"params": model.head.parameters(), "lr": 1e-3},
            ],
            weight_decay=1e-4,
        )
        rng = np.random.default_rng(SEED + 1)
        start = 0
        adaptation_curve = []
    else:
        checkpoint = torch.load(work / "smoke_runs/a/adapt_mid.pt", map_location="cpu")
        model = module.FutModel(module.build_model(CFG), xv.shape[1], 64)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        opt = torch.optim.AdamW(
            [
                {"params": model.base.parameters(), "lr": 1e-5},
                {"params": model.head.parameters(), "lr": 1e-3},
            ],
            weight_decay=1e-4,
        )
        opt.load_state_dict(checkpoint["optimizer"])
        rng = np.random.default_rng(0)
        rng.bit_generator.state = checkpoint["batch_rng"]
        start = checkpoint["step"]
        before_base, before_head = checkpoint["base_before"], checkpoint["head_before"]
        curve, adaptation_curve = (
            checkpoint["base_curve"],
            checkpoint["adaptation_curve"],
        )
        restore_random_state(checkpoint["rng"])
    model.train()
    for step in range(start, ADAPT_STEPS):
        ids = rng.choice(len(va), BATCH, replace=False)
        batch = tensors(module, va, ids, rng)
        opt.zero_grad(set_to_none=True)
        loss = module.listwise_loss(model(batch), batch["c_y"], batch["c_mask"])
        if not torch.isfinite(loss):
            raise ValueError("Non-finite adaptation loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        adaptation_curve.append(float(loss.detach()))
        if time.monotonic() - began > 120:
            raise RuntimeError("Small CPU fit exceeded its 120s budget")
        if step + 1 == 2 and not resume:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "batch_rng": rng.bit_generator.state,
                    "rng": random_state(),
                    "step": step + 1,
                    "base_before": before_base,
                    "head_before": before_head,
                    "base_curve": curve.copy(),
                    "adaptation_curve": adaptation_curve.copy(),
                },
                folder / "adapt_mid.pt",
            )
    if (
        state_hash(model.base.state_dict()) == before_base
        or state_hash(model.head.state_dict()) == before_head
    ):
        raise ValueError("Future adapter did not update both base and head")
    payload = dict(
        state_dict=model.state_dict(),
        base_args=CFG,
        adaptation={"hidden": 64},
        future_transform=transform,
        step=ADAPT_STEPS,
        rng=random_state(),
        batch_rng=rng.bit_generator.state,
    )
    torch.save(payload, folder / "model.pt")
    module.G["cur"] = "test"
    score = predict(model, te, module)
    save_predictions(folder, "before_reload", te, score)
    report = dict(
        status="COMPLETE",
        run=run,
        resumed=resume,
        pid=os.getpid(),
        environment=environment,
        base_optimizer_steps_executed=0 if resume else BASE_STEPS,
        adapter_optimizer_steps_executed=ADAPT_STEPS - start,
        base_training_losses=curve,
        adaptation_training_losses=adaptation_curve,
        final_tensor_sha256=state_hash(model.state_dict()),
        seconds=time.monotonic() - began,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        GPU_used=False,
        full_data_run=False,
        old_models_loaded=False,
        quality_evaluated=False,
    )
    write_json(folder / "run.json", report)
    print(json.dumps(report), flush=True)


def infer(root, run):
    """Reload weights in a separate process without reading expected predictions."""
    import torch

    work = root / "work"
    folder = work / "smoke_runs" / run
    seed_all(
        SEED + 999
    )  # Reload must not depend on the training process's live RNG or model.
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    install_checkpoint_provenance(work, "small_cpu:reload", SEED + 999)
    ck = torch.load(folder / "model.pt", map_location="cpu")
    model, split, module = restore_future_model(work / "project", ck, device="cpu")
    values = predict(
        model, split, module
    )  # Expected predictions are not read in this process.
    save_predictions(folder, "after_reload", split, values)
    write_json(
        folder / "reload.json",
        {
            "pid": os.getpid(),
            "status": "COMPLETE",
            "training_process_model_reused": False,
            "expected_predictions_read": False,
            "model_sha256": digest(folder / "model.pt"),
        },
    )


def verify(root):
    """Compare independent fit, saved-weight inference and optimizer/RNG resume."""
    import numpy as np

    work = root / "work"
    results, tensors_equal = {}, []
    for run in ["a", "b", "resumed"]:
        folder = work / "smoke_runs" / run
        before, after = (
            np.load(folder / "before_reload.npy"),
            np.load(folder / "after_reload.npy"),
        )
        fit, reload = (
            json.loads((folder / "run.json").read_text()),
            json.loads((folder / "reload.json").read_text()),
        )
        exact = np.array_equal(before, after)
        same_file = digest(folder / "before_reload.parquet") == digest(
            folder / "after_reload.parquet"
        )
        if not exact or not same_file or fit["pid"] == reload["pid"]:
            raise ValueError("Saved-weight inference failed in " + run)
        results[run] = {
            "rows": len(after),
            "all_scores_exact": exact,
            "max_score_error": float(np.max(np.abs(before - after))),
            "parquet_byte_identical": same_file,
            "separate_process": True,
            "score_sha256": digest(folder / "after_reload.npy"),
            "model_sha256": digest(folder / "model.pt"),
            "final_tensor_sha256": fit["final_tensor_sha256"],
        }
        tensors_equal.append(fit["final_tensor_sha256"])
    if (
        len(set(tensors_equal)) != 1
        or len({r["score_sha256"] for r in results.values()}) != 1
    ):
        raise ValueError(
            "Independent fixed-seed retraining or RNG/optimizer resume differed"
        )
    report = dict(
        status="PASS",
        scope="SMALL_CPU_RAW_DATA_TRAINING_ONLY",
        runs=results,
        independent_retraining_exact=True,
        optimizer_and_rng_resume_exact=True,
        full_ensemble_or_CUDA_certified=False,
        production_quality_claim=False,
        optimizer_steps_total=BASE_STEPS * 2 + ADAPT_STEPS * 2 + ADAPT_STEPS - 2,
    )
    write_json(root / "result.json", report)
    print(json.dumps(report), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "command", choices=["prepare", "train", "resume", "infer", "verify"]
    )
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument(
        "--embedding-cache",
        type=Path,
        help="Verified small extract of raw vectors, never model weights",
    )
    ap.add_argument("--run", choices=["a", "b", "resumed"])
    args = ap.parse_args()
    root = args.root.resolve()
    check_root(root)
    if args.command == "prepare":
        if args.data is None:
            ap.error("--data is required for prepare")
        prepare(
            root,
            args.data.resolve(),
            args.embedding_cache.resolve() if args.embedding_cache else None,
        )
    else:
        protocol = json.loads((root / "smoke_protocol.json").read_text())
        if (
            protocol["counts"] != COUNTS
            or protocol["cfg"] != CFG
            or protocol["full_run_allowed"]
        ):
            raise ValueError("Unexpected or unbounded smoke protocol")
        if args.command in ["train", "resume"]:
            if args.run is None:
                ap.error("--run is required")
            train(root, args.run, args.command == "resume")
        elif args.command == "infer":
            infer(root, args.run)
        else:
            verify(root)
    gc.collect()


if __name__ == "__main__":
    main()
