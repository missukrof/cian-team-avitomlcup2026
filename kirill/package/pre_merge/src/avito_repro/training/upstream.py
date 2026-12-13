"""Train the V11 branch from raw data; no archived models or scores are inputs.

The new run uses fixed iteration counts. Historical diagnostics, source-SHA
guards and exploratory model selection are not executed by this module.
"""

from pathlib import Path
import gc
import json
import sys

from .runtime import seed_all, write_json
from .bundle import recipe as frozen_recipe


def setup(work):
    """Resolve isolated paths and expose only the copied V11 source modules."""
    root = work / "project/upstream_v11"
    sys.path.insert(0, str(root))
    data = Path(json.loads((work / "plan.json").read_text())["data"])
    out = root / "fresh"
    out.mkdir(exist_ok=True)
    return root, data, out


def feature_frame(rows, emb, ranker):
    """Create candidate-aligned tree features in the original feature order."""
    import numpy as np
    import polars as pl

    parts = [ranker.feed_features(row, emb) for row in rows]
    return pl.DataFrame({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})


def v11_tree(work):
    """Train 260 historical trees, rebuild past-only priors and fit 12 residual trees."""
    import lightgbm as lgb
    import numpy as np
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    import polars as pl

    root, data, out = setup(work)
    import ranker
    import build_item_priors as priors

    recipe = frozen_recipe(
        work, "vendor/original/upstream_v11/teacher_training_run.json"
    )
    residual_recipe = frozen_recipe(
        work, "vendor/original/upstream_v11/prior_residual_training_run.json"
    )
    files = sorted((data / "train/impressions").glob("*.parquet"))
    if len(files) != 512:
        raise ValueError("All 512 historical shards are required")
    emb = ranker.open_embeddings(data / "train")
    features, params = recipe["features"], recipe["params"]
    counts, groups, ys, positions = [], [], [], []
    for f in files:
        t = pq.read_table(f, columns=["target", "pos"])
        y = pc.list_flatten(t["target"]).to_numpy().astype(np.uint8)
        counts.append(len(y))
        ys.append(y)
        positions.append(pc.list_flatten(t["pos"]).to_numpy().astype(np.int32))
        groups.append(pc.list_value_length(t["target"]).to_numpy().astype(np.int32))
    labels, pos, group = (
        np.concatenate(ys),
        np.concatenate(positions),
        np.concatenate(groups),
    )
    del ys, positions, groups
    if len(labels) != 246745836 or len(group) != 3151208:
        raise ValueError("Historical training counts differ")

    class RawSequence(lgb.Sequence):
        batch_size = 65536
        active, matrix = None, None

        def __init__(self, path, length):
            self.path, self.length = path, length

        def __len__(self):
            return self.length

        def __getitem__(self, index):
            if RawSequence.active != self.path:
                RawSequence.matrix = None
                gc.collect()
                blocks = []
                for batch in pq.ParquetFile(self.path).iter_batches(
                    batch_size=128, use_threads=False
                ):
                    frame = feature_frame(batch.to_pylist(), emb, ranker)
                    blocks.append(
                        np.ascontiguousarray(
                            frame.select(features).to_numpy(), dtype=np.float32
                        )
                    )
                RawSequence.matrix = np.concatenate(blocks)
                RawSequence.active = self.path
                if len(RawSequence.matrix) != self.length:
                    raise ValueError("Raw feature row mismatch")
                print("features", self.path.name, self.length, flush=True)
            return RawSequence.matrix[index]

    ds = lgb.Dataset(
        [RawSequence(p, n) for p, n in zip(files, counts)],
        label=labels,
        position=pos,
        group=group,
        feature_name=features,
        categorical_feature=["category_id"],
        params=params,
        free_raw_data=True,
    )
    # New fixed training, no early stopping or reading a cached full_train.bin.
    teacher = lgb.train(params, ds, num_boost_round=260)
    teacher.save_model(str(out / "teacher.txt"))
    teacher = lgb.Booster(model_file=str(out / "teacher.txt"))
    del ds, labels, pos, group
    RawSequence.matrix = None
    gc.collect()
    # Past-only priors, reconstructed from ALL historical labels.
    max_item = 0
    for f in files:
        a = pc.list_flatten(pq.read_table(f, columns=["item_id"])["item_id"])
        max_item = max(max_item, pc.max(a).as_py())
    stats_dir = out / "priors"
    stats_dir.mkdir()
    arrays = {
        k: np.lib.format.open_memmap(
            stats_dir / (k + ".npy"), mode="w+", dtype=dtype, shape=(max_item + 1,)
        )
        for k, dtype in priors.FIELDS.items()
    }
    for array in arrays.values():
        array[:] = 0
    last = max(
        pc.max(pq.read_table(f, columns=["timestamp"])["timestamp"]).as_py()
        for f in files
    )
    ce, cp = np.zeros(256, np.int64), np.zeros(256, np.int64)
    total, positive = 0, 0
    for f in files:
        t = pq.read_table(
            f, columns=["item_id", "target", "pos", "timestamp", "category_id"]
        )
        ids = pc.list_flatten(t["item_id"]).to_numpy()
        y = pc.list_flatten(t["target"]).to_numpy()
        positions = pc.list_flatten(t["pos"]).to_numpy()
        cats = pc.list_flatten(t["category_id"]).to_numpy()
        times = np.repeat(
            t["timestamp"].to_numpy(), pc.list_value_length(t["item_id"]).to_numpy()
        )
        priors.aggregate(arrays, ids, y, positions, times, last - 7 * 86400)
        ce += np.bincount(cats, minlength=256)
        cp += np.bincount(cats, weights=y, minlength=256).astype(np.int64)
        total += len(y)
        positive += int(y.sum())
    for array in arrays.values():
        array.flush()
    meta = dict(
        category_exposures=ce.tolist(),
        category_positives=cp.tolist(),
        rows=total,
        positive_impressions=positive,
        max_train_timestamp=last,
    )
    write_json(stats_dir / "metadata.json", meta)
    for split in ["val", "test"]:
        parts = []
        embeddings = ranker.open_embeddings(data / split)
        for path in sorted((data / split / "impressions").glob("*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=128, use_threads=False
            ):
                parts.append(feature_frame(batch.to_pylist(), embeddings, ranker))
        frame = pl.concat(parts).sort(["feed_id", "item_id"])
        del parts
        x = np.ascontiguousarray(frame.select(features).to_numpy(), dtype=np.float32)
        historical_raw = teacher.predict(x, num_threads=4)
        historical = historical_raw.astype(np.float32)
        prior = priors.features(frame, arrays, meta)
        extra = [n for n in prior.columns if n not in ["feed_id", "item_id"]]
        frame = frame.with_columns(prior.select(extra).get_columns())
        if split == "val":
            rds = lgb.Dataset(
                np.ascontiguousarray(
                    frame.select(residual_recipe["features"]).to_numpy(),
                    dtype=np.float32,
                ),
                label=frame["target"].to_numpy(),
                group=frame.group_by("feed_id", maintain_order=True)
                .len()["len"]
                .to_numpy(),
                init_score=historical_raw,
                feature_name=residual_recipe["features"],
                categorical_feature=["category_id"],
                params=residual_recipe["params"],
            )
            residual = lgb.train(residual_recipe["params"], rds, num_boost_round=12)
            residual.save_model(str(out / "residual.txt"))
            residual = lgb.Booster(model_file=str(out / "residual.txt"))
        delta = residual.predict(
            np.ascontiguousarray(
                frame.select(residual_recipe["features"]).to_numpy(), dtype=np.float32
            ),
            num_threads=4,
        )
        result = frame.select("feed_id", "item_id").with_columns(
            pl.Series("teacher", historical),
            pl.Series("v4", (historical_raw + delta).astype(np.float32)),
        )
        result.write_parquet(out / (split + "_tree.parquet"))
        del frame, x
        gc.collect()


def v11_neural(work):
    """Train Set5, frozen-base history1 and two full-val adaptation epochs."""
    import numpy as np
    import polars as pl
    import torch
    from torch.nn import functional as F

    root, data, out = setup(work)
    import gpu_official_stream as s
    import gpu_history_attention as h
    import gpu_history_joint_adaptation as j

    files = sorted((data / "train/impressions").glob("*.parquet"))
    lookup, seen = s.vocab(files)
    seed_all(42)
    model = s.Ranker(len(seen)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda")
    emb = s.ranker.open_embeddings(data / "train")
    for epoch in range(5):
        feeds = count = 0
        for shard in np.random.default_rng(42 + epoch).permutation(len(files)):
            rows = pl.read_parquet(files[shard], columns=s.FIELDS).to_dicts()
            groups = s.buckets(
                rows, 128, np.random.default_rng(420000 + epoch * 512 + shard)
            )
            for arrays, n in s.prefetched(rows, groups, emb, lookup):
                b = s.gpu_batch(arrays)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = s.objective(model, b)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite historical Set loss")
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                count += n
                feeds += len(arrays[0])
            print("set", epoch + 1, int(shard), count, flush=True)
        if count != 246745836 or feeds != 3151208:
            raise ValueError("Incomplete Set epoch")
        torch.save(
            {
                "model": model.state_dict(),
                "lookup": lookup.tolist(),
                "epoch": epoch + 1,
            },
            out / f"set_epoch{epoch + 1}.pt",
        )
    q = {
        "model": {k: v.cpu().clone() for k, v in model.state_dict().items()},
        "lookup": lookup.tolist(),
        "protocol": {"category_values_fit_all_historical_train": seen},
    }
    del model, opt, scaler
    seed_all(42)
    model = h.new_model(q)
    opt, scaler = h.optimizer(model, 0.001), torch.amp.GradScaler("cuda")
    count = feeds = 0
    for shard in np.random.default_rng(42).permutation(len(files)):
        rows = pl.read_parquet(files[shard], columns=h.FIELDS).to_dicts()
        for arrays, n in h.prefetched(
            rows,
            s.buckets(rows, 128, np.random.default_rng(420000 + shard)),
            emb,
            lookup,
        ):
            b = s.gpu_batch(arrays)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = h.loss(model, b)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite history loss")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            count += n
            feeds += len(arrays[0])
        print("history", int(shard), count, flush=True)
    if count != 246745836 or feeds != 3151208:
        raise ValueError("Incomplete history epoch")
    h.check_frozen(model, q)
    torch.save(
        {"model": model.state_dict(), "lookup": lookup.tolist()}, out / "history.pt"
    )
    raw = pl.scan_parquet(data / "val/impressions/*.parquet").collect().sort("feed_id")
    rows = raw.to_dicts()
    emb = s.ranker.open_embeddings(data / "val")
    hist = h.predict(model, rows, lookup, emb)
    raw.select("feed_id", "item_id").explode("item_id").with_columns(
        pl.Series("historical_nn", hist)
    ).sort(["feed_id", "item_id"]).write_parquet(out / "val_historical_nn.parquet")
    # All randomized labels are now training data, after the recipe was fixed.
    seed_all(42)
    model.base.requires_grad_(True)
    opt, scaler = h.optimizer(model, 0.0001), torch.amp.GradScaler("cuda")
    for epoch in range(2):
        model.train()  # HistoryCorrection keeps base.eval while gradients remain enabled.
        groups = [
            g[i : i + 32]
            for g in s.buckets(rows, 128, np.random.default_rng(42 + epoch))
            for i in range(0, len(g), 32)
        ]
        count = feeds = 0
        for arrays, n in h.prefetched(rows, groups, emb, lookup):
            b = s.gpu_batch(arrays)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                z = j.joint_forward(model, b)
                loss = F.binary_cross_entropy_with_logits(z[~b[3]], b[4][~b[3]])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite randomized adaptation loss")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            count += n
            feeds += len(arrays[0])
        if count != 1389971 or feeds != 14423:
            raise ValueError("Incomplete full-val adaptation")
    torch.save(
        {"model": model.state_dict(), "lookup": lookup.tolist(), "epochs": 2},
        out / "final_nn.pt",
    )
    raw = pl.scan_parquet(data / "test/impressions/*.parquet").collect().sort("feed_id")
    rows = raw.to_dicts()
    for r in rows:
        r["target"] = [0] * len(r["item_id"])
    pred = h.predict(model, rows, lookup, s.ranker.open_embeddings(data / "test"))
    raw.select("feed_id", "item_id").explode("item_id").with_columns(
        pl.Series("nn", pred)
    ).sort(["feed_id", "item_id"]).write_parquet(out / "test_nn.parquet")


def v11_combine(work):
    """Calibrate scale from full-val inputs, then compose NN and complete tree once."""
    import numpy as np
    import polars as pl

    _, _, out = setup(work)
    a = pl.read_parquet(out / "val_historical_nn.parquet")
    b = pl.read_parquet(out / "val_tree.parquet")
    if not a.select("feed_id", "item_id").equals(b.select("feed_id", "item_id")):
        raise ValueError("V11 calibration keys differ")
    nstd = (
        a.group_by("feed_id")
        .agg(pl.col("historical_nn").std(ddof=0))["historical_nn"]
        .mean()
    )
    tstd = b.group_by("feed_id").agg(pl.col("teacher").std(ddof=0))["teacher"].mean()
    alpha = float(nstd / tstd)
    nn = pl.read_parquet(out / "test_nn.parquet")
    tree = pl.read_parquet(out / "test_tree.parquet")
    if not nn.select("feed_id", "item_id").equals(tree.select("feed_id", "item_id")):
        raise ValueError("V11 test keys differ")
    frame = nn.with_columns(tree["v4"].cast(pl.Float64))
    center = (
        frame["v4"].to_numpy()
        - frame.with_columns(pl.col("v4").mean().over("feed_id").alias("mean"))[
            "mean"
        ].to_numpy()
    )
    score = (frame["nn"].to_numpy().astype(np.float64) + alpha * center).astype(
        np.float32
    )
    if not np.isfinite(score).all() or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid V11 construction")
    frame.select("feed_id", "item_id").with_columns(
        pl.Series("score", score)
    ).write_parquet(work / "project/ext/codex_v11.parquet")
    write_json(
        out / "scale.json",
        {
            "alpha": alpha,
            "source": "new historical NN and teacher on full-val inputs; no calibration labels",
        },
    )


def verify_v11_inference(work):
    """Reload the fresh V11 weights and require exact test-key and score equality."""
    import numpy as np
    import polars as pl
    import torch

    _, data, out = setup(work)
    import gpu_official_stream as s
    import gpu_history_attention as h

    from . import precision

    final = torch.load(out / "final_nn.pt", map_location="cpu")
    precision.apply(final["repro_training"]["precision"])
    base = torch.load(out / "set_epoch5.pt", map_location="cpu")
    lookup = np.asarray(base["lookup"], np.int64)
    q = {
        "model": base["model"],
        "protocol": {
            "category_values_fit_all_historical_train": list(range(int(lookup.max())))
        },
    }
    model = h.new_model(q)
    model.load_state_dict(final["model"], strict=True)
    raw = pl.scan_parquet(data / "test/impressions/*.parquet").collect().sort("feed_id")
    rows = raw.to_dicts()
    for row in rows:
        row["target"] = [0] * len(row["item_id"])
    score = h.predict(model, rows, lookup, s.ranker.open_embeddings(data / "test"))
    actual = (
        raw.select("feed_id", "item_id")
        .explode("item_id")
        .with_columns(pl.Series("nn", score))
        .sort(["feed_id", "item_id"])
    )
    if not actual.equals(pl.read_parquet(out / "test_nn.parquet")):
        raise ValueError("Reloaded V11 neural weights do not reproduce scores")
    write_json(
        out / "inference_verified.json",
        {"all_keys_and_values_exact": True, "rows": len(actual)},
    )
