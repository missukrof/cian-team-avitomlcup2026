"""CPU-friendly Avito ML Cup ranking: prepare, train, predict, validate.

Only impression-time inputs are used. Candidate order, pos, labels and IDs
are excluded from model features. History codes are treated as anonymous groups.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

BASE = [
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "embedding_dot",
    "embedding_cosine",
    "embedding_missing",
    "category_id",
]
META = {"feed_id", "item_id", "user_id", "timestamp", "target", "pos"}


def open_embeddings(split):
    folder = Path(split) / "item_embeddings"
    meta = json.loads((folder / "data.meta").read_text())
    expected = int(np.prod(meta["shape"])) * np.dtype(meta["dtype"]).itemsize
    if (folder / "data.memmap").stat().st_size != expected:
        raise ValueError("Incomplete embedding file")
    return np.memmap(
        folder / "data.memmap",
        mode="r",
        dtype=meta["dtype"],
        shape=tuple(meta["shape"]),
        order=meta["order"],
    )


def vectors(indices, embeddings):
    indices = np.asarray(indices, dtype=np.int64)
    if np.any(indices < -1) or np.any(indices >= len(embeddings)):
        raise ValueError("Embedding index out of bounds")
    result = np.zeros((len(indices), embeddings.shape[1]), np.float32)
    present = indices >= 0
    result[present] = embeddings[indices[present]].astype(np.float32)
    norms = np.linalg.norm(result, axis=1)
    normalized = np.divide(
        result, norms[:, None], out=np.zeros_like(result), where=norms[:, None] > 0
    )
    return result, normalized, norms, present


def feed_features(row, embeddings):
    n = len(row["item_id"])
    if not n:
        raise ValueError("Empty feed")
    cat = np.asarray(row["category_id"], dtype=np.int16)
    for name in ["category_id", "item_id__embedding_idx", *BASE[:5]]:
        if len(row[name]) != n:
            raise ValueError(f"Candidate alignment: {name}")
    raw, items, norms, present = vectors(row["item_id__embedding_idx"], embeddings)
    user = np.asarray(row["user_embedding"], dtype=np.float32)
    if user.shape != (128,):
        raise ValueError("Invalid user embedding")
    unorm = float(np.linalg.norm(user))
    f = {name: np.asarray(row[name], np.float32) for name in BASE[:5]}

    def add(name, value):
        x = np.asarray(value, dtype=np.float32)
        f[name] = np.full(n, x, np.float32) if x.ndim == 0 else x

    add("embedding_dot", np.einsum("ij,j->i", raw, user))
    add("embedding_cosine", np.einsum("ij,j->i", items, user / max(unorm, 1e-9)))
    add("embedding_missing", ~present)
    add("category_id", cat)
    add("item_norm", norms)
    add("user_norm", unorm)
    add("feed_size", n)
    add("feed_category_fraction", np.bincount(cat, minlength=54)[cat] / n)
    history_idx = np.asarray(row["history__item_id__embedding_idx"], np.int64)
    h = len(history_idx)
    for name in [
        "history__item_id",
        "history__category_id",
        "history__event_type",
        "history__event_source",
    ]:
        if len(row[name]) != h:
            raise ValueError(f"History alignment: {name}")
    hc = np.asarray(row["history__category_id"], np.int16)
    he = np.asarray(row["history__event_type"], np.int16)
    hs = np.asarray(row["history__event_source"], np.int16)
    _, hist, _, hp = vectors(history_idx, embeddings)
    sim = items @ hist.T
    weights = np.exp(-np.arange(h, dtype=np.float32) / 32)
    add("history_length", h)
    add("history_embedding_fraction", hp.mean() if h else 0)
    add("history_unique_categories", len(np.unique(hc)))
    add(
        "history_unique_item_fraction",
        len(np.unique(row["history__item_id"])) / max(h, 1),
    )
    for window in [8, 32, 256]:
        k = min(h, window)
        counts = np.bincount(hc[:k], minlength=54)
        add(f"history_cat_fraction_{window}", counts[cat] / max(k, 1))
    counts = np.bincount(hc, weights=weights, minlength=54)
    add("history_cat_recency", counts[cat] / max(float(weights.sum()), 1e-9))
    first = np.full(54, 257, np.float32)
    for i in range(h - 1, -1, -1):
        first[hc[i]] = i
    add("history_cat_first_index", first[cat])
    valid = np.flatnonzero(hp)

    def similarity_stats(prefix, indices):
        if not len(indices):
            for stat in ["max", "mean", "recent_mean"]:
                add(prefix + "_" + stat, 0)
            return
        s = sim[:, indices]
        add(prefix + "_max", s.max(axis=1))
        add(prefix + "_mean", s.mean(axis=1))
        w = weights[indices]
        add(prefix + "_recent_mean", np.einsum("ij,j->i", s, w / w.sum()))

    similarity_stats("history_cos", valid)
    for window in [8, 32]:
        ix = valid[valid < window]
        add(f"history_cos_max_{window}", sim[:, ix].max(axis=1) if len(ix) else 0)
    if len(valid):
        s = sim[:, valid]
        k = min(3, len(valid))
        add("history_cos_top3", np.partition(s, -k, axis=1)[:, -k:].mean(axis=1))
        # Fixed candidate-conditioned pooling inspired by DIN; no fitted attention.
        w = np.exp(8 * (s - s.max(axis=1, keepdims=True)))
        add("history_cos_attention", (s * w).sum(axis=1) / w.sum(axis=1))
        add("history_cos_latest", sim[:, valid[0]])
    else:
        for name in ["history_cos_top3", "history_cos_attention", "history_cos_latest"]:
            add(name, 0)
    for event in range(1, 11):
        mask = he == event
        ix = np.flatnonzero(mask & hp)
        similarity_stats(f"event_{event}_cos", ix)
        cnt = np.bincount(hc[mask], minlength=54)
        add(f"event_{event}_cat_fraction", cnt[cat] / max(int(mask.sum()), 1))
        add(f"event_{event}_count", mask.sum())
    for source in range(1, 31):
        ix = np.flatnonzero((hs == source) & hp)
        add(f"source_{source}_cos_max", sim[:, ix].max(axis=1) if len(ix) else 0)
    # Relative candidate context; average ranks make features permutation equivariant.
    for name in [
        *BASE[:5],
        "embedding_cosine",
        "history_cos_max",
        "history_cat_recency",
    ]:
        x = f[name]
        add(name + "_feed_pct", rankdata(x, method="average") / n)
        add(name + "_feed_centered", x - x.mean())
    result = {
        name: np.full(n, row[name], np.int32)
        for name in ["feed_id", "user_id", "timestamp"]
    }
    result["item_id"] = np.asarray(row["item_id"], np.int32)
    for name in ["target", "pos"]:
        if name in row:
            if len(row[name]) != n:
                raise ValueError(f"Label alignment: {name}")
            result[name] = np.asarray(row[name], np.int16)
    result.update(f)
    if any(len(x) != n or not np.isfinite(x).all() for x in result.values()):
        raise ValueError("Invalid features")
    return result


def prepare(args):
    split = args.data / args.split
    sources = sorted((split / "impressions").glob("part-*.parquet"))
    if not sources:
        raise FileNotFoundError(split)
    embeddings = open_embeddings(split)
    args.output.mkdir(parents=True, exist_ok=False)
    total_feeds = total_rows = 0
    rng = np.random.default_rng(args.seed)
    began = time.time()
    fingerprints = []
    with threadpool_limits(limits=1, user_api="blas"):
        for part, path in enumerate(sources):
            pf = pq.ParquetFile(path)
            quota = (
                args.max_feeds // len(sources) + (part < args.max_feeds % len(sources))
                if args.max_feeds
                else pf.metadata.num_rows
            )
            selected = set(
                rng.choice(
                    pf.metadata.num_rows,
                    min(quota, pf.metadata.num_rows),
                    replace=False,
                ).tolist()
            )
            writer = None
            cursor = 0
            part_feeds = part_rows = 0
            for batch in pf.iter_batches(batch_size=64):
                cols = batch.to_pydict()
                pieces = []
                for i in range(batch.num_rows):
                    if cursor + i not in selected:
                        continue
                    row = {name: values[i] for name, values in cols.items()}
                    pieces.append(feed_features(row, embeddings))
                cursor += batch.num_rows
                if not pieces:
                    continue
                table = pa.table(
                    {
                        name: np.concatenate([x[name] for x in pieces])
                        for name in pieces[0]
                    }
                )
                if writer is None:
                    writer = pq.ParquetWriter(
                        args.output / f"part-{part:05}.parquet",
                        table.schema,
                        compression="zstd",
                    )
                writer.write_table(table)
                part_feeds += len(pieces)
                part_rows += table.num_rows
            if writer:
                writer.close()
            total_feeds += part_feeds
            total_rows += part_rows
            fingerprints.append(
                {
                    "name": path.name,
                    "bytes": path.stat().st_size,
                    "available_feeds": pf.metadata.num_rows,
                    "selected_feeds": part_feeds,
                }
            )
            print(
                f"{args.split} {part + 1}/{len(sources)}: feeds={total_feeds} candidates={total_rows} elapsed={time.time() - began:.1f}s",
                flush=True,
            )
    manifest = {
        "split": args.split,
        "feeds": total_feeds,
        "rows": total_rows,
        "seed": args.seed,
        "requested_max_feeds": args.max_feeds,
        "source_parts": fingerprints,
        "seconds": time.time() - began,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))


def read_frame(folder):
    import polars as pl

    return pl.read_parquet(sorted(Path(folder).glob("part-*.parquet"))).sort("feed_id")


def per_feed_ndcg(labels, scores, groups, top=None):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    boundaries = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1, len(groups)]
    output = np.empty(len(boundaries) - 1)
    for j, (s, e) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        y, p = labels[s:e], scores[s:e]
        count = int(y.sum())
        k = min(top or len(y), len(y))
        discounts = 1 / np.log2(np.arange(2, k + 2))
        order = np.lexsort((y, -p))[:k]
        output[j] = (
            float(y[order] @ discounts / discounts[: min(count, k)].sum())
            if count
            else 1.0
        )
    return output


def quality(frame, scores, check=True):
    from catboost.utils import eval_metric

    labels = frame["target"].to_numpy()
    groups = frame["feed_id"].to_numpy()
    result = {"feeds": frame["feed_id"].n_unique(), "rows": len(frame)}
    for name, top in [("ndcg", None), ("ndcg_at_10", 10), ("ndcg_at_30", 30)]:
        v = per_feed_ndcg(labels, scores, groups, top)
        result[name] = float(v.mean())
        if check:
            metric = "NDCG:type=Base" + (f";top={top}" if top else "")
            reference = eval_metric(
                labels, scores, metric, group_id=groups, thread_count=8
            )[0]
            if abs(result[name] - reference) > 1e-7:
                raise AssertionError((name, result[name], reference))
    return result


def make_pool(frame, features, labelled=True):
    from catboost import Pool

    x = frame.select(features).to_pandas()
    x["category_id"] = x["category_id"].astype("int32")
    return Pool(
        x,
        label=frame["target"].to_numpy() if labelled else None,
        group_id=frame["feed_id"].to_numpy(),
        cat_features=["category_id"],
    )


def train(args):
    import polars as pl
    from catboost import CatBoostRanker

    val = read_frame(args.val)
    # Latest 30% of validation feeds are never used for fitting or early stopping.
    feeds = val.select("feed_id", "timestamp").unique().sort(["timestamp", "feed_id"])
    threshold = feeds["timestamp"][int(len(feeds) * 0.7)]
    train_threshold = feeds["timestamp"][int(len(feeds) * 0.5)]
    if args.train_domain == "randomized":
        train_df = val.filter(pl.col("timestamp") < train_threshold)
    else:
        train_df = read_frame(args.train)
    tune = val.filter(
        (pl.col("timestamp") >= train_threshold) & (pl.col("timestamp") < threshold)
    )
    holdout = val.filter(pl.col("timestamp") >= threshold)
    features = (
        BASE
        if args.features == "base"
        else [x for x in train_df.columns if x not in META]
    )
    assert not set(features) & META
    if not len(tune) or not len(holdout):
        raise ValueError("Validation chronology needs at least two distinct timestamps")
    args.output.mkdir(parents=True, exist_ok=False)
    train_pool = make_pool(train_df, features)
    tune_pool = make_pool(tune, features)
    loss = (
        "YetiRank"
        if args.loss == "classic"
        else "YetiRank:mode=NDCG;dcg_type=Base;dcg_denominator=LogPosition;num_neighbors=5"
    )
    params = dict(
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        loss_function=loss,
        eval_metric="NDCG:type=Base",
        random_seed=args.seed,
        l2_leaf_reg=10,
        thread_count=args.threads,
        task_type="CPU",
        allow_writing_files=False,
        border_count=64,
    )
    model = CatBoostRanker(**params)
    model.fit(train_pool, eval_set=tune_pool, early_stopping_rounds=60, verbose=50)
    model.save_model(str(args.output / "model.cbm"))
    scores = model.predict(
        make_pool(val, features, labelled=False), thread_count=args.threads
    ).astype(np.float32)
    predictions = val.select(
        "feed_id", "item_id", "timestamp", "user_id", "target"
    ).with_columns(pl.Series("score", scores))
    predictions.write_parquet(
        args.output / "val_predictions.parquet", compression="zstd"
    )
    result = {
        "features": features,
        "feature_set": args.features,
        "params": params,
        "train_domain": args.train_domain,
        "randomized_train_threshold": int(train_threshold) if train_threshold else None,
        "trees": model.tree_count_,
        "train_feeds": train_df["feed_id"].n_unique(),
        "train_rows": len(train_df),
        "validation_threshold_timestamp": int(threshold),
        "tune": quality(
            tune,
            model.predict(make_pool(tune, features, labelled=False)).astype(np.float32),
        ),
        "holdout": quality(holdout, scores[val["timestamp"].to_numpy() >= threshold]),
        "all_val": quality(val, scores),
        "all_val_contains_training": args.train_domain == "randomized",
    }
    (args.output / "run.json").write_text(json.dumps(result, indent=2))
    importance = sorted(
        zip(features, model.get_feature_importance(type="PredictionValuesChange")),
        key=lambda x: -x[1],
    )
    (args.output / "feature_importance.json").write_text(
        json.dumps(importance, indent=2)
    )
    print(json.dumps(result, indent=2), flush=True)


def predict(args):
    import polars as pl
    from catboost import CatBoostRanker

    report = json.loads((args.model.parent / "run.json").read_text())
    model = CatBoostRanker()
    model.load_model(str(args.model))
    pieces = []
    for path in sorted(args.test.glob("part-*.parquet")):
        frame = pl.read_parquet(path)
        scores = model.predict(
            make_pool(frame, report["features"], labelled=False),
            thread_count=args.threads,
        ).astype(np.float32)
        pieces.append(
            frame.select("feed_id", "item_id").with_columns(pl.Series("score", scores))
        )
    result = pl.concat(pieces)
    validate_submission(result, args.sample)
    if args.output.exists():
        raise FileExistsError(args.output)
    result.write_parquet(args.output, compression="zstd")
    print(
        f"Validated {len(result)} rows, {result['feed_id'].n_unique()} feeds: {args.output}",
        flush=True,
    )


def refit(args):
    from catboost import CatBoostRanker

    source = json.loads((args.source / "run.json").read_text())
    if source["train_domain"] != "randomized":
        raise ValueError(
            "Full-val refit is only defined for the randomized-domain model"
        )
    frame = read_frame(args.val)
    params = dict(source["params"])
    params["iterations"] = source["trees"]
    params["thread_count"] = args.threads
    args.output.mkdir(parents=True, exist_ok=False)
    model = CatBoostRanker(**params)
    model.fit(make_pool(frame, source["features"]), verbose=50)
    model.save_model(str(args.output / "model.cbm"))
    report = {
        "features": source["features"],
        "params": params,
        "trees": model.tree_count_,
        "train_domain": "randomized_full_val",
        "source_experiment": str(args.source),
        "train_feeds": frame["feed_id"].n_unique(),
        "train_rows": len(frame),
        "validation_note": "No independent local evaluation of this refit; use source experiment temporal holdout.",
    }
    (args.output / "run.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def validate_submission(result, sample_path):
    import polars as pl

    sample = pl.read_parquet(sample_path)
    expected = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
    if dict(result.schema) != expected:
        raise ValueError(f"Submission schema {result.schema} != {expected}")
    keys = ["feed_id", "item_id"]
    if (
        result.select(keys).is_duplicated().any()
        or sample.select(keys).is_duplicated().any()
    ):
        raise ValueError("Duplicate keys")
    if result.null_count().to_numpy().sum() or not result["score"].is_finite().all():
        raise ValueError("Missing or nonfinite score")
    if (
        len(result) != len(sample)
        or len(sample.join(result, on=keys, how="anti"))
        or len(result.join(sample, on=keys, how="anti"))
    ):
        raise ValueError("Submission keys differ from sample")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    x = sub.add_parser("prepare")
    x.add_argument("--data", type=Path, required=True)
    x.add_argument("--split", choices=["train", "val", "test"], required=True)
    x.add_argument("--output", type=Path, required=True)
    x.add_argument("--max-feeds", type=int, default=0)
    x.add_argument("--seed", type=int, default=666)
    x.set_defaults(func=prepare)
    x = sub.add_parser("train")
    for name in ["train", "val", "output"]:
        x.add_argument("--" + name, type=Path, required=True)
    x.add_argument("--features", choices=["base", "history"], default="history")
    x.add_argument(
        "--train-domain", choices=["historical", "randomized"], default="historical"
    )
    x.add_argument("--loss", choices=["classic", "ndcg"], default="ndcg")
    x.add_argument("--iterations", type=int, default=600)
    x.add_argument("--depth", type=int, default=6)
    x.add_argument("--learning-rate", type=float, default=0.08)
    x.add_argument("--threads", type=int, default=8)
    x.add_argument("--seed", type=int, default=666)
    x.set_defaults(func=train)
    x = sub.add_parser("predict")
    for name in ["test", "model", "sample", "output"]:
        x.add_argument("--" + name, type=Path, required=True)
    x.add_argument("--threads", type=int, default=8)
    x.set_defaults(func=predict)
    x = sub.add_parser("refit")
    for name in ["source", "val", "output"]:
        x.add_argument("--" + name, type=Path, required=True)
    x.add_argument("--threads", type=int, default=8)
    x.set_defaults(func=refit)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
