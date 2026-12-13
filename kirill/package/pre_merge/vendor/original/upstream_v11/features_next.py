"""Permutation-equivariant slate context and history density; no target/position inputs."""

import numpy as np
import polars as pl
import ranker

CONTEXT_SCORES = [
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "embedding_cosine",
    "history_cos_max",
    "history_cos_top3",
]


def context_frame(frame):
    expr = []
    for c in CONTEXT_SCORES:
        x = pl.col(c)
        expr += [
            (x - x.median().over("feed_id")).alias("ctx_" + c + "_median"),
            (x - x.max().over("feed_id")).alias("ctx_" + c + "_gap"),
            x.std(ddof=0).over("feed_id").alias("ctx_" + c + "_std"),
        ]
    for c in ["embedding_cosine", "history_cos_max", "f1"]:
        x = pl.col(c)
        g = ["feed_id", "category_id"]
        expr += [
            (x - x.mean().over(g)).alias("ctx_" + c + "_cat_center"),
            (x - x.max().over(g)).alias("ctx_" + c + "_cat_gap"),
            (x.rank(method="average").over(g) / pl.len().over(g)).alias(
                "ctx_" + c + "_cat_rank"
            ),
        ]
    return frame.with_columns([x.cast(pl.Float32) for x in expr])


def density_features(row, embeddings):
    n = len(row["item_id"])
    h = len(row["history__item_id"])
    out = {}

    def add(k, v):
        a = np.asarray(v, np.float32)
        out["den_" + k] = np.full(n, a, np.float32) if a.ndim == 0 else a

    _, items, _, present = ranker.vectors(row["item_id__embedding_idx"], embeddings)
    _, hist, _, hp = ranker.vectors(row["history__item_id__embedding_idx"], embeddings)
    valid = np.flatnonzero(hp)
    sim = items @ hist[valid].T
    ids = np.asarray(row["history__item_id"])
    hc = np.asarray(row["history__category_id"])
    cat = np.asarray(row["category_id"])
    unique = (
        np.unique(ids[valid], return_index=True)[1] if len(valid) else np.array([], int)
    )
    for threshold in [0.3, 0.6]:
        mask = sim >= threshold
        add(f"count_{int(threshold * 10)}", mask.sum(axis=1))
        add(f"fraction_{int(threshold * 10)}", mask.mean(axis=1) if len(valid) else 0)
        add(f"unique_count_{int(threshold * 10)}", mask[:, unique].sum(axis=1))
        add(f"recent_count_{int(threshold * 10)}", mask[:, valid < 32].sum(axis=1))
    if len(valid):
        add("sim_std", sim.std(axis=1))
        add(
            "top8_mean",
            np.partition(sim, -min(8, len(valid)), axis=1)[
                :, -min(8, len(valid)) :
            ].mean(axis=1),
        )
        add("unique_mean", sim[:, unique].mean(axis=1))
        add(
            "effective_attention",
            (np.exp(8 * (sim - sim.max(axis=1, keepdims=True))).sum(axis=1)),
        )
        same = cat[:, None] == hc[valid][None, :]
        add(
            "same_cat_mean",
            np.divide(
                (sim * same).sum(axis=1),
                same.sum(axis=1),
                out=np.zeros(n),
                where=same.sum(axis=1) > 0,
            ),
        )
        add("same_cat_close_count", ((sim >= 0.3) & same).sum(axis=1))
    else:
        for k in [
            "sim_std",
            "top8_mean",
            "unique_mean",
            "effective_attention",
            "same_cat_mean",
            "same_cat_close_count",
        ]:
            add(k, 0)
    for w in [32, 256]:
        c = np.bincount(hc[:w].astype(int), minlength=54)
        prob = c / max(c.sum(), 1)
        add(f"category_entropy_{w}", -(prob[prob > 0] * np.log(prob[prob > 0])).sum())
        add(f"category_concentration_{w}", (prob * prob).sum())
    add("valid_count", len(valid))
    add("unique_valid_count", len(unique))
    for key in out:
        if not np.isfinite(out[key]).all():
            raise ValueError(key)
    return out


def feed_features(row, embeddings):
    result = ranker.feed_features(row, embeddings)
    result.update(density_features(row, embeddings))
    return context_frame(pl.DataFrame(result)).to_dict(as_series=False)


def selected(names, variant):
    return [
        c
        for c in names
        if c not in ranker.META
        and (not c.startswith("ctx_") or variant in ["context", "combined"])
        and (not c.startswith("den_") or variant in ["density", "combined"])
    ]
