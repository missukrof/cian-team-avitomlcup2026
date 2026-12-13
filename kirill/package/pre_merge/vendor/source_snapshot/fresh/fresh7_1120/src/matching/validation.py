"""Полный NDCG на чистых лентах штатного val, с порядком ничьих из ev5."""

import logging
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from dataset import FeedDataset
from model import MatchingRanker


logger = logging.getLogger(__name__)
REFERENCE = "work/fresh5_1118/src"


def clean_feed_ndcg(prediction: np.ndarray) -> np.ndarray:
    if REFERENCE not in sys.path:
        sys.path.append(REFERENCE)
    reference = import_module("ev5")
    heads = prediction.astype(np.float64)
    scores = reference.fz(heads[:, 0] + 0.25 * heads[:, 1])
    by_feed = reference.ndcg_np(scores, reference.y, reference.fx)
    return by_feed[reference.clean]


@torch.no_grad()
def evaluate(
    model: MatchingRanker,
    average: MatchingRanker,
    split: str,
    budget: int,
    step: int,
    folder: Path | None = None,
    ema_tag: str = "ema",
    multigap: bool = False,
) -> None:
    dataset = FeedDataset(split, multigap=multigap, extra_inputs=model.extra_inputs)
    batches = dataset.batches(0, budget)
    dataset.check_coverage(batches)
    shape = (int(dataset.offsets[-1]), 2)
    predictions = {
        tag: np.full(shape, np.nan, dtype=np.float32) for tag in (ema_tag, "last")
    }
    networks = ((ema_tag, average), ("last", model))
    training_modes = [network.training for _, network in networks]
    for _, network in networks:
        network.eval()
    try:
        for indices in batches:
            batch = dataset.batch(indices)
            lengths = dataset.length[indices]
            starts = dataset.offsets[indices] - (lengths.cumsum() - lengths)
            rows = starts.repeat(lengths) + np.arange(lengths.sum())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for tag, network in networks:
                    predictions[tag][rows] = (
                        network(batch)[batch["c_mask"]].cpu().numpy()
                    )
    finally:
        for (_, network), training in zip(networks, training_modes):
            network.train(training)
    for tag, values in predictions.items():
        if not np.isfinite(values).all():
            raise ValueError(
                f"Пропущенные строки или нечисловые прогнозы в {split}/{tag}"
            )
        if folder is not None:
            temporary = folder / f"{split}_{tag}.tmp.npy"
            path = folder / f"{split}_pred_{tag}.npy"
            np.save(temporary, values)
            temporary.replace(path)
            logger.info("%s shape=%s dtype=%s", path.name, shape, values.dtype)
    if split == "val":
        logger.info(
            "val step=%d ema=%.9f raw=%.9f",
            step,
            clean_feed_ndcg(predictions[ema_tag]).mean(),
            clean_feed_ndcg(predictions["last"]).mean(),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    baseline: np.ndarray | None = None
    for argument in sys.argv[1:]:
        metrics = clean_feed_ndcg(np.load(argument))
        if baseline is None:
            baseline = metrics
        difference = metrics - baseline
        logger.info(
            "%s clean_ndcg=%.9f delta=%.9f se=%.9f feeds=%d",
            argument,
            metrics.mean(),
            difference.mean(),
            difference.std() / np.sqrt(len(difference)),
            len(metrics),
        )
