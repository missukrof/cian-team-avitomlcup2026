"""Б10: предсказания сетей ranker (по строке на кандидата их выпрямленных массивов) — в parquet feed_id, item_id, score.

Их строки упорядочены по (timestamp, feed_id); ключ строки — feed_id ленты и item_id кандидата. Несколько файлов
предсказаний усредняются: оценка — среднее по сетям, центрированное по ленте. Выход читает `fresh12/src/blend_hv.py`
(смесь с c10 на val по дням и файл test).

Запуск на хабе (python хаба, polars из fresh_1113/pylib):
PYTHONPATH=work/fresh_1113/pylib python work/fresh12_1126/ranker/l4/hv_scores.py \
    PRED.npy [PRED.npy ...] SPLIT OUT.parquet
"""

import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl


FLAT = Path("work/fresh12_1126/ranker/artifacts/data/flat")
logger = logging.getLogger(__name__)


def scores_frame(predictions: list[Path], split: str) -> pl.DataFrame:
    """feed_id, item_id и средняя по сетям оценка, центрированная по ленте; пары (feed_id, item_id) уникальны."""
    feeds = pl.read_parquet(
        FLAT / split / "feeds.parquet", columns=["fidx", "feed_id"]
    ).sort("fidx")
    feed_of_row = np.load(FLAT / split / "cand_fidx.npy")
    score = np.mean([np.load(file).astype(np.float64) for file in predictions], axis=0)
    frame = pl.DataFrame(
        {
            "feed_id": feeds["feed_id"].to_numpy()[feed_of_row].astype(np.int32),
            "item_id": np.load(FLAT / split / "cand_item_id.npy").astype(np.int32),
            "score": score,
        }
    )
    if frame.select(["feed_id", "item_id"]).is_duplicated().any():
        raise ValueError(f"{split}: повторы пар feed_id, item_id")
    return frame.with_columns(
        (pl.col("score") - pl.col("score").mean().over("feed_id"))
        .cast(pl.Float32)
        .alias("score")
    )


def main(predictions: list[Path], split: str, output: Path) -> None:
    frame = scores_frame(predictions, split)
    frame.write_parquet(output)
    logger.info(
        "%s: %d сетей, %d строк, %d лент",
        output,
        len(predictions),
        frame.height,
        frame["feed_id"].n_unique(),
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    main(
        [Path(argument) for argument in sys.argv[1:-2]],
        sys.argv[-2],
        Path(sys.argv[-1]),
    )
