"""Б10: смесь двух пулов сетей ranker — (1 − w)·z(A) + w·z(B), z — внутри ленты, как их `mix_views`.

Так собираются их ветки: пул popularity_light с весом 0.2 к ученикам полного вида и дообученная ветка к ветке train.
Вход и выход — parquet feed_id, item_id, score из `hv_scores.py`; выход читает `fresh12/src/blend_hv.py`.

Запуск на хабе (python хаба, polars из fresh_1113/pylib):
PYTHONPATH=work/fresh_1113/pylib python work/fresh12_1126/ranker/l4/hv_mix.py \
    A.parquet B.parquet W OUT.parquet
"""

import logging
import sys
from pathlib import Path

import polars as pl


logger = logging.getLogger(__name__)


def feed_zscore(path: Path) -> pl.DataFrame:
    """feed_id, item_id и оценка, приведённая к z внутри ленты; в ленте из одного кандидата z = 0."""
    score = pl.col("score").cast(pl.Float64)
    return (
        pl.read_parquet(path, columns=["feed_id", "item_id", "score"])
        .with_columns(
            (
                (score - score.mean().over("feed_id"))
                / score.std(ddof=0).over("feed_id")
            ).alias("score")
        )
        .with_columns(pl.col("score").fill_nan(0.0).fill_null(0.0))
    )


def main(first: Path, second: Path, weight: float, output: Path) -> None:
    left = feed_zscore(first)
    right = feed_zscore(second).rename({"score": "score_second"})
    mixed = left.join(right, on=["feed_id", "item_id"], how="inner", validate="1:1")
    if mixed.height != left.height or mixed.height != right.height:
        raise ValueError(
            f"ключи не совпали: {left.height} и {right.height} строк, общих {mixed.height}"
        )
    mixed = mixed.select(
        "feed_id",
        "item_id",
        ((1 - weight) * pl.col("score") + weight * pl.col("score_second"))
        .cast(pl.Float32)
        .alias("score"),
    )
    mixed.write_parquet(output)
    logger.info(
        "%s: (1 − %.2f)·z(%s) + %.2f·z(%s), %d строк",
        output,
        weight,
        first.name,
        weight,
        second.name,
        mixed.height,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]))
