"""Б10: доп. входы дообучения, собранные на H100 в отдельную папку, — в их feature_cache без замены входов сети.

Их `numba` с fastmath на другом CPU даёт иные последние разряды и ничьи соседей, поэтому входы, которые уже лежат
в feature_cache (их читают обученные сети), остаются прежними: по ним печатается расхождение. Недостающие
копируются.

Запуск на хабе:
work/fresh12_1126/ranker/env/bin/python work/fresh12_1126/ranker/l4/extras_merge.py
"""

import logging
import shutil
import sys
from pathlib import Path

import numpy as np


ARTIFACTS = Path("work/fresh12_1126/ranker/artifacts")
BUILT = ARTIFACTS / "extras_h100"
CACHE = ARTIFACTS / "feature_cache"
logger = logging.getLogger(__name__)


def merge_split(split: str) -> None:
    """Сравнить собранные входы разбиения с хранимыми и докопировать отсутствующие."""
    for built in sorted((BUILT / split).glob("*.npy")):
        stored = CACHE / split / built.name
        if not stored.exists():
            shutil.copy2(built, stored)
            logger.info("%s %s: скопирован", split, built.stem)
            continue
        new = np.load(built).astype(np.float64)
        old = np.load(stored).astype(np.float64)
        differs = ~np.isclose(new, old, rtol=0, atol=0, equal_nan=True)
        logger.info(
            "%s %s: хранимый оставлен, отличается %.4f%% значений, max |разница| %.3g, corr %.6f",
            split,
            built.stem,
            100 * differs.mean(),
            np.nanmax(np.abs(new - old)),
            np.corrcoef(np.nan_to_num(new), np.nan_to_num(old))[0, 1],
        )


def main() -> None:
    for split in ("val", "test"):
        merge_split(split)
    logger.info("EXTRAS_MERGE_DONE")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    main()
