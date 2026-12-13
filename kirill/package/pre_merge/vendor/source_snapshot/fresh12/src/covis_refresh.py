"""Карточка 27: входы `seq_cv_*` учеников ranker на val и test, где источники-снимки val/test весят K, а не 1.

val/test — выборка ≈ 1/37 лент периода; при K = 1 ядро сверяется с кэшем.
Хаб: cd ranker && AVITO_PATHS=l4/paths_l4.toml PYTHONPATH=code env/bin/python ../src/covis_refresh.py K_HIST K_COVIS
"""

# Ядро co-visitation взято из avito_ranker.features.covisitation (публичное решение участника hivaze, https://github.com/hivaze/avito-personal-ranking-2026, коммит aeb69b7 от 20.11.2026, лицензия MIT); добавлен только вес K.
import logging
import sys
from pathlib import Path

import numba as nb
import numpy as np
from avito_ranker.data.flatten import feed_layout, read_feeds, read_flat
from avito_ranker.features.covisitation import (
    MAX_OCCURRENCES,
    NAMES,
    RECENCY_DECAY,
    WINDOW,
    SequenceIndex,
    source_feeds,
)
from avito_ranker.features.store import n_candidates


logger = logging.getLogger(__name__)

ARTIFACTS = Path("work/fresh12_1126/ranker/artifacts")
SPLITS = ("val", "test")


@nb.njit(parallel=True, cache=True)
def weighted_covisitation(
    feeds: tuple[np.ndarray, ...],
    rows: tuple[np.ndarray, ...],
    sources: tuple[np.ndarray, ...],
    out: np.ndarray,
) -> None:
    """`_covisitation` ranker для всех лент части, где каждое появление в источнике весит его вес."""
    cand_off, n_cand, hist_off, n_hist, feed_user, feed_time = feeds
    cand_item, hist_item, hist_pos = rows
    items, starts, lengths, seq_user, seq_time, seq_only_before, seq_weight = sources[
        :7
    ]
    item_ids, first, count, occ_sequence, occ_position = sources[7:]
    for feed in nb.prange(len(n_hist)):
        history = hist_item[hist_off[feed] : hist_off[feed] + n_hist[feed]].copy()
        order = np.argsort(history)
        n_own = 0
        own_item = np.empty(n_hist[feed], np.int32)
        own_weight = np.empty(n_hist[feed], np.float64)
        for event in order:
            recency = RECENCY_DECAY ** hist_pos[hist_off[feed] + event]
            if n_own > 0 and own_item[n_own - 1] == history[event]:
                own_weight[n_own - 1] = max(own_weight[n_own - 1], recency)
            else:
                own_item[n_own] = history[event]
                own_weight[n_own] = recency
                n_own += 1
        for row in range(cand_off[feed], cand_off[feed] + n_cand[feed]):
            candidate = cand_item[row]
            slot = np.searchsorted(item_ids, candidate)
            if slot >= len(item_ids) or item_ids[slot] != candidate or n_own == 0:
                continue
            closeness = 0.0
            scanned = 0.0
            for occurrence in range(
                first[slot] + max(0, count[slot] - MAX_OCCURRENCES),
                first[slot] + count[slot],
            ):
                source = occ_sequence[occurrence]
                same_user = feed_user[feed] != 0 and seq_user[source] == feed_user[feed]
                if same_user or (
                    seq_only_before[source] and seq_time[source] >= feed_time[feed]
                ):
                    continue
                scanned += seq_weight[source]
                place = occ_position[occurrence]
                for neighbour in range(
                    max(0, place - WINDOW), min(lengths[source], place + WINDOW + 1)
                ):
                    neighbour_item = items[starts[source] + neighbour]
                    if neighbour == place or neighbour_item == candidate:
                        continue
                    match = np.searchsorted(own_item[:n_own], neighbour_item)
                    if match < n_own and own_item[match] == neighbour_item:
                        closeness += (
                            seq_weight[source]
                            * own_weight[match]
                            / abs(neighbour - place)
                        )
            out[row, 0] = closeness
            out[row, 1] = scanned
            out[row, 2] = closeness / np.sqrt(scanned + 1.0)


def columns(index: SequenceIndex, split: str, weight: float) -> np.ndarray:
    """Три входа `seq_cv_*` для строк части при весе снимков val/test."""
    table = read_feeds(split)
    out = np.zeros((n_candidates(split), len(NAMES)), np.float32)
    feeds = (
        *feed_layout(table),
        table["user_id"].to_numpy().astype(np.int64),
        table["timestamp"].to_numpy().astype(np.int64),
    )
    rows = tuple(
        np.asarray(read_flat(split, name))
        for name in ("cand_item_id", "hist_item_id", "hist_hpos")
    )
    sources = (
        index.items,
        index.starts,
        index.lengths,
        index.users,
        index.times,
        index.only_before,
        np.where(index.only_before, weight, 1.0),
        index.item_ids,
        index.first,
        index.count,
        index.occ_sequence,
        index.occ_position,
    )
    weighted_covisitation(feeds, rows, sources, out)
    return out


def main(hist_weight: int, covis_weight: int) -> None:
    source = ARTIFACTS / f"fresh_k{hist_weight}"
    root = ARTIFACTS / f"fresh_k{hist_weight}c{covis_weight}"
    parts = [("train", source_feeds(), False)] + [
        (split, np.arange(len(read_feeds(split))), True) for split in SPLITS
    ]
    index = SequenceIndex(parts)
    for split in SPLITS:
        check = columns(index, split, 1.0)
        refreshed = columns(index, split, float(covis_weight))
        target = root / "feature_cache" / split
        target.mkdir(parents=True, exist_ok=False)
        for path in sorted((source / "feature_cache" / split).glob("*.npy")):
            (target / path.name).symlink_to(path.resolve())
        for position, name in enumerate(NAMES):
            stored = np.load(source / "feature_cache" / split / f"{name}.npy")
            logger.info(
                "%s %s: K 1 against cache max difference %.6f; mean %.4f -> %.4f",
                split,
                name,
                np.abs(check[:, position] - stored).max(),
                check[:, position].mean(),
                refreshed[:, position].mean(),
            )
            (target / f"{name}.npy").unlink()
            np.save(target / f"{name}.npy", refreshed[:, position])
    paths = (
        (source / "paths.toml")
        .read_text()
        .replace(str(source / "feature_cache"), str(root / "feature_cache"))
    )
    (root / "paths.toml").write_text(paths)
    logger.info("COVIS_DONE %s", root)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    main(int(sys.argv[1]), int(sys.argv[2]))
