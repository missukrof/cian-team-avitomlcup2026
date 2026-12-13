"""Карточка 27: входы `it_hist_*_luo` учеников ranker на val и test + (K − 1)·появления в снимках других пользователей.

val и test — выборка ≈ 1/37 лент периода, и свежая часть этих входов весит в 37 раз меньше плотного train.
Хаб: cd ranker && env/bin/python ../src/hist_refresh.py build K | build_exposure K | compare КЭШ БАЗА УЧЕНИК...
"""

import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl


logger = logging.getLogger(__name__)

RANKER = Path("work/fresh12_1126/ranker")
FLAT = RANKER / "artifacts/data/flat"
CACHE = RANKER / "artifacts/feature_cache"
PREDICTIONS = RANKER / "artifacts/runs/predictions"
SPLITS = ("val", "test")
EVENT_TYPES = (1, 2, 3, 4)
MOSCOW_OFFSET = 3 * 3600
EXPOSURE_CAP = 50.0


def fresh_root(multiplier: int) -> Path:
    """Папка освежённого кэша и прогнозов для множителя."""
    return RANKER / f"artifacts/fresh_k{multiplier}"


def snapshot_events() -> pl.DataFrame:
    """События историй всех снимков val и test: объявление, пользователь, лента, тип события."""
    frames = []
    for split in SPLITS:
        feeds = pl.read_parquet(
            FLAT / split / "feeds.parquet", columns=["fidx", "user_id"]
        ).sort("fidx")
        feed = np.load(FLAT / split / "hist_fidx.npy").astype(np.int64)
        frames.append(
            pl.DataFrame(
                {
                    "item": np.load(FLAT / split / "hist_item_id.npy").astype(np.int64),
                    "user": feeds["user_id"].to_numpy().astype(np.int64)[feed],
                    "feed": feed,
                    "split": split,
                    "event_type": np.load(FLAT / split / "hist_event_type.npy").astype(
                        np.int64
                    ),
                }
            )
        )
    return pl.concat(frames)


def counts(events: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Число появлений по ключам: всего и по типам событий 1–4."""
    return events.group_by(keys).agg(
        pl.len().alias("all"),
        *[
            (pl.col("event_type") == kind).sum().alias(f"et{kind}")
            for kind in EVENT_TYPES
        ],
    )


def other_users(split: str, events: pl.DataFrame) -> pl.DataFrame:
    """Появления объявления строки в снимках val/test других пользователей (у анонимов — кроме своей ленты)."""
    feeds = pl.read_parquet(
        FLAT / split / "feeds.parquet", columns=["fidx", "user_id"]
    ).sort("fidx")
    feed = np.load(FLAT / split / "cand_fidx.npy").astype(np.int64)
    rows = pl.DataFrame(
        {
            "item": np.load(FLAT / split / "cand_item_id.npy").astype(np.int64),
            "user": feeds["user_id"].to_numpy().astype(np.int64)[feed],
            "feed": feed,
        }
    ).with_row_index("row")
    columns = ["all", *[f"et{kind}" for kind in EVENT_TYPES]]
    total = rows.join(counts(events, ["item"]), on="item", how="left")
    own_user = rows.filter(pl.col("user") != 0).join(
        counts(events.filter(pl.col("user") != 0), ["item", "user"]),
        on=["item", "user"],
        how="inner",
    )
    own_feed = rows.filter(pl.col("user") == 0).join(
        counts(events.filter(pl.col("split") == split), ["item", "feed"]),
        on=["item", "feed"],
        how="inner",
    )
    own = pl.concat(
        [own_user.select("row", *columns), own_feed.select("row", *columns)]
    )
    return (
        total.select("row", *columns)
        .join(own, on="row", how="left", suffix="_own")
        .with_columns(
            [
                (pl.col(name) - pl.col(f"{name}_own").fill_null(0)).alias(name)
                for name in columns
            ]
        )
        .sort("row")
        .select(columns)
        .fill_null(0)
    )


def new_cache(root: Path) -> None:
    """Папка кэша с симлинками на все входы val и test и файл путей ranker на неё."""
    for split in SPLITS:
        target = root / "feature_cache" / split
        target.mkdir(parents=True, exist_ok=False)
        for source in sorted((CACHE / split).glob("*.npy")):
            (target / source.name).symlink_to(source)
    paths = (RANKER / "l4/paths_l4.toml").read_text()
    paths = paths.replace(
        'feature_cache = "artifacts/feature_cache"',
        f'feature_cache = "{root}/feature_cache"',
    )
    (root / "paths.toml").write_text(paths)


def replace(root: Path, split: str, column: str, values: np.ndarray) -> None:
    """Заменить симлинк входа в кэше root массивом и напечатать сдвиг среднего и доли нулей."""
    stored = np.load(CACHE / split / f"{column}.npy")
    logger.info(
        "%s %s: mean %.3f -> %.3f, zero share %.4f -> %.4f",
        split,
        column,
        stored.mean(),
        values.mean(),
        (stored == 0).mean(),
        (values == 0).mean(),
    )
    (root / "feature_cache" / split / f"{column}.npy").unlink()
    np.save(
        root / "feature_cache" / split / f"{column}.npy",
        values.astype(stored.dtype).reshape(stored.shape),
    )


def build(multiplier: int) -> None:
    """Кэш с `it_hist_*_luo` на val и test + (K − 1)·появления в снимках val/test других пользователей."""
    root = fresh_root(multiplier)
    new_cache(root)
    events = snapshot_events()
    for split in SPLITS:
        others = other_users(split, events)
        for name in others.columns:
            column = "it_hist_all_luo" if name == "all" else f"it_hist_{name}_luo"
            stored = np.load(CACHE / split / f"{column}.npy").reshape(-1)
            replace(
                root, split, column, stored + (multiplier - 1) * others[name].to_numpy()
            )
    logger.info("BUILD_DONE %s", root)


def build_exposure(multiplier: int) -> None:
    """Кэш с `xp_imp_c50` = log1p(min(показы в train + K·показы в лентах val/test прошлых дней, 50)) на val и test."""
    root = RANKER / f"artifacts/fresh_xp{multiplier}"
    new_cache(root)
    rows = {}
    for split in SPLITS:
        feeds = pl.read_parquet(
            FLAT / split / "feeds.parquet", columns=["fidx", "timestamp"]
        ).sort("fidx")
        day = (feeds["timestamp"].to_numpy().astype(np.int64) + MOSCOW_OFFSET) // 86_400
        rows[split] = pl.DataFrame(
            {
                "item": np.load(FLAT / split / "cand_item_id.npy").astype(np.int64),
                "day": day[np.load(FLAT / split / "cand_fidx.npy")],
            }
        ).with_row_index("row")
    daily = (
        pl.concat([frame.select("item", "day") for frame in rows.values()])
        .group_by("item", "day")
        .agg(pl.len().alias("shown"))
    )
    for split, frame in rows.items():
        earlier = (
            frame.join(daily, on="item", how="inner", suffix="_shown")
            .filter(pl.col("day_shown") < pl.col("day"))
            .group_by("row")
            .agg(pl.col("shown").sum())
        )
        extra = np.zeros(len(frame))
        extra[earlier["row"].to_numpy()] = earlier["shown"].to_numpy()
        stored = (
            np.load(CACHE / split / "xp_imp_c50.npy").reshape(-1).astype(np.float64)
        )
        replace(
            root,
            split,
            "xp_imp_c50",
            np.log1p(np.minimum(np.expm1(stored) + multiplier * extra, EXPOSURE_CAP)),
        )
    logger.info("BUILD_DONE %s", root)


def feed_quality(
    score: np.ndarray, target: np.ndarray, lengths: np.ndarray
) -> np.ndarray:
    """Полный NDCG каждой ленты (выигрыш 2^y − 1); ленты без кликов — nan."""
    group = np.repeat(np.arange(len(lengths)), lengths)
    rank = np.arange(len(group)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    discount = 1 / np.log2(rank + 2)

    def dcg(key: np.ndarray) -> np.ndarray:
        order = np.lexsort((-key, group))
        return np.bincount(
            group, (2.0 ** target[order] - 1) * discount, minlength=len(lengths)
        )

    ideal = dcg(target.astype(np.float64))
    return np.divide(
        dcg(score), ideal, out=np.full(len(lengths), np.nan), where=ideal > 0
    )


def within_feed_z(score: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """z-оценка внутри ленты."""
    starts = np.cumsum(lengths) - lengths
    mean = np.repeat(np.add.reduceat(score, starts) / lengths, lengths)
    spread = np.sqrt(
        np.repeat(np.add.reduceat((score - mean) ** 2, starts) / lengths, lengths)
    )
    return (score - mean) / np.maximum(spread, 1e-9)


def compare(name: str, baseline: str, members: list[str]) -> None:
    """Прирост прогноза из кэша name к прогнозу из baseline (stored — обычный) на val по ученикам и пулу, по дням."""
    feeds = pl.read_parquet(
        FLAT / "val/feeds.parquet", columns=["fidx", "M", "timestamp"]
    ).sort("fidx")
    assert np.all(np.diff(np.load(FLAT / "val/cand_fidx.npy")) >= 0)
    lengths = feeds["M"].to_numpy().astype(np.int64)
    day = (feeds["timestamp"].to_numpy().astype(np.int64) + MOSCOW_OFFSET) // 86_400
    target = np.load(FLAT / "val/cand_target.npy").astype(np.int64)
    fresh_predictions = RANKER / "artifacts" / name / "runs/predictions"
    base_predictions = (
        PREDICTIONS
        if baseline == "stored"
        else RANKER / "artifacts" / baseline / "runs/predictions"
    )
    pools: dict[str, list[np.ndarray]] = {"stored": [], "fresh": []}
    for member in [*members, "POOL"]:
        if member == "POOL":
            stored, fresh = (
                np.mean(pools[kind], axis=0) for kind in ("stored", "fresh")
            )
        else:
            stored = np.load(
                base_predictions / f"nn_{member}_trainonly_val.npy"
            ).astype(np.float64)
            fresh = np.load(
                fresh_predictions / f"nn_{member}_trainonly_val.npy"
            ).astype(np.float64)
            pools["stored"].append(within_feed_z(stored, lengths))
            pools["fresh"].append(within_feed_z(fresh, lengths))
        gain = feed_quality(fresh, target, lengths) - feed_quality(
            stored, target, lengths
        )
        known = ~np.isnan(gain)
        parts = {"all": known} | {
            f"day {value - day.min()}": known & (day == value)
            for value in np.unique(day)
            if (day == value).sum() > 100
        }
        logger.info(
            "%s against %s, %s: %s",
            name,
            baseline,
            member,
            ", ".join(
                f"{label} {gain[mask].mean():+.5f} ± {gain[mask].std() / np.sqrt(mask.sum()):.5f}"
                for label, mask in parts.items()
            ),
        )
    logger.info("COMPARE_DONE %s", name)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    if sys.argv[1] == "build":
        build(int(sys.argv[2]))
    elif sys.argv[1] == "build_exposure":
        build_exposure(int(sys.argv[2]))
    else:
        compare(sys.argv[2], sys.argv[3], sys.argv[4:])
