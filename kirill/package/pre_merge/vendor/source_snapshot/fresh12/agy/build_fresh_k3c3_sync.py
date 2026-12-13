"""Сборка синхронизированного кэша fresh_k3c3_sync на val и test (все 11 it_hist + 3 seq_cv + 4 производные).

Исправляет баг рассинхрона в fresh_k3/fresh_k3c3, где it_hist_et5..10_luo, it_hist_all_luo_{rk,zsl,gap}
и seq_cv_invd20_rk оставались симлинками K=1 при обновлённых до K=3 базовых колонках.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.data.flatten import feed_layout, read_feeds
from avito_ranker.ensemble.zscore import feed_rank_z
from avito_ranker.features.within_feed import feed_max, rank_zscore_gap


logger = logging.getLogger(__name__)

RANKER = Path("work/fresh12_1126/ranker")
FLAT = RANKER / "artifacts/data/flat"
BASE_CACHE = RANKER / "artifacts/feature_cache"
K3C3_CACHE = RANKER / "artifacts/fresh_k3c3/feature_cache"
OUT_ROOT = Path("work/fresh12_1126/agy/fresh_k3c3_sync")

SPLITS = ("val", "test")
EVENT_TYPES = tuple(range(1, 11))
HIST_MULTIPLIER = 3
COVIS_COLS = ("seq_cv_invd20", "seq_cv_pop", "seq_cv_norm")


def load_snapshot_events() -> pl.DataFrame:
    """События историй всех снимков val и test: объявление, пользователь, лента, тип события."""
    frames = []
    for split in SPLITS:
        feeds = pl.read_parquet(
            FLAT / split / "feeds.parquet", columns=["fidx", "user_id"]
        ).sort("fidx")
        hist_fidx = np.load(FLAT / split / "hist_fidx.npy").astype(np.int64)
        frames.append(
            pl.DataFrame(
                {
                    "item": np.load(FLAT / split / "hist_item_id.npy").astype(np.int64),
                    "user": feeds["user_id"].to_numpy().astype(np.int64)[hist_fidx],
                    "feed": hist_fidx,
                    "split": split,
                    "event_type": np.load(FLAT / split / "hist_event_type.npy").astype(
                        np.int64
                    ),
                }
            )
        )
    return pl.concat(frames)


def aggregate_counts(events: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Число появлений по ключам: всего и по всем типам событий 1..10."""
    return events.group_by(keys).agg(
        pl.len().alias("all"),
        *[
            (pl.col("event_type") == kind).sum().alias(f"et{kind}")
            for kind in EVENT_TYPES
        ],
    )


def compute_other_users(split: str, events: pl.DataFrame) -> pl.DataFrame:
    """Появления кандидата в снимках val/test других пользователей (у анонимов — кроме своей ленты)."""
    feeds = pl.read_parquet(
        FLAT / split / "feeds.parquet", columns=["fidx", "user_id"]
    ).sort("fidx")
    cand_fidx = np.load(FLAT / split / "cand_fidx.npy").astype(np.int64)
    rows = pl.DataFrame(
        {
            "item": np.load(FLAT / split / "cand_item_id.npy").astype(np.int64),
            "user": feeds["user_id"].to_numpy().astype(np.int64)[cand_fidx],
            "feed": cand_fidx,
        }
    ).with_row_index("row")
    cols = ["all", *[f"et{kind}" for kind in EVENT_TYPES]]
    total = rows.join(aggregate_counts(events, ["item"]), on="item", how="left")
    own_user = rows.filter(pl.col("user") != 0).join(
        aggregate_counts(events.filter(pl.col("user") != 0), ["item", "user"]),
        on=["item", "user"],
        how="inner",
    )
    own_feed = rows.filter(pl.col("user") == 0).join(
        aggregate_counts(events.filter(pl.col("split") == split), ["item", "feed"]),
        on=["item", "feed"],
        how="inner",
    )
    own = pl.concat([own_user.select("row", *cols), own_feed.select("row", *cols)])
    return (
        total.select("row", *cols)
        .join(own, on="row", how="left", suffix="_own")
        .with_columns(
            [
                (pl.col(name) - pl.col(f"{name}_own").fill_null(0)).alias(name)
                for name in cols
            ]
        )
        .sort("row")
        .select(cols)
        .fill_null(0)
    )


def derive_within_feed(
    split: str, total_hist: np.ndarray, covis_invd20: np.ndarray
) -> dict[str, np.ndarray]:
    """Пересчитывает внутриленточные производные от it_hist_all_luo и seq_cv_invd20 точными ядрами ranker."""
    cand_off, n_cand, _, _ = feed_layout(read_feeds(split))
    hist_arr = np.ascontiguousarray(total_hist, dtype=np.float32)
    hist_rz = feed_rank_z(cand_off, n_cand, hist_arr)
    z_val = hist_rz[:, 1]
    zsl = (np.sign(z_val) * np.log1p(np.abs(z_val))).astype(np.float32)
    gap = (hist_arr - feed_max(cand_off, n_cand, hist_arr)).astype(np.float32)

    covis_arr = np.ascontiguousarray(covis_invd20, dtype=np.float32)
    covis_rzg = np.empty((len(covis_arr), 3), dtype=np.float32)
    rank_zscore_gap(cand_off, n_cand, covis_arr[:, None], covis_rzg)
    return {
        "it_hist_all_luo_rk": hist_rz[:, 0].copy(),
        "it_hist_all_luo_zsl": zsl,
        "it_hist_all_luo_gap": gap,
        "seq_cv_invd20_rk": covis_rzg[:, 0].copy(),
    }


def write_column(target_dir: Path, split: str, name: str, values: np.ndarray) -> None:
    """Заменяет симлинк в target_dir массивом нужной формы/типа и логирует сдвиг."""
    stored = np.load(BASE_CACHE / split / f"{name}.npy")
    out_path = target_dir / f"{name}.npy"
    if out_path.exists() or out_path.is_symlink():
        out_path.unlink()
    np.save(out_path, values.astype(stored.dtype).reshape(stored.shape))
    logger.info(
        "%s %-22s: mean %.4f -> %.4f",
        split,
        name,
        float(stored.mean()),
        float(values.mean()),
    )


def verify_k1_derivatives(split: str) -> None:
    """Сверяет формулы производных с эталоном BASE_CACHE при K=1 (должно совпадать до ~1e-6)."""
    base_hist = (
        np.load(BASE_CACHE / split / "it_hist_all_luo.npy")
        .astype(np.float32)
        .reshape(-1)
    )
    base_covis = (
        np.load(BASE_CACHE / split / "seq_cv_invd20.npy").astype(np.float32).reshape(-1)
    )
    derived = derive_within_feed(split, base_hist, base_covis)
    for name, values in derived.items():
        stored = (
            np.load(BASE_CACHE / split / f"{name}.npy").astype(np.float32).reshape(-1)
        )
        max_diff = float(np.abs(values - stored).max())
        logger.info("K=1 verify %s %-22s: max_diff=%.2e", split, name, max_diff)
        if max_diff > 1e-4:
            raise ValueError(
                f"K=1 расхождение для {split}/{name}: max_diff={max_diff:.2e}"
            )


def build_sync_cache() -> None:
    """Создаёт полный синхронизированный кэш OUT_ROOT и paths.toml для него."""
    events = load_snapshot_events()
    for split in SPLITS:
        verify_k1_derivatives(split)
        target_dir = OUT_ROOT / "feature_cache" / split
        target_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted((BASE_CACHE / split).glob("*.npy")):
            link = target_dir / src.name
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(src)

        extra = compute_other_users(split, events)
        updated_hist_all = np.empty(0, dtype=np.float32)
        for key in ("all", *[f"et{kind}" for kind in EVENT_TYPES]):
            col_name = f"it_hist_{key}_luo"
            base_vals = (
                np.load(BASE_CACHE / split / f"{col_name}.npy")
                .astype(np.float32)
                .reshape(-1)
            )
            add_vals = extra[key].to_numpy().astype(np.float32)
            updated = base_vals + (HIST_MULTIPLIER - 1) * add_vals
            write_column(target_dir, split, col_name, updated)
            if key == "all":
                updated_hist_all = updated

        covis_invd20 = np.empty(0, dtype=np.float32)
        for col_name in COVIS_COLS:
            k3_vals = (
                np.load(K3C3_CACHE / split / f"{col_name}.npy")
                .astype(np.float32)
                .reshape(-1)
            )
            write_column(target_dir, split, col_name, k3_vals)
            if col_name == "seq_cv_invd20":
                covis_invd20 = k3_vals

        derived = derive_within_feed(split, updated_hist_all, covis_invd20)
        for col_name, values in derived.items():
            write_column(target_dir, split, col_name, values)

    paths_text = (RANKER / "l4/paths_l4.toml").read_text()
    paths_text = paths_text.replace(
        'feature_cache = "artifacts/feature_cache"',
        f'feature_cache = "{OUT_ROOT}/feature_cache"',
    )
    paths_text = paths_text.replace(
        'runs = "artifacts/runs"',
        f'runs = "{OUT_ROOT}/runs"',
    )
    (OUT_ROOT / "paths.toml").write_text(paths_text)
    logger.info("SYNC_CACHE_DONE %s", OUT_ROOT)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    build_sync_cache()
