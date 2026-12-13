"""Скоры c36 (паблик 0.40178) и его частей на val и test для экспорта слоёв ансамбля c36 (30.11).

main — c36 до замены лент с будущим, zs — без дообучения на val; формулы как в fresh12/agy/build_subs.py (test) и
fresh12/val_h100/validate_all.py (val). Исторический скрипт экспорта (не участвует в reproduce.sh и 328-стадийном графе;
вспомогательные модули blend_utils / share_keys относились к исходному окружению экспорта).
"""

import hashlib
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import blend_utils
import build11
import numpy as np
import pandas as pd
import share_keys


logger = logging.getLogger(__name__)

HOME = Path("work")
CACHE = HOME / "fresh12_1126/agy/cache"
RANKER = HOME / "fresh12_1126/ranker/artifacts"
FINETUNED_POPULARITY = HOME / "fresh12_1126/agy/fresh_k3c3_sync/runs/predictions"
TRAINONLY_POPULARITY = RANKER / "runs/predictions"
K3_GENERATIONS = RANKER / "fresh_k3/runs/predictions"
G13_FINETUNED = HOME / "fresh12_1126/hv_scores"
C36 = HOME / "fresh12_1126/agy/subs/c36_fk3_f5pure5w85_pp5sync_w1820.parquet"
C10_VAL = HOME / "fresh11_1124/share_c10/c10_val.parquet"
NN_SOURCE = HOME / "fresh_1113/src"
OUTPUT = HOME / "fresh12_1126/share_c36"
FIRST_GENERATION = (
    "s_noenc_s951",
    "s_noenc_s952",
    "s_noenc_s953",
    "s_noenc_s954",
    "s_noenc_s955",
)
SECOND_GENERATION = ("s2_noenc_s971", "s2_noenc_s972")
THIRD_GENERATION = ("s3_noenc_s981",)
POPULARITY_POOL = (
    "p_noenc_s951",
    "p_noenc_s952",
    "p4_noenc_s993",
    "p4_noenc_s994",
    "p5_noenc_s1001",
)
FINETUNE_TAG = "n2cpv3s3"
TRAINONLY_TAG = "trainonly"
LEAK_GAMMA = 1.25
F5_STRENGTH = 0.85
NETWORK_BETA = 0.04
G13_WEIGHT = 0.18
POPULARITY_WEIGHT = 0.20
THIRD_SHARE = 0.4
VAL_ROWS = 1_389_971
TEST_ROWS = 2_904_806
MAX_REPRODUCTION_ERROR = 1e-5


@dataclass(frozen=True)
class Split:
    """Строки split в нашем порядке: ключи, раскладка лент, строки плоских массивов ranker, ленты с будущим."""

    name: str
    keys: pd.DataFrame
    layout: build11.Layout
    ranker_rows: np.ndarray
    future: np.ndarray


def load_split(name: str) -> Split:
    """val — плоский порядок fresh_1113, test — порядок test_v1_K (как кэш agy/cache и build11)."""
    keys = share_keys.flat_keys("val") if name == "val" else share_keys.build11_keys()
    layout = share_keys.split_layout(name)
    flat = RANKER / "data/flat" / name
    feeds = pd.read_parquet(
        flat / "feeds.parquet", columns=["fidx", "feed_id"]
    ).sort_values("fidx")
    ranker = pd.DataFrame(
        {
            "feed_id": feeds["feed_id"]
            .to_numpy()[np.load(flat / "cand_fidx.npy")]
            .astype(np.int32),
            "item_id": np.load(flat / "cand_item_id.npy").astype(np.int32),
            "ranker_row": np.arange(len(keys)),
        }
    )
    rows = keys.merge(
        ranker, on=["feed_id", "item_id"], how="left", validate="one_to_one"
    )["ranker_row"]
    if rows.isna().any():
        raise ValueError(f"{name}: строки ranker покрывают не все пары")
    future = np.load(build11.FLAT / f"leak/{name}_hasf.npy")[layout.feed_key]
    return Split(name, keys, layout, rows.to_numpy(dtype=np.int64), future)


def int_ranks(layout: build11.Layout, values: np.ndarray) -> np.ndarray:
    """Целый ранг внутри ленты (число меньших значений), как blend.int_ranks якоря."""
    ranks = np.empty(len(values), dtype=np.float64)
    for start, size in zip(layout.starts, layout.sizes):
        chunk = values[start : start + size]
        ranks[start : start + size] = np.searchsorted(
            np.sort(chunk), chunk, side="left"
        )
    return ranks


def anchor_z(split: Split, with_lift: bool) -> np.ndarray:
    """Якорь a6_new4d со слоями утечки: z целых рангов (база + флаги + 1.25 · (поправки + ext-lift))."""
    layers = {
        name: np.load(CACHE / f"{split.name}_layer_{name}.npy")
        for name in ("base", "flags", "adjustment")
    }
    leak = layers["adjustment"] + (
        np.load(CACHE / f"{split.name}_layer_lift.npy") if with_lift else 0.0
    )
    return split.layout.z(
        int_ranks(split.layout, layers["base"] + layers["flags"] + LEAK_GAMMA * leak)
    )


def c10_core(
    layout: build11.Layout, parts: dict[str, np.ndarray], anchor: np.ndarray
) -> np.ndarray:
    """Ядро c10: z(якорь + моя часть + 0.85 · f5corr + 0.04 · σ(якорь + моя часть) · три сети) в ленте."""
    base = anchor + parts["mine"]
    means = np.add.reduceat(base, layout.starts) / layout.sizes
    spread = np.sqrt(
        np.add.reduceat((base - means[layout.feed]) ** 2, layout.starts) / layout.sizes
    )
    networks = NETWORK_BETA * spread[layout.feed] * parts["nets"]
    return layout.z(base + F5_STRENGTH * parts["f5corr"] + networks)


def member_scores(split: Split, folder: Path, member: str, tag: str) -> np.ndarray:
    """Сырой прогноз ученика ranker в нашем порядке строк; дообученная ветка на val — вне фолда."""
    suffix = "val_oof" if split.name == "val" and tag == FINETUNE_TAG else split.name
    return np.load(folder / f"nn_{member}_{tag}_{suffix}.npy").astype(np.float64)[
        split.ranker_rows
    ]


def popularity_pool(split: Split, folder: Path, tag: str) -> np.ndarray:
    """Пул pp5 лёгких учеников popularity_light: z суммы z пяти учеников."""
    members = (
        split.layout.z(member_scores(split, folder, member, tag))
        for member in POPULARITY_POOL
    )
    return split.layout.z(sum(members, np.zeros(len(split.keys))))


def generations_pool(split: Split, tag: str) -> np.ndarray:
    """Пул g13f40 из кэша k 3: 0.6 · (0.5 · 951–955 + 0.5 · 971, 972) + 0.4 · 981, как hv_scores и hv_mix."""
    pools = [
        split.layout.z(
            np.mean(
                [
                    member_scores(split, K3_GENERATIONS, member, tag)
                    for member in generation
                ],
                axis=0,
            )
        )
        for generation in (FIRST_GENERATION, SECOND_GENERATION, THIRD_GENERATION)
    ]
    first_two = split.layout.z(0.5 * pools[0] + 0.5 * pools[1])
    return split.layout.z((1 - THIRD_SHARE) * first_two + THIRD_SHARE * pools[2])


def split_parts(split: Split) -> dict[str, np.ndarray]:
    """Части c36 на split, main и zs; на test ещё замена лент с будущим из c10 (0.3 · zA + 0.7 · моя часть)."""
    mine_file = "val_mine" if split.name == "val" else "test_z_mine"
    parts = {
        "mine": np.load(CACHE / f"{mine_file}.npy"),
        "f5corr": np.load(CACHE / f"{split.name}_f5corr_pure_5w.npy"),
        "nets": np.load(CACHE / f"{split.name}_networks.npy"),
        "anchor": anchor_z(split, with_lift=True),
    }
    parts["c10core"] = c10_core(split.layout, parts, parts["anchor"])
    parts["c10core_zs"] = c10_core(
        split.layout, parts, anchor_z(split, with_lift=False)
    )
    parts["g13"] = split.layout.z(
        blend_utils.aligned(
            split.keys, G13_FINETUNED / f"fk3_g13f40_{split.name}.parquet"
        )
    )
    parts["g13_zs"] = generations_pool(split, TRAINONLY_TAG)
    parts["ppool"] = popularity_pool(split, FINETUNED_POPULARITY, FINETUNE_TAG)
    parts["ppool_zs"] = popularity_pool(split, TRAINONLY_POPULARITY, TRAINONLY_TAG)
    parts["main"] = (
        parts["c10core"]
        + G13_WEIGHT * parts["g13"]
        + POPULARITY_WEIGHT * parts["ppool"]
    )
    parts["zs"] = (
        parts["c10core_zs"]
        + G13_WEIGHT * parts["g13_zs"]
        + POPULARITY_WEIGHT * parts["ppool_zs"]
    )
    parts["future_feed"] = split.future.astype(np.float64)
    if split.name == "test":
        anchor_g100 = split.layout.z(np.load(CACHE / "test_int_ranks_g100.npy"))
        future_mine = build11.FUTURE_MINE * parts["mine"]
        parts["future_override"] = (
            build11.FUTURE_ANCHOR * split.layout.z(anchor_g100) + future_mine
        )
    return parts


def check_parts(split: Split, parts: dict[str, np.ndarray]) -> None:
    """Сверки: ранги якоря с кэшем, пул учеников с fk3_g13f40, test — с отправленным c36, val — с c10_val 25.11."""
    rebuilt = generations_pool(split, FINETUNE_TAG)
    logger.info(
        "%s g13 rebuilt from k3 vs fk3_g13f40: max diff %.2e",
        split.name,
        np.abs(rebuilt - parts["g13"]).max(),
    )
    if split.name == "test":
        cached = split.layout.z(np.load(CACHE / "test_int_ranks_g125.npy"))
        logger.info(
            "test anchor ranks vs cache: max diff %.2e",
            np.abs(parts["anchor"] - cached).max(),
        )
        c36 = np.where(split.future, parts["future_override"], parts["main"])
        error = float(np.abs(c36 - blend_utils.aligned(split.keys, C36)).max())
        logger.info(
            "test main + future override vs submitted c36: max diff %.2e", error
        )
        if error > MAX_REPRODUCTION_ERROR:
            raise ValueError("c36 на test не воспроизведён")
        return
    layers = sum(
        np.load(CACHE / f"val_layer_{name}.npy")
        for name in ("base", "flags", "adjustment", "lift")
    )
    layout = split.layout
    c10 = (
        layout.z(layout.z(layout.z(layers)) + parts["mine"])
        + NETWORK_BETA * parts["nets"]
    )
    error = float(np.abs(c10 - blend_utils.aligned(split.keys, C10_VAL)).max())
    logger.info(
        "val layers: c10 vs c10_val of 25.11 (ext-lift out of fold): max diff %.2e",
        error,
    )
    if error > MAX_REPRODUCTION_ERROR:
        raise ValueError("слои val кэша не воспроизводят c10_val")


def report_ndcg(split: Split, parts: dict[str, np.ndarray]) -> None:
    """NDCG val нашей ndcg_np: все 14 423 ленты, чистые 14 306 (без утечки будущего) и их дни."""
    sys.path.insert(0, str(NN_SOURCE))
    from nn import ndcg_np  # noqa: PLC0415

    clicks = np.load(build11.FLAT / "val/c_target.npy").astype(np.float64)
    clean = np.load(build11.FLAT / "feat/val_clean_feed_mask.npy")
    days = (
        np.load(build11.FLAT / "val/ts.npy").astype(np.int64) + build11.MOSCOW_SHIFT
    ) // build11.SECONDS_PER_DAY
    second_day = days > days.min() + 1
    for name, score in parts.items():
        if name == "future_feed":
            continue
        per_feed = ndcg_np(score, clicks, split.layout.feed)
        logger.info(
            "val ndcg %-11s all %.6f clean %.6f d1 %.6f d2 %.6f",
            name,
            per_feed.mean(),
            per_feed[clean].mean(),
            per_feed[clean & ~second_day].mean(),
            per_feed[clean & second_day].mean(),
        )


def write(split: Split, parts: dict[str, np.ndarray]) -> None:
    """main и zs — в OUTPUT, остальные части — в OUTPUT/parts; parquet feed_id int32, item_id int32, score float32."""
    for name, score in parts.items():
        if not np.isfinite(score).all() or score.std() == 0:
            raise ValueError(f"{split.name}_{name}: NaN, inf или постоянный скор")
        folder = OUTPUT if name in ("main", "zs") else OUTPUT / "parts"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{split.name}_{name}.parquet"
        split.keys.assign(score=score.astype(np.float32)).to_parquet(path, index=False)
        logger.info(
            "written %s md5 %s", path, hashlib.md5(path.read_bytes()).hexdigest()
        )


def self_check() -> None:
    """Проверка эталонных ключей: val = val_keys_1125, test — 2 904 806 строк, без повторов, конечные, не постоянные."""
    ref_keys = pd.read_parquet(share_keys.REF_KEYS)
    expected = np.sort(
        ref_keys["feed_id"].to_numpy(np.int64) * (1 << 32)
        + ref_keys["item_id"].to_numpy(np.int64)
    )
    for path in sorted(OUTPUT.glob("*.parquet")) + sorted(
        (OUTPUT / "parts").glob("*.parquet")
    ):
        frame = pd.read_parquet(path)
        packed = np.sort(
            frame["feed_id"].to_numpy(np.int64) * (1 << 32)
            + frame["item_id"].to_numpy(np.int64)
        )
        score = frame["score"].to_numpy()
        valid = (
            np.isfinite(score).all() and score.std() > 0 and (np.diff(packed) > 0).all()
        )
        if path.name.startswith("val_"):
            valid = valid and np.array_equal(packed, expected)
        else:
            valid = valid and len(frame) == TEST_ROWS
        if not valid or list(frame.dtypes.astype(str)) != ["int32", "int32", "float32"]:
            raise ValueError(f"{path.name}: не проходит проверку")
        logger.info(
            "ok %-32s rows %d mean %.4f std %.4f",
            path.name,
            len(frame),
            score.mean(),
            score.std(),
        )


def main() -> None:
    if (
        hashlib.md5(share_keys.REF_KEYS.read_bytes()).hexdigest()
        != share_keys.REF_KEYS_MD5
    ):
        raise ValueError("md5 эталонных ключей изменился")
    for name, rows in (("val", VAL_ROWS), ("test", TEST_ROWS)):
        split = load_split(name)
        if len(split.keys) != rows:
            raise ValueError(f"{name}: {len(split.keys)} строк вместо {rows}")
        logger.info(
            "%s: %d rows, %d feeds with future",
            name,
            rows,
            int(split.future[split.layout.starts].sum()),
        )
        parts = split_parts(split)
        check_parts(split, parts)
        if name == "val":
            report_ndcg(split, parts)
        write(split, parts)
    self_check()
    logger.info("SHARE_C36_DONE")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    main()
