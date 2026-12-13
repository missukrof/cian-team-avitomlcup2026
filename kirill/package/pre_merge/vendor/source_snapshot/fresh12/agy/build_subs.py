"""Сборка и проверка сабмитов (feed_id int32, item_id int32, score float32) из кэша agy/cache.

Поддерживает непрерывный якорь на test (исправление бага int_ranks), подмешивание ft_mine_fixed
в 6 голов full5 и подмешивание ppool3_f в пул ranker.
"""

import argparse
import hashlib
import logging
import sys
from pathlib import Path

import blend_utils
import build11
import numpy as np
import polars as pl
import share_keys
from scipy.stats import spearmanr


logger = logging.getLogger(__name__)

CACHE_DIR = Path("work/fresh12_1126/agy/cache")
FTMINE_DIR = Path("work/fresh12_1126/agy/ftmine_fixed")
SUBS_DIR = Path("work/fresh12_1126/agy/subs")
C24_REF = Path("work/fresh12_1126/subs/c24_g13f40_w25.parquet")
HV_ARTIFACTS = Path("work/fresh12_1126/ranker/artifacts")
AGY_HV_PREDS = Path("work/fresh12_1126/agy/hv_runs/predictions")
SYNC_HV_PREDS = Path("work/fresh12_1126/agy/fresh_k3c3_sync/runs/predictions")
FK3_G13_TEST = Path("work/fresh12_1126/hv_scores/fk3_g13f40_test.parquet")

S1_MEMBERS = (
    "s_noenc_s951",
    "s_noenc_s952",
    "s_noenc_s953",
    "s_noenc_s954",
    "s_noenc_s955",
)
S2_MEMBERS = ("s2_noenc_s971", "s2_noenc_s972")
S3_MEMBERS = ("s3_noenc_s981", "s3_noenc_s982")
S4_MEMBERS = ("s4_noenc_s991",)

PPOOL3_MEMBERS = (
    "p_noenc_s951",
    "p_noenc_s952",
    "p4_noenc_s993",
)
PPOOL4_MEMBERS = (
    *PPOOL3_MEMBERS,
    "p4_noenc_s994",
)
PPOOL5_MEMBERS = (
    *PPOOL4_MEMBERS,
    "p5_noenc_s1001",
)
PPOOL6_MEMBERS = (
    *PPOOL5_MEMBERS,
    "p5_noenc_s1002",
)
PPOOL_GEN45_MEMBERS = (
    "p4_noenc_s993",
    "p4_noenc_s994",
    "p5_noenc_s1001",
)
F5CORR_FILES = {
    "pure": "test_f5corr_pure.npy",
    "pure5w": "test_f5corr_pure_5w.npy",
    "b511": "test_f5corr_b511.npy",
    "xendcg": "test_f5corr_xendcg.npy",
}
PPOOL3_FILES = tuple(f"nn_{member}_n2cpv3s3_test.npy" for member in PPOOL3_MEMBERS)
PPOOL4_FILES = tuple(f"nn_{member}_n2cpv3s3_test.npy" for member in PPOOL4_MEMBERS)
FULL5_MEMBERS = (
    "full5_a:ema",
    "full5_a:best",
    "full5_b:ema",
    "full5_b:best",
    "full5_c:ema",
    "full5_c:best",
)
POOL_WEIGHT = 0.25
LEAK_GAMMA = 1.25


def load_test_cache() -> dict[str, np.ndarray]:
    """Загружает предвычисленные слои test в порядке build11 Layout."""
    names = (
        "test_layer_base",
        "test_layer_flags",
        "test_layer_adjustment",
        "test_layer_lift",
        "test_int_ranks_g100",
        "test_int_ranks_g125",
        "test_z_mine",
        "test_correction",
        "test_future",
        "test_networks",
        "test_g13",
    )
    return {name: np.load(CACHE_DIR / f"{name}.npy") for name in names}


def mix_c10_test(
    layout: build11.Layout,
    anchor_z: np.ndarray,
    z_mine: np.ndarray,
    correction: np.ndarray,
    networks: np.ndarray,
    future: np.ndarray,
    f5_lam: float = build11.F5_STRENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Формула c10 на test: смесь без будущего и итоговый скор с подменой future-лент."""
    base = anchor_z + z_mine
    means = np.add.reduceat(base, layout.starts) / layout.sizes
    spread = np.sqrt(
        np.add.reduceat((base - means[layout.feed]) ** 2, layout.starts) / layout.sizes
    )
    mixed = anchor_z + build11.MINE_WEIGHT * (z_mine + f5_lam * correction)
    mixed = mixed + share_keys.NETWORK_BETA * spread[layout.feed] * networks
    future_score = (
        build11.FUTURE_ANCHOR * layout.z(anchor_z) + build11.FUTURE_MINE * z_mine
    )
    return mixed, np.where(future, future_score, mixed)


def build_ftmine_test(
    layout: build11.Layout, share: float, use_fp32_only: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Собирает z_mine и f5_correction на test с заменой 6 голов full5 на ft_mine_fixed."""
    members = [
        item if ":" in item else f"{item}:best"
        for item in build11.MY_RUNS.read_text().strip().split(",")
    ]
    total = np.zeros(len(layout.feed), dtype=np.float64)
    for member in members:
        name, tag = member.split(":")
        folder = next(
            root / name for root in build11.RUN_ROOTS if (root / name).is_dir()
        )
        heads = np.load(folder / f"test_pred_{tag}.npy").astype(np.float64)
        original_z = layout.z(heads[:, 0] + build11.POSITION_HEAD * heads[:, 1])
        if member in FULL5_MEMBERS and share > 0.0:
            pred_file = "test_fp32.npy" if use_fp32_only else "test_ft.npy"
            tuned_raw = np.load(FTMINE_DIR / f"{name}_{tag}" / pred_file).astype(
                np.float64
            )
            tuned_z = layout.z(tuned_raw)
            member_z = layout.z(share * tuned_z + (1.0 - share) * original_z)
        else:
            member_z = original_z
        total = total + member_z
    mine_raw = layout.z(layout.z(total))
    z_mine = layout.z(build11.override_future(layout, mine_raw))
    correction = build11.f5_correction(layout, z_mine)
    return z_mine, correction


def _load_hv_branch_test(
    layout: build11.Layout,
    keys: pl.DataFrame,
    members: tuple[str, ...],
    pred_dir: Path,
    tag: str,
) -> np.ndarray:
    """Среднее z ветки tag указанных моделей ranker на test в порядке build11."""
    flat = HV_ARTIFACTS / "data/flat/test"
    feeds = pl.read_parquet(flat / "feeds.parquet", columns=["fidx", "feed_id"]).sort(
        "fidx"
    )
    feed_ids = (
        feeds["feed_id"].to_numpy()[np.load(flat / "cand_fidx.npy")].astype(np.int32)
    )
    item_ids = np.load(flat / "cand_item_id.npy").astype(np.int32)
    files = tuple(f"nn_{member}_{tag}_test.npy" for member in members)
    frame = pl.DataFrame(
        {
            "feed_id": feed_ids,
            "item_id": item_ids,
            **{
                filename: np.load(pred_dir / filename).astype(np.float64)
                for filename in files
            },
        }
    )
    ordered = (
        keys.with_row_index("row")
        .join(frame, on=["feed_id", "item_id"], how="left", validate="1:1")
        .sort("row")
    )
    for filename in files:
        if ordered[filename].null_count() > 0:
            raise ValueError(f"{filename}: пропуски при выравнивании на test")
    return layout.z(sum(layout.z(ordered[filename].to_numpy()) for filename in files))


def load_ppool_test(
    layout: build11.Layout, keys: pl.DataFrame, size: int = 3, mode: str = "f"
) -> np.ndarray:
    """Среднее z popularity-light учеников ranker на test (size 3/4/5/6/45, режимы f/t/nopop/fn50/tn50/sync/fsync50)."""
    member_map = {
        3: PPOOL3_MEMBERS,
        4: PPOOL4_MEMBERS,
        5: PPOOL5_MEMBERS,
        6: PPOOL6_MEMBERS,
        45: PPOOL_GEN45_MEMBERS,
    }
    members = member_map[size]
    pred_dir = HV_ARTIFACTS / "runs/predictions"
    if mode == "f":
        return _load_hv_branch_test(layout, keys, members, pred_dir, "n2cpv3s3")
    if mode == "sync":
        return _load_hv_branch_test(layout, keys, members, SYNC_HV_PREDS, "n2cpv3s3")
    if mode == "sync_hi":
        strong_names = ("p_noenc_s952", "p4_noenc_s994", "p5_noenc_s1001")
        regular_members = tuple(
            member for member in members if member not in strong_names
        )
        strong_members = tuple(member for member in members if member in strong_names)
        raw_regular = sum(
            _load_hv_branch_test(layout, keys, (member,), SYNC_HV_PREDS, "n2cpv3s3")
            for member in regular_members
        )
        raw_strong = sum(
            _load_hv_branch_test(layout, keys, (member,), SYNC_HV_PREDS, "n2cpv3s3")
            for member in strong_members
        )
        return layout.z(raw_regular + 1.5 * raw_strong)
    if mode == "fsync50":
        branch_f = _load_hv_branch_test(layout, keys, members, pred_dir, "n2cpv3s3")
        branch_s = _load_hv_branch_test(
            layout, keys, members, SYNC_HV_PREDS, "n2cpv3s3"
        )
        return layout.z(branch_f + branch_s)
    if mode == "t":
        return _load_hv_branch_test(layout, keys, members, pred_dir, "trainonly")
    if mode == "nopop":
        return _load_hv_branch_test(
            layout, keys, members, AGY_HV_PREDS, "n2cpv3s3_nopop"
        )
    if mode == "fn50":
        branch_f = _load_hv_branch_test(layout, keys, members, pred_dir, "n2cpv3s3")
        branch_n = _load_hv_branch_test(
            layout, keys, members, AGY_HV_PREDS, "n2cpv3s3_nopop"
        )
        return layout.z(branch_f + branch_n)
    if mode == "tn50":
        branch_t = _load_hv_branch_test(layout, keys, members, pred_dir, "trainonly")
        branch_n = _load_hv_branch_test(
            layout, keys, members, AGY_HV_PREDS, "n2cpv3s3_nopop"
        )
        return layout.z(branch_t + branch_n)
    raise ValueError(f"Неизвестный ppool mode: {mode}")


def load_sync_g13_test(
    layout: build11.Layout, keys: pl.DataFrame, mode: str
) -> np.ndarray:
    """Собирает синхронизированный g13 на test из fresh_k3c3_sync (sync8 = g13f40, sync10 = +s3_982/s4_991)."""
    spool5 = _load_hv_branch_test(layout, keys, S1_MEMBERS, SYNC_HV_PREDS, "n2cpv3s3")
    s2pool2 = _load_hv_branch_test(layout, keys, S2_MEMBERS, SYNC_HV_PREDS, "n2cpv3s3")
    g12m5f = layout.z(spool5 + s2pool2)
    if mode == "sync8":
        s3_981 = _load_hv_branch_test(
            layout, keys, ("s3_noenc_s981",), SYNC_HV_PREDS, "n2cpv3s3"
        )
        return layout.z(0.60 * g12m5f + 0.40 * s3_981)
    if mode == "sync10":
        s3_pool = _load_hv_branch_test(
            layout, keys, S3_MEMBERS, SYNC_HV_PREDS, "n2cpv3s3"
        )
        s4_991 = _load_hv_branch_test(
            layout, keys, S4_MEMBERS, SYNC_HV_PREDS, "n2cpv3s3"
        )
        return layout.z(0.50 * g12m5f + 0.30 * s3_pool + 0.20 * s4_991)
    if mode == "sync10eq":
        all10 = (*S1_MEMBERS, *S2_MEMBERS, *S3_MEMBERS, *S4_MEMBERS)
        return _load_hv_branch_test(layout, keys, all10, SYNC_HV_PREDS, "n2cpv3s3")
    raise ValueError(f"Неизвестный g13 sync mode: {mode}")


def verify_and_write(
    name: str,
    layout: build11.Layout,
    scores: np.ndarray,
    c24_ref: np.ndarray,
    future: np.ndarray,
) -> Path:
    """Проверяет сабмит на NaN, дубликатность против c24, формат sample_submission и пишет parquet."""
    if not np.isfinite(scores).all():
        raise ValueError(f"{name}: обнаружены NaN/inf")
    non_future = ~future.astype(bool)
    pearson = float(np.corrcoef(scores[non_future], c24_ref[non_future])[0, 1])
    spearman = float(spearmanr(scores[non_future], c24_ref[non_future]).statistic)
    top_new = np.array(
        [scores[st : st + sz].argmax() for st, sz in zip(layout.starts, layout.sizes)]
    )
    top_ref = np.array(
        [c24_ref[st : st + sz].argmax() for st, sz in zip(layout.starts, layout.sizes)]
    )
    nf_feeds = ~future[layout.starts].astype(bool)
    top1_diff = float((top_new[nf_feeds] != top_ref[nf_feeds]).mean())
    logger.info(
        "%s vs c24 (non-future): pearson=%.6f spearman=%.6f top1_changed=%.4f (%d/%d)",
        name,
        pearson,
        spearman,
        top1_diff,
        int((top_new[nf_feeds] != top_ref[nf_feeds]).sum()),
        int(nf_feeds.sum()),
    )
    if spearman >= 0.999995 or top1_diff < 0.005:
        raise ValueError(
            f"{name}: слишком близко к c24 (Spearman={spearman:.6f}, top1_diff={top1_diff:.4f})"
        )
    build11.OUTPUT = SUBS_DIR
    out_path = build11.write(name, layout, scores)
    md5_hex = hashlib.md5(out_path.read_bytes()).hexdigest()
    written = pl.read_parquet(out_path)
    logger.info(
        "VERIFIED %s: rows=%d cols=%s dtypes=%s nulls=%d md5=%s",
        out_path,
        written.height,
        written.columns,
        [str(dtype) for dtype in written.dtypes],
        int(written["score"].null_count()),
        md5_hex,
    )
    return out_path


def compute_anchor_z(
    layout: build11.Layout,
    cached: dict[str, np.ndarray],
    gamma: float,
    use_int_ranks: bool,
    anchor_clip: float,
) -> np.ndarray:
    """Строит z-оценку якоря на test: точный int_ranks из кэша или непрерывный/переранжированный слой."""
    if use_int_ranks and abs(gamma - LEAK_GAMMA) < 1e-9:
        anchor_z = layout.z(cached["test_int_ranks_g125"])
    else:
        raw_anchor = (
            cached["test_layer_base"]
            + cached["test_layer_flags"]
            + gamma * (cached["test_layer_adjustment"] + cached["test_layer_lift"])
        )
        if use_int_ranks:
            ranked = np.empty_like(raw_anchor)
            for start, size in zip(layout.starts, layout.sizes):
                chunk = raw_anchor[start : start + size]
                ranked[start : start + size] = np.searchsorted(
                    np.sort(chunk), chunk, side="left"
                )
            anchor_z = layout.z(ranked)
        else:
            anchor_z = layout.z(raw_anchor)
    if anchor_clip > 0.0:
        anchor_z = layout.z(np.clip(anchor_z, -anchor_clip, anchor_clip))
    return anchor_z


def build_variant(
    variant: str,
    ft_share: float,
    ppool_alpha: float,
    anchor_clip: float,
    pool_weight: float,
    gamma: float,
    use_int_ranks: bool,
    extra_pool_parquet: str,
    extra_pool_alpha: float,
    ppool_size: int,
    w_g13: float,
    w_ppool: float,
    f5corr_mode: str = "old",
    f5_lam: float = build11.F5_STRENGTH,
    use_fk3_g13: bool = False,
    g13_mode: str = "",
    ppool_mode: str = "f",
) -> None:
    """Собирает выбранный вариант сабмита поверх проверенного кэша."""
    layout = build11.load_layout()
    keys_pd = share_keys.build11_keys()
    keys_pl = pl.from_pandas(keys_pd[["feed_id", "item_id"]].astype(np.int32))
    cached = load_test_cache()
    future = cached["test_future"]

    _, c10_ref = mix_c10_test(
        layout,
        layout.z(cached["test_int_ranks_g100"]),
        cached["test_z_mine"],
        cached["test_correction"],
        cached["test_networks"],
        future,
    )
    mixed_c24, _ = mix_c10_test(
        layout,
        layout.z(cached["test_int_ranks_g125"]),
        cached["test_z_mine"],
        cached["test_correction"],
        cached["test_networks"],
        future,
    )
    c24_check = np.where(
        future, c10_ref, layout.z(mixed_c24) + POOL_WEIGHT * cached["test_g13"]
    )
    c24_ref = blend_utils.aligned(keys_pd, C24_REF)
    repro_diff = float(np.abs(c24_check - c24_ref).max())
    logger.info("c24 reproduction check: max_diff=%.2e", repro_diff)
    if repro_diff > 1e-5:
        raise ValueError(f"Кэш не воспроизводит c24: max_diff={repro_diff:.2e}")

    anchor_z = compute_anchor_z(layout, cached, gamma, use_int_ranks, anchor_clip)

    if ft_share > 0.0:
        logger.info(
            "Building ft_mine_fixed test predictions with share=%.2f...", ft_share
        )
        z_mine, correction = build_ftmine_test(layout, share=ft_share)
    else:
        z_mine = cached["test_z_mine"]
        if f5corr_mode in F5CORR_FILES:
            correction = np.load(CACHE_DIR / F5CORR_FILES[f5corr_mode])
        elif f5corr_mode == "mix_pf4":
            correction = 0.5 * (
                np.load(CACHE_DIR / "test_f5corr_pure.npy")
                + np.load(CACHE_DIR / "test_f5corr_v2_f4_28.npy")
            )
        elif f5corr_mode == "mix_5w_b511":
            p5_t = np.load(CACHE_DIR / "test_f5corr_pure_5w.npy")
            b_t = np.load(CACHE_DIR / "test_f5corr_b511.npy")
            scale = float(np.load(CACHE_DIR / "val_f5corr_pure_5w.npy").std()) / float(
                np.load(CACHE_DIR / "val_f5corr_b511.npy").std()
            )
            correction = 0.5 * (p5_t + b_t * scale)
        elif f5corr_mode == "mix_5w_xe":
            p5_t = np.load(CACHE_DIR / "test_f5corr_pure_5w.npy")
            xe_t = np.load(CACHE_DIR / "test_f5corr_xendcg.npy")
            scale = float(np.load(CACHE_DIR / "val_f5corr_pure_5w.npy").std()) / float(
                np.load(CACHE_DIR / "val_f5corr_xendcg.npy").std()
            )
            correction = 0.5 * (p5_t + xe_t * scale)
        elif f5corr_mode == "mix_5w_b511_xe":
            p5_v_std = float(np.load(CACHE_DIR / "val_f5corr_pure_5w.npy").std())
            p5_t = np.load(CACHE_DIR / "test_f5corr_pure_5w.npy")
            b_t = np.load(CACHE_DIR / "test_f5corr_b511.npy") * (
                p5_v_std / float(np.load(CACHE_DIR / "val_f5corr_b511.npy").std())
            )
            xe_t = np.load(CACHE_DIR / "test_f5corr_xendcg.npy") * (
                p5_v_std / float(np.load(CACHE_DIR / "val_f5corr_xendcg.npy").std())
            )
            correction = (p5_t + b_t + xe_t) / 3.0
        else:
            correction = cached["test_correction"]

    mixed, _ = mix_c10_test(
        layout,
        anchor_z,
        z_mine,
        correction,
        cached["test_networks"],
        future,
        f5_lam=f5_lam,
    )
    effective_g13_mode = g13_mode or ("fk3" if use_fk3_g13 else "orig")
    if effective_g13_mode == "orig":
        g13_z = cached["test_g13"]
    elif effective_g13_mode == "fk3":
        g13_z = layout.z(blend_utils.aligned(keys_pd, FK3_G13_TEST))
    elif effective_g13_mode == "fk3_sync8":
        fk3_z = layout.z(blend_utils.aligned(keys_pd, FK3_G13_TEST))
        sync8_z = load_sync_g13_test(layout, keys_pl, "sync8")
        g13_z = layout.z(fk3_z + sync8_z)
    else:
        g13_z = load_sync_g13_test(layout, keys_pl, effective_g13_mode)
    if w_ppool > 0.0:
        logger.info(
            "Direct additive mode: %.2f*%s + %.2f*ppool%d_%s (f5=%s*%.3f)",
            w_g13,
            effective_g13_mode,
            w_ppool,
            ppool_size,
            ppool_mode,
            f5corr_mode,
            f5_lam,
        )
        ppool_z = load_ppool_test(layout, keys_pl, size=ppool_size, mode=ppool_mode)
        non_future_score = layout.z(mixed) + w_g13 * g13_z + w_ppool * ppool_z
    else:
        pool_z = g13_z
        if ppool_alpha > 0.0:
            logger.info(
                "Mixing ppool%d_%s with alpha=%.2f...",
                ppool_size,
                ppool_mode,
                ppool_alpha,
            )
            ppool_z = load_ppool_test(layout, keys_pl, size=ppool_size, mode=ppool_mode)
            pool_z = layout.z((1.0 - ppool_alpha) * pool_z + ppool_alpha * ppool_z)
        if extra_pool_parquet and extra_pool_alpha > 0.0:
            logger.info(
                "Mixing %s with alpha=%.2f...", extra_pool_parquet, extra_pool_alpha
            )
            extra_z = layout.z(blend_utils.aligned(keys_pd, Path(extra_pool_parquet)))
            pool_z = layout.z(
                (1.0 - extra_pool_alpha) * pool_z + extra_pool_alpha * extra_z
            )
        non_future_score = layout.z(mixed) + pool_weight * pool_z

    scores = np.where(future, c10_ref, non_future_score)
    verify_and_write(variant, layout, scores, c24_ref, future)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="Имя выходного файла без .parquet")
    parser.add_argument(
        "--ft-share",
        type=float,
        default=0.0,
        help="Доля ft_mine_fixed в 6 головах full5 (0..1)",
    )
    parser.add_argument(
        "--ppool-alpha",
        type=float,
        default=0.0,
        help="Доля ppool внутри пула ranker (0..1)",
    )
    parser.add_argument(
        "--ppool-size",
        type=int,
        default=3,
        choices=(3, 4, 5, 6, 45),
        help="Состав ppool (3, 4, 5, 6 или 45 = gen4-5)",
    )
    parser.add_argument(
        "--ppool-mode",
        type=str,
        default="f",
        choices=("f", "t", "nopop", "fn50", "tn50", "sync", "sync_hi", "fsync50"),
        help="Режим веток ppool (f, t, nopop, fn50, tn50, sync, sync_hi, fsync50)",
    )
    parser.add_argument(
        "--w-g13", type=float, default=0.0, help="Прямой вес g13 в аддитивном режиме"
    )
    parser.add_argument(
        "--w-ppool",
        type=float,
        default=0.0,
        help="Прямой вес ppool в аддитивном режиме",
    )
    parser.add_argument(
        "--use-fk3-g13",
        action="store_true",
        help="Использовать освежённый fk3_g13f40 вместо g13f40",
    )
    parser.add_argument(
        "--g13-mode",
        type=str,
        default="",
        choices=("", "orig", "fk3", "sync8", "fk3_sync8", "sync10", "sync10eq"),
        help="Режим пула full_view (orig, fk3, sync8, fk3_sync8, sync10, sync10eq)",
    )
    parser.add_argument(
        "--f5corr-mode",
        type=str,
        default="old",
        choices=(
            "old",
            "pure",
            "pure5w",
            "mix_pf4",
            "b511",
            "xendcg",
            "mix_5w_b511",
            "mix_5w_xe",
            "mix_5w_b511_xe",
        ),
        help="Версия f5_correction (old, pure, pure5w, b511, xendcg, mix_*)",
    )
    parser.add_argument(
        "--f5-lam",
        type=float,
        default=build11.F5_STRENGTH,
        help="Сила f5_correction в mine",
    )
    parser.add_argument(
        "--anchor-clip",
        type=float,
        default=0.0,
        help="Клиппинг z(якоря), 0 = без клиппинга",
    )
    parser.add_argument(
        "--pool-weight", type=float, default=POOL_WEIGHT, help="Вес пула ranker"
    )
    parser.add_argument(
        "--gamma", type=float, default=LEAK_GAMMA, help="Множитель слоёв утечки якоря"
    )
    parser.add_argument(
        "--use-int-ranks",
        action="store_true",
        help="Использовать точный int_ranks якорь c24",
    )
    parser.add_argument(
        "--extra-pool-parquet",
        type=str,
        default="",
        help="Дополнительный parquet пула ranker",
    )
    parser.add_argument(
        "--extra-pool-alpha",
        type=float,
        default=0.0,
        help="Доля дополнительного пула (0..1)",
    )
    parsed = parser.parse_args()
    build_variant(
        variant=parsed.name,
        ft_share=parsed.ft_share,
        ppool_alpha=parsed.ppool_alpha,
        anchor_clip=parsed.anchor_clip,
        pool_weight=parsed.pool_weight,
        gamma=parsed.gamma,
        use_int_ranks=parsed.use_int_ranks,
        extra_pool_parquet=parsed.extra_pool_parquet,
        extra_pool_alpha=parsed.extra_pool_alpha,
        ppool_size=parsed.ppool_size,
        w_g13=parsed.w_g13,
        w_ppool=parsed.w_ppool,
        f5corr_mode=parsed.f5corr_mode,
        f5_lam=parsed.f5_lam,
        use_fk3_g13=parsed.use_fk3_g13,
        g13_mode=parsed.g13_mode,
        ppool_mode=parsed.ppool_mode,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    main()
