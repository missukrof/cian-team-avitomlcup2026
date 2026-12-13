"""Fast strict K=1 val_4d inference (with optional --zero-ist) from saved Zero-V3 EMA checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from train_zero_v3 import AnyRanker, build_ranker, predict_ab_avg
from zero_v3_data import HybridZeroSplit, LocalValEvaluator
from zero_v3_model import ZeroV3Config


LOGGER = logging.getLogger(__name__)


def _load_model_from_run(
    run_dir: Path, device: torch.device
) -> tuple[AnyRanker, ZeroV3Config, str]:
    """Load EMA model, ZeroV3Config, and architecture name from run_dir/ema.pt."""
    ckpt_path = run_dir / "ema.pt"
    ckpt: dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg: dict[str, Any] = ckpt["config"]
    valid_names = {fld.name for fld in fields(ZeroV3Config)}
    cfg = ZeroV3Config(
        **{key: val for key, val in raw_cfg.items() if key in valid_names}
    )

    raw_args = ckpt.get("args")
    if raw_args is None:
        raw_args = json.loads((run_dir / "args.json").read_text())
    arch = str(raw_args["arch"])
    model = build_ranker(arch, cfg)

    model.load_state_dict(ckpt["ema"], strict=True)
    model.to(device).eval()
    return model, cfg, arch


def _build_val_split(
    cfg: ZeroV3Config, device: torch.device, zero_ist: bool
) -> HybridZeroSplit:
    """Create strict K=1 val_4d split with optional zeroed ist array."""
    val_split = HybridZeroSplit(
        "val",
        device,
        hmax=256,
        emb_gpu=True,
        use_ab=cfg.use_ab,
        use_classic=cfg.use_classic,
        classic_k3=False,
        use_ist=cfg.use_ist,
        use_df=cfg.use_df,
        f5_mode="4d",
    )
    if zero_ist and val_split.ist is not None:
        val_split.ist = np.zeros_like(val_split.ist)
    return val_split


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dirs",
        required=True,
        help="Comma-separated run directories containing ema.pt",
    )
    parser.add_argument(
        "--zero-ist",
        action="store_true",
        help="Zero out val_split.ist for ist col5 shift diagnostic",
    )
    return parser.parse_args()


def main() -> None:
    """Run strict K=1 val_4d inference across saved runs and save val_ema_4d_k1[_ist0]_fr.npy."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    run_dirs = [Path(item.strip()) for item in args.run_dirs.split(",") if item.strip()]
    out_name = "val_ema_4d_k1_ist0_fr.npy" if args.zero_ist else "val_ema_4d_k1_fr.npy"
    mode_tag = "VAL_4D_K1_IST0" if args.zero_ist else "VAL_4D_K1"
    evaluator = LocalValEvaluator()

    cached_key: tuple[bool, bool, bool, bool] | None = None
    val_split: HybridZeroSplit | None = None

    for run_dir in run_dirs:
        started = time.time()
        model, cfg, arch = _load_model_from_run(run_dir, device)
        split_key = (cfg.use_ab, cfg.use_classic, cfg.use_ist, cfg.use_df)
        if val_split is None or split_key != cached_key:
            del val_split
            gc.collect()
            torch.cuda.empty_cache()
            val_split = _build_val_split(cfg, device, zero_ist=args.zero_ist)
            cached_key = split_key

        val_fr = predict_ab_avg(model, val_split)
        out_path = run_dir / out_name
        np.save(out_path, val_fr.astype(np.float32))
        met = evaluator.evaluate_fr(val_fr)

        delta_note = ""
        ref_path = run_dir / "val_ema_4d_fr.npy"
        if ref_path.exists():
            ref_fr = np.load(ref_path).astype(np.float32)
            ref_met = evaluator.evaluate_fr(ref_fr)
            clean_rows = evaluator.clean_rows
            corr_k3 = float(np.corrcoef(val_fr[clean_rows], ref_fr[clean_rows])[0, 1])
            delta_bp = (met["clean"] - ref_met["clean"]) * 1e4
            delta_note = f" | vs_4d={delta_bp:+.2f}bp r_4d={corr_k3:.5f}"

        LOGGER.info(
            "INFER %s %s (%s) | clean=%.5f (d1=%.5f d2=%.5f b3=%.5f mc15=%.5f ohc=%.5f) "
            "| r46a=%.4f R2_7=%.4f lawK=%+.2f add06=%+.2f±%.2f%s | saved=%s (%.1fs)",
            mode_tag,
            run_dir.name,
            arch,
            met["clean"],
            met["d1"],
            met["d2"],
            met["b3"],
            met["mcat15"],
            met["old_hc"],
            met["r_c46a"],
            met["r2_7"],
            met["law_k_e4"],
            met["add06_e4"],
            met["add06_se"],
            delta_note,
            out_path.name,
            time.time() - started,
        )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
