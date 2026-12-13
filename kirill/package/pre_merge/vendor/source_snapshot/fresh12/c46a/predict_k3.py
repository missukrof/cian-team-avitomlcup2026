"""Zero-retraining K=3 refreshed inference (cf_k3, covis2_k3, ist2_k3) for CADG V1 and TabR-Conv V2."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


LOGGER = logging.getLogger(__name__)
import os

C46A_ROOT = Path(os.environ.get("AVITO_C46A_ROOT", "work/fresh12_1126/c46a"))
DATA_ROOT = Path(os.environ.get("AVITO_FRESH_ROOT", "work/fresh_1113/data"))
K3_FEAT_ROOT = Path(os.environ.get("AVITO_K3_FEAT_ROOT", str(C46A_ROOT / "feat_k3")))
SRC_DIR = Path(__file__).resolve().parent
RUNS_ROOT = Path(os.environ.get("AVITO_C46A_RUNS", str(C46A_ROOT / "runs")))


def import_modules() -> tuple[Any, Any, Any]:
    """Import cadg_train, tabr_v2_train, and register k3 feature paths."""
    src_str = str(SRC_DIR)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    cadg_mod = importlib.import_module("cadg_train")
    tabr_mod = importlib.import_module("tabr_v2_train")
    base_module = cadg_mod.load_base_module()
    orig_fpath = base_module.fpath

    def k3_fpath(split_name: str, feat_key: str) -> str:
        if feat_key in ("covis2_k3", "ist2_k3", "ist2vt_k3"):
            return str(K3_FEAT_ROOT / f"{split_name}_{feat_key}.npy")
        return orig_fpath(split_name, feat_key)

    base_module.fpath = k3_fpath
    return cadg_mod, tabr_mod, base_module


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--arch", choices=("cadg", "tabr_conv"), default="cadg")
    parser.add_argument("--tags", default="ema,best")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--skip-vt", action="store_true")
    parser.add_argument("--d", type=int, default=384)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--nh", type=int, default=2)
    parser.add_argument("--nc", type=int, default=4)
    parser.add_argument("--drop", type=float, default=0.14)
    parser.add_argument("--hmax", type=int, default=256)
    parser.add_argument("--cf", action="store_true")
    parser.add_argument("--xf-norm", default="covis2,ist2c")
    parser.add_argument("--xf-vt", default="covis2,ist2vt")
    parser.add_argument("--xfr", default="stat27,f5w,prev2t,multigap")
    parser.add_argument("--f5w-drop", type=float, default=0.0)
    parser.add_argument("--budget", type=int, default=35000)
    parser.add_argument("--artifact-sync-dest", default="")
    return parser.parse_args()


def load_k3_split(
    cadg_mod: Any,
    base_module: Any,
    split_name: str,
    xf_str: str,
    args: argparse.Namespace,
    device: torch.device,
) -> Any:
    """Load val or test split with GPU unit-norm embeddings (required for TabrSinkRetrieval) and K=3 features."""
    use_emb_gpu = device.type == "cuda"
    split = base_module.Split(
        split_name,
        device,
        args.hmax,
        emb_gpu=use_emb_gpu,
        E2=None,
        cf=args.cf,
        xf=xf_str,
        xfr=args.xfr,
    )
    if args.cf:
        split.cfx = np.load(K3_FEAT_ROOT / f"{split_name}_cf_k3.npy", mmap_mode="r")
    cadg_mod.attach_split_extensions(split, split_name, None, None, None, 0.0)
    return split


def predict_on_device(
    base_module: Any, model: nn.Module, split: Any, device: torch.device, budget: int
) -> np.ndarray:
    """Predict 2D [click, pos] scores on either CPU (bfloat16 AVX-512) or CUDA."""
    model.eval()
    out = np.zeros((int(split.coff[-1]), 2), dtype=np.float32)
    batches = base_module.make_batches(
        split.M, split.H, split.hmax, budget, 512, False, None, ids=None
    )
    with torch.no_grad():
        for ids in batches:
            batch = split.to_dev(split.batch(ids))
            with torch.autocast(device.type, dtype=torch.bfloat16):
                scores = model(batch)
            out[batch["src"]] = scores[batch["cm"]].float().cpu().numpy()
    return out


def instantiate_ranker(
    arch: str,
    cadg_mod: Any,
    tabr_mod: Any,
    base_module: Any,
    args: argparse.Namespace,
    xf_names: list[str],
    xf_dims: list[int],
    xfr_dims: list[int],
    model_opt: dict[str, Any],
) -> nn.Module:
    """Build CADG or TabR-Conv ranker."""
    if arch == "cadg":
        return cadg_mod.build_cadg_ranker(
            base_module, args, xf_names, xf_dims, xfr_dims, model_opt
        )
    return tabr_mod.build_tabr_conv_ranker(
        cadg_mod, base_module, args, xf_names, xf_dims, xfr_dims, model_opt
    )


def main() -> None:
    """Predict val_k3 (norm), val_vt_k3 (STALE), and optionally test_k3 for requested checkpoints."""
    args = parse_args()
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    cadg_mod, tabr_mod, base_module = import_modules()
    device = torch.device(args.device)

    run_dir = RUNS_ROOT / args.run_name
    model_opt = {
        "kp": True,
        "pbias": True,
        "uprod": True,
        "itemmlp": True,
        "h2c": True,
        "f5w_drop": 0.0,
    }
    base_module.OPT.clear()
    base_module.OPT.update(model_opt)

    val_k3 = load_k3_split(cadg_mod, base_module, "val", args.xf_norm, args, device)
    clean_mask = np.load(DATA_ROOT / "feat/val_clean_feed_mask.npy").astype(bool)
    feed_idx = np.repeat(np.arange(val_k3.N), val_k3.M)
    targets = np.asarray(val_k3.tg, dtype=np.float64)

    xf_names = [x for x in args.xf_norm.split(",") if x]
    xf_dims = [arr.shape[1] for arr in val_k3.xfs]
    xfr_dims = [arr.shape[1] for arr in val_k3.xrs]
    model = instantiate_ranker(
        args.arch,
        cadg_mod,
        tabr_mod,
        base_module,
        args,
        xf_names,
        xf_dims,
        xfr_dims,
        model_opt,
    ).to(device)

    tag_list = [
        t.strip()
        for t in args.tags.split(",")
        if t.strip() and (run_dir / f"{t.strip()}.pt").exists()
    ]
    models_by_tag: dict[str, dict[str, torch.Tensor]] = {}
    for tag in tag_list:
        models_by_tag[tag] = torch.load(run_dir / f"{tag}.pt", map_location="cpu")[
            "model"
        ]

    val_preds: dict[str, np.ndarray] = {}
    for tag in tag_list:
        model.load_state_dict(models_by_tag[tag], strict=True)
        val_preds[tag] = base_module.predict(model, val_k3, budget=args.budget)
    del val_k3
    torch.cuda.empty_cache()

    vt_preds: dict[str, np.ndarray] = {}
    if not args.skip_vt:
        val_vt_k3 = load_k3_split(
            cadg_mod, base_module, "val", args.xf_vt, args, device
        )
        for tag in tag_list:
            model.load_state_dict(models_by_tag[tag], strict=True)
            vt_preds[tag] = base_module.predict(model, val_vt_k3, budget=args.budget)
        del val_vt_k3
        torch.cuda.empty_cache()

    test_preds: dict[str, np.ndarray] = {}
    if not args.val_only:
        test_k3 = load_k3_split(
            cadg_mod, base_module, "test", args.xf_norm, args, device
        )
        for tag in tag_list:
            model.load_state_dict(models_by_tag[tag], strict=True)
            test_preds[tag] = base_module.predict(model, test_k3, budget=args.budget)
        del test_k3
        torch.cuda.empty_cache()

    for tag in tag_list:
        p_val = val_preds[tag]
        nd_n = base_module.ndcg_np(p_val[:, 0].astype(np.float64), targets, feed_idx)
        rec: dict[str, Any] = {
            "tag": tag,
            "k3_norm_cln": round(float(nd_n[clean_mask].mean()), 5),
        }
        outputs: list[tuple[str, np.ndarray]] = [(f"val_pred_{tag}_k3.npy", p_val)]
        if tag in vt_preds:
            p_vt = vt_preds[tag]
            nd_s = base_module.ndcg_np(p_vt[:, 0].astype(np.float64), targets, feed_idx)
            rec["k3_vt_cln"] = round(float(nd_s[clean_mask].mean()), 5)
            outputs.append((f"val_pred_{tag}_vt_k3.npy", p_vt))
        LOGGER.info("K3_EVAL %s", json.dumps(rec))
        if tag in test_preds:
            outputs.append((f"test_pred_{tag}_k3.npy", test_preds[tag]))
        for suffix, arr in outputs:
            out_p = run_dir / suffix
            np.save(out_p, arr)
            cadg_mod.sync_artifact_noop(out_p, args.artifact_sync_dest, wait=False)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
    )
    main()
