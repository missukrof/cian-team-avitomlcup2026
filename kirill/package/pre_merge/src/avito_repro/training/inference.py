"""Independent inference from newly saved weights; no fitting."""

import importlib.util
import json
import sys
import gc
from .runtime import digest, write_json
from . import precision


def restore_future_model(project, checkpoint, device="cuda"):
    """Restore the actual future-adapter architecture and its saved normalization."""
    import numpy as np
    import torch

    if "repro_training" not in checkpoint:
        raise ValueError("Missing newly trained checkpoint provenance")
    precision.apply(checkpoint["repro_training"]["precision"])
    path = project / "research_claude/ft_fut2.py"
    spec = importlib.util.spec_from_file_location("fresh_inference_module", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cfg, transform = checkpoint["base_args"], checkpoint["future_transform"]
    model = module.FutModel(
        module.build_model(cfg),
        len(transform["mean"]) + len(transform["nan_columns"]),
        checkpoint["adaptation"]["hidden"],
    ).to(device)
    raw = np.load(project / "research_claude/futX_test.npy")
    clip = float(transform.get("clip", 5.0))
    values = np.concatenate(
        [
            np.nan_to_num(
                np.clip((raw - transform["mean"]) / transform["std"], -clip, clip),
                nan=0.0,
            ),
            np.isnan(raw[:, transform["nan_columns"]]).astype(np.float32),
        ],
        1,
    ).astype(np.float32)
    split = module.Split("test", cfg.get("stats", False))
    module.G.update(
        cur="test",
        test=(
            torch.from_numpy(values).to(device),
            torch.from_numpy(np.asarray(split.c_off, np.int64)).to(device),
        ),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, split, module


def weight_inference(work, project):
    """Reload every final trained weight and independently reproduce its test scores."""
    import numpy as np
    import torch

    plan = json.loads((work / "plan.json").read_text())
    reports = []
    for node in plan["stages"]:
        if not node["id"].startswith("adapt:"):
            continue
        run = project / "runs" / node["config"]["run"]
        ck = torch.load(run / "model.pt", map_location="cpu")
        if "repro_training" not in ck:
            raise ValueError("Missing newly trained checkpoint provenance")
        saved_profile = ck["repro_training"]["precision"]
        precision.apply(saved_profile)
        path = project / node["script"]
        spec = importlib.util.spec_from_file_location("fresh_inference_module", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        if node["kind"] == "future_adapter":
            model, split, module = restore_future_model(project, ck)
        else:
            cfg = ck["args"]
            model = module.build_model(cfg).cuda()
            split = module.Split("test", cfg.get("stats", False))
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        score = module.predict(model, split, "cuda")
        expected = np.load(run / "test_scores.npy")
        if not np.array_equal(score, expected):
            raise ValueError(
                "Saved weights do not reproduce training inference: " + run.name
            )
        reports.append(
            {
                "run": run.name,
                "model_sha256": digest(run / "model.pt"),
                "rows": len(score),
                "all_values_exact": True,
            }
        )
        del model, ck, split, score, expected
        if node["kind"] == "future_adapter":
            module.G.clear()
        gc.collect()
        torch.cuda.empty_cache()
    from .upstream import verify_v11_inference

    precision.apply(precision.profile_for({"kind": "v11_neural"}))
    verify_v11_inference(work)
    write_json(
        project / "weight_inference.json",
        {
            "status": "ALL_FINAL_WEIGHTS_RELOADED_AND_VERIFIED",
            "members": reports,
            "archived_predictions_read": False,
        },
    )
