"""Audited adapters for frozen legacy trainers; numerical recipes stay unchanged."""

from pathlib import Path
import argparse
import ast
import gc
import importlib.util
import os
import runpy
import sys

from .runtime import (
    digest,
    random_state,
    write_json,
)


def parser_for(path):
    # Read argparse declarations without importing a training module.
    """Read supported CLI options using AST; importing old scripts could start work."""
    parser = argparse.ArgumentParser(add_help=False)
    for node in ast.walk(ast.parse(Path(path).read_text())):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            if not all(
                isinstance(x, ast.Constant) and isinstance(x.value, str)
                for x in node.args
            ):
                continue
            names = [x.value for x in node.args]
            kw = {}
            for k in node.keywords:
                if k.arg in ["action", "default", "choices", "required", "dest"]:
                    try:
                        kw[k.arg] = ast.literal_eval(k.value)
                    except (ValueError, TypeError):
                        pass
                elif k.arg == "type" and isinstance(k.value, ast.Name):
                    kw["type"] = {"int": int, "float": float, "str": str}.get(
                        k.value.id, str
                    )
            parser.add_argument(*names, **kw)
    return parser


def arguments(path, cfg):
    """Translate a fixed recipe into the captured trainer's validated CLI."""
    parser = parser_for(path)
    known = {a.dest for a in parser._actions}
    allowed = {
        "compile": False,
        "compile_layers": False,
        "resume": False,
        "local_only": True,
    }
    if Path(path).name in {
        "overnight.py",
        "overnight2.py",
        "overnight2p.py",
        "overnight_t4.py",
        "fable_overnight3p.py",
        "cl_overnight3p.py",
        "cl_overnight3p_cmlm.py",
        "cmlm_overnight3p.py",
    }:
        allowed.update(
            arch="unified", dropout=0.1, stats=True, head="dcn", attn_dropout=0.0
        )
    for key in cfg.keys() - known:
        if key not in allowed or cfg[key] != allowed[key]:
            raise ValueError("Unknown/unsupported recipe parameter: " + key)
    result = []
    for action in parser._actions:
        key = action.dest
        if key not in cfg or cfg[key] is None:
            continue
        value = cfg[key]
        option = action.option_strings[-1]
        if isinstance(action, argparse._StoreTrueAction):
            if value:
                result.append(option)
        elif isinstance(action, argparse._StoreFalseAction):
            if not value:
                result.append(option)
        else:
            result.extend([option, str(value)])
    effective = vars(parser.parse_args(result))
    folder = os.environ.get("AVITO_STAGE_FOLDER")
    if folder:
        write_json(
            Path(folder) / "effective_config.json",
            {
                "requested": cfg,
                "effective": effective,
                "adapter_metadata": {k: cfg[k] for k in cfg.keys() - known},
                "argv": result,
            },
        )
    return result


def execute_source(path, argv=(), text=None):
    """Execute a copied source in this stage; optional text is a bounded source adapter."""
    folder = os.environ.get("AVITO_STAGE_FOLDER")
    if folder:
        payload = text if text is not None else Path(path).read_text()
        from .bundle import fingerprint

        tag = fingerprint({"source": payload, "argv": list(argv)})
        target = Path(folder) / "executed_sources" / (tag + ".py")
        target.parent.mkdir(exist_ok=True)
        target.write_text(payload)
        write_json(
            target.with_suffix(".json"),
            {
                "original_sha256": digest(path),
                "executed_sha256": digest(target),
                "argv": list(argv),
            },
        )
    sys.argv = [str(path), *argv]
    if text is None:
        runpy.run_path(str(path), run_name="__main__")
    else:
        exec(
            compile(text, str(path), "exec"),
            {"__name__": "__main__", "__file__": str(path)},
        )


def suppress_quality_metrics(project):
    """Do not reevaluate the old holdout or select models during reproduction."""
    import numpy as np

    def not_evaluated(split, scores):
        return {
            "val_all": 0.0,
            "val_codex_tune": 0.0,
            "val_early": 0.0,
            "val_late": 0.0,
            "quality_evaluation_disabled": True,
        }, np.zeros(len(split))

    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if (
            path
            and Path(path).resolve().is_relative_to(project)
            and hasattr(module, "evaluate")
        ):
            module.evaluate = not_evaluated
    return not_evaluated


def configured_source(project, node):
    """Run one captured recipe with historical quality selection disabled."""
    path = project / node["script"]
    spec = importlib.util.spec_from_file_location("fresh_configured_stage", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # The source module need not be globally importable, but its imported T module is.
    callback = suppress_quality_metrics(project)
    if hasattr(module, "evaluate"):
        module.evaluate = callback
    sys.argv = [str(path), *arguments(path, node["config"])]
    module.main()


def future_adapter(project, node):
    """Original fitting arithmetic; add checkpoints for both OOF fits and the final fit."""
    import numpy as np
    import torch

    path = project / node["script"]
    spec = importlib.util.spec_from_file_location("fresh_ft_fut2", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.evaluate = suppress_quality_metrics(project)
    original = module.tune
    parent = project / "runs" / node["config"]["src"] / "model.pt"
    ck = torch.load(parent, map_location="cpu", weights_only=False)
    if "repro_training" not in ck:
        raise ValueError("Parent checkpoint has no fresh-training provenance")
    folder = project / "runs" / node["config"]["run"]
    counter = 0

    def tune(model, va, feeds, args, seed):
        nonlocal counter
        before = random_state()
        result = original(model, va, feeds, args, seed)
        label = ["oof_train_early", "oof_train_late", "full_val"][counter]
        counter += 1
        ref = np.load(project / "research_claude/futX_val.npy", mmap_mode="r")
        test = np.load(project / "research_claude/futX_test.npy", mmap_mode="r")
        nan_columns = [
            i
            for i in range(ref.shape[1])
            if np.isnan(ref[:, i]).any() or np.isnan(test[:, i]).any()
        ]
        payload = {
            "state_dict": result.state_dict(),
            "base_args": ck["args"],
            "adaptation": vars(args),
            "fit_role": label,
            "fit_feed_indices": np.asarray(feeds),
            "parent_sha256": digest(parent),
            "rng_before_fit": before,
            "rng_after_fit": random_state(),
            "future_transform": {
                "mean": np.nanmean(ref, 0),
                "std": np.nanstd(ref, 0) + 1e-6,
                "nan_columns": nan_columns,
                "clip": 5.0,
            },
            "source_sha256": digest(path),
        }
        torch.save(
            payload, folder / ("model.pt" if label == "full_val" else label + ".pt")
        )
        return result

    module.tune = tune
    sys.argv = [str(path), *arguments(path, node["config"])]
    module.main()
    if counter != 3 or not (folder / "model.pt").is_file():
        raise RuntimeError("All three adaptations must be trained and saved")


def calibration(project):
    # Historical training windows, tree counts and sampling remain fixed.
    # Remove only the exploratory score/weight searches AFTER outputs were saved.
    """Train the three fixed temporal tree corrections, then compute f5 buckets."""
    for version in [3, 4, 5]:
        path = project / f"research_fable/leak_train{version}.py"
        text = path.read_text()
        marker = "nf = len(va);" if "nf = len(va);" in text else "nf = len(va)\n"
        if marker not in text:
            raise ValueError("Unrecognized calibration source boundary")
        text = text.split(marker)[0]
        execute_source(path, text=text)
        for suffix in ["adj_val.npy", "adj_test.npy", "X_val.npy", "hasfut_test.npy"]:
            if not (project / f"research_fable/leak{version}_{suffix}").is_file():
                raise FileNotFoundError(suffix)
        gc.collect()
    f5_buckets(project)


def f5_buckets(project):
    # Only the deterministic input-feature part of f5_ext; do not rerun its old model grid.
    """Extract only input transformations from the frozen research script."""
    path = project / "research_fable/f5_ext.py"
    text = path.read_text()
    start = text.index("sch = pq.read_schema")
    end = text.index("b6 = np.where")
    prefix = """import glob, json, os, sys, time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
import blend as B
from train_nn import Split
DATA=B.DATA
va=Split('val')
def log(*args): print(*args,flush=True)
"""
    tail = "\nnp.save('research_fable/f5_bucket_ext_val.npy', bE_v)\nnp.save('research_fable/f5_bucket_ext_test.npy', bE_t)\n"
    execute_source(path, text=prefix + text[start:end] + tail)


def future_features(project):
    """Rebuild future-event inputs from supplied data, never from saved predictions."""
    path = project / "research_claude/fut_X.py"
    # The original comparison against an existing feature cache is diagnostic only.
    text = "\n".join(
        line
        for line in path.read_text().splitlines()
        if not line.startswith('ref = np.load("research_fable/leak4_X_val.npy")')
    )
    execute_source(path, text=text)
    execute_source(project / "research_claude/fut_X_h.py")


def horizon_match(project):
    """Match val horizon frequencies to test inputs with a fixed random generator."""
    import numpy as np
    from train_nn_v10 import Split

    va, te = Split("val"), Split("test")
    hs = np.array([1, 3, 6, 12, 24, 48, 72])
    ts = np.repeat(np.asarray(te.a["timestamp"], np.int64), te.n_cand)
    horizon = (ts.max() - ts) / 3600.0
    idx = np.searchsorted(hs, horizon, side="right") - 1
    idx = np.where(horizon >= 96, len(hs), np.maximum(idx, 0))
    # Equivalent data-derived contract; no dependency on another run's result.json.
    p = np.bincount(idx, minlength=8)[:7].astype(float)
    p /= p.sum()
    version = np.random.default_rng(12345).choice(7, size=len(va), p=p)
    row_version = np.repeat(version, va.n_cand)
    manifest = []
    for run in sorted((project / "runs").glob("fut2full_*")):
        output = run.with_name("hm_" + run.name)
        output.mkdir()
        stack = np.stack([np.load(run / f"val_scores_h{h}.npy") for h in hs])
        np.save(
            output / "val_scores.npy", stack[row_version, np.arange(len(row_version))]
        )
        # Copy the newly computed result only; the immutable archival bundle is never read.
        (output / "test_scores.npy").symlink_to(run / "test_scores.npy")
        manifest.append(run.name)
    write_json(
        project / "horizon_training.json",
        {
            "runs": manifest,
            "probabilities": p.tolist(),
            "seed": 12345,
            "source": "raw test timestamps",
        },
    )
