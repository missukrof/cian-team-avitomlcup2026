"""One isolated stage; only pipeline.py launches workers."""

from pathlib import Path
import json
import os
import subprocess
import sys

from .runtime import (
    digest,
    install_checkpoint_provenance,
    random_state,
    seed_all,
    write_json,
)


from .source_adapters import (
    arguments as arguments,
    suppress_quality_metrics as suppress_quality_metrics,
    configured_source,
    future_adapter,
    execute_source,
    calibration,
    future_features,
    horizon_match,
    f5_buckets as f5_buckets,
)
from .inference import weight_inference, restore_future_model as restore_future_model
from . import bundle, contracts, precision


def refuse_active_claude_launchers(proc_root=Path("/proc")):
    """Read process metadata only; do not signal, pause or touch another job."""
    if sys.platform != "linux" or not proc_root.is_dir():
        return
    protected = [
        Path("work/avito_claude").resolve(),
        Path("work/tmp/avito_claude").resolve(),
    ]
    for proc in proc_root.iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            cwd = (proc / "cwd").resolve()
            cmd = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (OSError, PermissionError):
            continue
        if not (
            any(cwd.is_relative_to(root) for root in protected)
            or cwd.parts[-2:] == ("work", "avito_claude")
            or cwd.parts[-3:] == ("work", "tmp", "avito_claude")
        ):
            continue
        scripts = [Path(x).name for x in cmd if x.endswith((".py", ".sh"))]
        if scripts:
            raise RuntimeError(
                "Another active job or launcher is running; this training host is left untouched"
            )


def dispatch(work, folder, node):
    """Check host isolation, fix randomness, then execute exactly one stage."""
    project = work / "project"
    os.chdir(project)
    sys.path.insert(0, str(project))
    os.environ.update(node.get("environment", {}))
    kind = node["kind"]
    if sys.platform != "linux" and kind in ["calibration", "v11_tree"]:
        raise RuntimeError("No fitting on the workstation; use the isolated Linux host")
    refuse_active_claude_launchers()
    gpu = kind in [
        "configured_source",
        "future_adapter",
        "v11_neural",
        "weight_inference",
    ]
    if gpu:
        if sys.platform != "linux":
            raise RuntimeError(
                "Training on this workstation is disabled; use the isolated Linux GPU server"
            )
        check = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        if check.stdout.strip():
            raise RuntimeError(
                "GPU is occupied; no fit was launched and no other process was changed"
            )
    else:
        # CPU preprocessing can consume RAM and disk bandwidth too. Leave an active
        # GPU training host alone; CPU-only server_2 can still prepare raw data.
        if sys.platform == "linux":
            try:
                check = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                )
            except FileNotFoundError:
                check = None
            if check is not None and check.returncode == 0 and check.stdout.strip():
                raise RuntimeError(
                    "Training host is occupied; CPU preprocessing was not started"
                )
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    environment = seed_all(node["seed"])
    precision.apply(precision.profile_for(node))
    environment["precision"] = precision.current()
    os.environ["AVITO_STAGE_FOLDER"] = str(folder)
    if kind in ["calibration", "v11_tree"]:
        import lightgbm as lgb

        original_train = lgb.train

        def train(params, *args, **kwargs):
            params = dict(
                params,
                seed=node["seed"],
                feature_fraction_seed=node["seed"],
                bagging_seed=node["seed"],
                data_random_seed=node["seed"],
                deterministic=True,
                force_col_wise=True,
                num_threads=4,
            )
            return original_train(params, *args, **kwargs)

        lgb.train = train
        environment["lightgbm"] = lgb.__version__
        environment["lightgbm_explicit_seed"] = node["seed"]
    write_json(folder / "environment.json", environment)
    install_checkpoint_provenance(work, node["id"], node["seed"])
    import torch

    torch.save(
        {"initial_rng": random_state(), "seed": node["seed"]}, folder / "initial_rng.pt"
    )
    if kind == "raw_manifest":
        data = Path(json.loads((work / "plan.json").read_text())["data"])
        files = sorted(p for p in data.rglob("*") if p.is_file())
        write_json(
            work / "raw_manifest.json",
            {
                "files": [
                    {
                        "path": str(p.relative_to(data)),
                        "bytes": p.stat().st_size,
                        "sha256": digest(p),
                    }
                    for p in files
                ]
            },
        )
    elif kind == "source":
        execute_source(project / node["script"], node["argv"])
    elif kind == "configured_source":
        configured_source(project, node)
    elif kind == "future_adapter":
        future_adapter(project, node)
    elif kind == "calibration":
        calibration(project)
    elif kind == "future_features":
        future_features(project)
    elif kind == "horizon_match":
        horizon_match(project)
    elif kind == "weight_inference":
        weight_inference(work, project)
    elif kind.startswith("v11_"):
        from . import upstream

        getattr(upstream, kind)(work)
    elif kind == "assemble":
        data = Path(json.loads((work / "plan.json").read_text())["data"])
        raw = json.loads((work / "raw_manifest.json").read_text())
        for record in raw["files"]:
            path = data / record["path"]
            if (
                path.stat().st_size != record["bytes"]
                or digest(path) != record["sha256"]
            ):
                raise ValueError("Raw input changed during training: " + record["path"])
        __import__("blend")
        suppress_quality_metrics(project)
        cfg = bundle.recipe(
            work,
            "configs/"
            + (
                "t43_s42_h43w6.json"
                if node["target"] == "m43"
                else "s42_q41_h40w6_h42w6.json"
            ),
        )
        members = cfg["runs"]
        os.environ["ADD_RUNS"] = "".join(
            "," + r + ":" + str(w) for r, w in members if r.startswith("hm_")
        )
        os.environ["ADJ_DIR"] = "research_fable"
        execute_source(
            project / "research_claude/sub_leak_r.py",
            [json.dumps(cfg["cfg"]), "fresh_" + node["target"]],
        )
    else:
        raise ValueError(kind)


def main():
    """Run a stage and record changed outputs only after successful completion."""
    work, folder = map(lambda x: Path(x).resolve(), sys.argv[1:])
    node = json.loads((folder / "node.json").read_text())
    plan = json.loads((work / "plan.json").read_text())
    bundle.verify(work)
    dispatch(work, folder, node)
    write_json(folder / "precision_after.json", precision.current())
    contracts.certify(work, folder, node, plan)


if __name__ == "__main__":
    main()
