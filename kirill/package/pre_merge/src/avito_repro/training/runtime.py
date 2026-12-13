"""Isolation, random state and provenance for newly trained models."""

from pathlib import Path
import hashlib
import json
import os
import random
import shutil
import sys

REPO = Path(__file__).resolve().parents[3]


def digest(path):
    """Stream SHA256 without loading large artifacts into memory."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """Replace a JSON status file atomically so observers never read partial JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def contained(path, root):
    """Resolve symlinks before checking whether a path belongs to a run."""
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def validate_raw_embeddings(data):
    """Reject incomplete raw embedding copies before an expensive training stage."""
    import numpy as np

    for split in ["train", "val", "test"]:
        folder = Path(data) / split / "item_embeddings"
        meta = json.loads((folder / "data.meta").read_text())
        expected = int(np.prod(meta["shape"])) * np.dtype(meta["dtype"]).itemsize
        actual = (folder / "data.memmap").stat().st_size
        if expected != actual:
            raise ValueError(
                f"Incomplete {split} embedding file: expected {expected}, found {actual} bytes; full training refused"
            )


def seed_all(seed, strict=True):
    """Seed every supported generator and reject nondeterministic Torch operations."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(strict)
    return {
        "seed": seed,
        "strict_algorithms": strict,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": sys.version,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_capability": torch.cuda.get_device_capability()
        if torch.cuda.is_available()
        else None,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
    }


def random_state():
    """Capture global generators; per-loader NumPy Generators are saved separately."""
    import numpy as np
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else [],
    }


def restore_random_state(state):
    """Restore captured global generators before taking the next optimizer step."""
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["torch_cuda"]])


def install_checkpoint_provenance(work, stage, seed):
    """Capture RNG without changing numerical model state or reading old weights."""
    import torch
    from . import precision

    original = torch.save
    original_load = torch.load

    def save(payload, path, *args, **kwargs):
        if not isinstance(path, (str, Path)) or not contained(path, work):
            raise ValueError(
                "Checkpoint destination must be inside the isolated training directory"
            )
        if isinstance(payload, dict):
            payload = dict(payload)
            payload["repro_training"] = {
                "stage": stage,
                "run_id": json.loads((Path(work) / "plan.json").read_text()).get(
                    "run_id"
                )
                if (Path(work) / "plan.json").is_file()
                else None,
                "seed": seed,
                "rng": random_state(),
                "precision": precision.current(),
                "origin": "fresh training; not historical weight recovery",
            }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".writing")
        original(payload, tmp, *args, **kwargs)
        tmp.replace(path)

    torch.save = save

    def load(path, *args, **kwargs):
        if not isinstance(path, (str, Path)) or not contained(path, work):
            raise ValueError(
                "Training may load only checkpoints generated inside this run"
            )
        # Own checkpoints include Python/NumPy RNG, not just tensors.
        kwargs["weights_only"] = False
        return original_load(path, *args, **kwargs)

    torch.load = load


def materialize(work, data):
    """Copy source only; never import a cached prediction or a model artifact."""
    work, data = Path(work).resolve(), Path(data).resolve()
    if contained(work, data) or contained(data, work):
        raise ValueError("Raw data and generated training outputs must be disjoint")
    forbidden = [
        REPO,
        Path("work/avito_claude"),
        Path("work/avito_jupyter_bundle"),
    ]
    if any(contained(work, p) or contained(p, work) for p in forbidden):
        raise ValueError(
            "Use a new directory outside the repository and active projects"
        )
    if work.exists():
        raise FileExistsError(work)
    for split in ("train", "val", "test"):
        if not (data / split / "impressions").is_dir():
            raise FileNotFoundError(data / split / "impressions")
    project = work / "project"
    project.mkdir(parents=True)
    substitutions = {
        "work/avito_jupyter_bundle/work/data/competition": str(data),
        "work/tmp/avito_claude/packed": str(work / "packed"),
        "work/avito_claude": str(project),
        "~/avito_claude": str(project),
    }
    records = []
    source_root = REPO / "vendor/source_snapshot/avito_claude"
    for path in sorted(source_root.rglob("*.py")):
        if "pylib" in path.parts:
            continue
        rel = path.relative_to(source_root)
        text = path.read_text()
        for old, new in substitutions.items():
            text = text.replace(old, new)
        target = project / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        records.append(
            {
                "source": str(path.relative_to(REPO)),
                "source_sha256": digest(path),
                "materialized": str(target.relative_to(work)),
                "sha256": digest(target),
            }
        )
    # Only source code: these files contain class/function definitions, not trained parameters.
    upstream = REPO / "vendor/original/upstream_v11"
    for name in [
        "official_neural_baseline.py",
        "gpu_official_stream.py",
        "gpu_history_attention.py",
        "gpu_official_final_audit.py",
        "gpu_history_joint_adaptation.py",
        "ranker.py",
        "features_next.py",
        "build_item_priors.py",
    ]:
        source = upstream / name
        if not source.exists():
            raise FileNotFoundError(source)
        target = project / "upstream_v11" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        records.append(
            {
                "source": str(source.relative_to(REPO)),
                "source_sha256": digest(source),
                "materialized": str(target.relative_to(work)),
                "sha256": digest(target),
            }
        )
    for sub in ["runs", "logs", "ext", "research_claude/adj", "research_claude/subs"]:
        (project / sub).mkdir(parents=True, exist_ok=True)
    link = project / "upstream_v11/work/data/competition"
    link.parent.mkdir(parents=True)
    link.symlink_to(data, target_is_directory=True)
    write_json(
        work / "source_manifest.json",
        {
            "files": records,
            "substitutions": substitutions,
            "copied_models": 0,
            "copied_predictions": 0,
        },
    )
    return project
