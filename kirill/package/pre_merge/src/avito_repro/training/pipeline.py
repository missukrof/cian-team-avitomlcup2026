"""Explicit training graph. Planning is CPU-only and never starts a fit."""

from pathlib import Path
import argparse
import csv
import json
import os
import subprocess
import sys
import uuid
import shutil

from avito_repro.journal import action, append

from .runtime import REPO, digest, materialize, validate_raw_embeddings, write_json
from . import bundle, contracts
from .inputs import validate_sample, validate_submission
from .lifecycle import leases, new_attempt


def graph(include_m43=False):
    """Build a stable dependency graph from fixed recipes; never import a trainer."""
    records = json.loads((REPO / "configs/historical_training.json").read_text())
    with (REPO / "configs/ensemble_members.csv").open() as stream:
        members = list(csv.DictReader(stream))
    if not include_m43:
        members = [m for m in members if float(m["primary_weight"]) > 0]
    required = {m["parent_snapshot"].split("/snapshots/")[0] for m in members}
    by_name = {r["run"]: r for r in records["runs"]}
    pending = list(required)
    while pending:
        name = pending.pop()
        init = by_name[name]["config"].get("init", "")
        if init:
            parent = init.removeprefix("runs/").split("/snapshots/")[0]
            if "/snapshots/" not in init:
                parent = str(Path(parent).parent)
            if parent not in required:
                required.add(parent)
                pending.append(parent)
    nodes = [
        dict(id="raw_manifest", kind="raw_manifest", deps=[], seed=42),
        dict(
            id="pack",
            kind="source",
            script="pack.py",
            argv=["train,val,test", "4"],
            deps=["raw_manifest"],
            seed=42,
        ),
        dict(
            id="stats",
            kind="source",
            script="stats.py",
            argv=[],
            deps=["pack"],
            seed=42,
        ),
        dict(
            id="stats_lag",
            kind="source",
            script="stats_lag.py",
            argv=[],
            deps=["stats"],
            seed=42,
        ),
    ]
    for name in sorted(required):
        r = by_name[name]
        cfg = dict(r["config"])
        cfg.update(resume=False, local_only=True, compile_layers=False, compile=False)
        cfg.pop("deadline_utc", None)
        if name == "f1_dcn_mlm_s31":
            cfg["eval_every"] = (
                10**12
            )  # Save the fixed final epoch, no checkpoint selection.
        if name == "seed103_ssl":
            cfg["cycles"] = 4  # Only c3/c4 are used, never select an epoch again.
        init = cfg.get("init", "")
        deps = ["stats_lag"]
        if init:
            parent = init.removeprefix("runs/").split("/snapshots/")[0]
            if "/snapshots/" not in init:
                parent = str(Path(parent).parent)
            deps.append("historical:" + parent)
        nodes.append(
            dict(
                id="historical:" + name,
                kind="configured_source",
                deps=deps,
                script=r["script"],
                config=cfg,
                seed=int(cfg["seed"]),
                environment=r.get("environment", {}),
            )
        )
    old_adapt = []
    future_adapt = []
    for m in members:
        run = m["run"]
        args = dict(
            src=m["parent_snapshot"],
            run=run.removeprefix("hm_"),
            epochs=int(m["epochs"]),
            lr=float(m["base_lr"]),
            batch=32,
            seed=int(m["seed"]),
        )
        future = run.startswith("hm_")
        if future:
            args.update(head_lr=float(m["head_lr"]), hidden=64, full_p=1.0, nofut=False)
        parent = m["parent_snapshot"].split("/snapshots/")[0]
        ident = "adapt:" + args["run"]
        (future_adapt if future else old_adapt).append(ident)
        nodes.append(
            dict(
                id=ident,
                kind="future_adapter" if future else "configured_source",
                script="research_claude/ft_fut2.py"
                if future
                else (
                    "finetune_t4.py"
                    if run.startswith(("ftval_lag", "ftval_t4"))
                    else "finetune_t4v10.py"
                ),
                config=args,
                deps=["historical:" + parent] + (["future_features"] if future else []),
                seed=10000
                + int(m["seed"])
                + (100 * int(run.split("_m")[1].split("c")[0]) if future else 0),
            )
        )
    nodes += [
        dict(id="calibration", kind="calibration", deps=["pack"], seed=42),
        dict(id="future_features", kind="future_features", deps=["pack"], seed=42),
        dict(id="horizon_match", kind="horizon_match", deps=future_adapt, seed=12345),
        dict(id="v11_tree", kind="v11_tree", deps=["raw_manifest"], seed=666),
        dict(id="v11_neural", kind="v11_neural", deps=["raw_manifest"], seed=42),
        dict(
            id="v11_combine",
            kind="v11_combine",
            deps=["v11_tree", "v11_neural"],
            seed=42,
        ),
        dict(
            id="weight_inference",
            kind="weight_inference",
            deps=old_adapt + future_adapt + ["v11_neural"],
            seed=42,
        ),
        dict(
            id="assemble",
            kind="assemble",
            deps=old_adapt
            + ["horizon_match", "calibration", "v11_combine", "weight_inference"],
            seed=42,
            target="m43" if include_m43 else "best",
        ),
    ]
    # Stable topological order, independent of Python set iteration / hash seed.
    ordered, done = [], set()
    while len(ordered) < len(nodes):
        ready = sorted(
            (n for n in nodes if n["id"] not in done and set(n["deps"]) <= done),
            key=lambda n: n["id"],
        )
        if not ready:
            raise ValueError("Cyclic or unresolved training dependencies")
        for n in ready:
            ordered.append(n)
            done.add(n["id"])
    return ordered


def initialize(data, work, include_m43=False):
    validate_raw_embeddings(data)
    sample = validate_sample(data)
    materialize(work, data)
    bundle_hash = bundle.freeze(work)
    plan = dict(
        version=2,
        run_id=str(uuid.uuid4()),
        data=str(data.resolve()),
        work=str(work),
        m43=include_m43,
        stages=graph(include_m43),
        bundle_fingerprint=bundle_hash,
        environment=bundle.environment(),
        sample=sample,
        certification="NOT_RUN",
        original_sha_is_not_new_training_target=True,
    )
    write_json(work / "plan.json", plan)
    write_json(work / "plan_integrity.json", {"sha256": digest(work / "plan.json")})
    return plan


def verify_plan(work, check_environment=True):
    plan = json.loads((work / "plan.json").read_text())
    if plan.get("version") != 2:
        raise ValueError(
            "Legacy plan: create a new run with the hardened code; do not overwrite old evidence"
        )
    if (
        digest(work / "plan.json")
        != json.loads((work / "plan_integrity.json").read_text())["sha256"]
    ):
        raise ValueError("Plan changed after initialization")
    if bundle.verify(work) != plan["bundle_fingerprint"]:
        raise ValueError("Bundle identity differs")
    if check_environment and bundle.environment() != plan["environment"]:
        raise ValueError("Run environment differs from initialization")
    done = set()
    for node in plan["stages"]:
        if node["id"] in done or not set(node["deps"]) <= done:
            raise ValueError("Invalid stage DAG")
        done.add(node["id"])
    return plan


def stage_root(work, node):
    return work / "stages" / node["id"].replace(":", "_")


def run(args):
    work = args.work.resolve()
    if args.command == "init":
        plan = initialize(args.data, work, args.m43)
        print(
            json.dumps(
                {
                    "status": "INITIALIZED_NO_FIT",
                    "stages": len(plan["stages"]),
                    "run_id": plan["run_id"],
                }
            )
        )
        return
    plan = verify_plan(work)
    if args.stage and args.stage not in {n["id"] for n in plan["stages"]}:
        raise ValueError("Unknown stage: " + args.stage)
    with leases(work) as lock_fds:
        if not args.stage:
            from .readiness import inspect

            readiness = inspect(Path(plan["data"]), work)
            if readiness["blockers"]:
                raise RuntimeError(
                    "Full-run readiness failed: " + "; ".join(readiness["blockers"])
                )
        execute_plan(args, work, plan, lock_fds)


def execute_plan(args, work, plan, lock_fds):
    completed = set()
    for node in plan["stages"]:
        root = stage_root(work, node)
        if (root / "complete.json").exists():
            if args.command == "retry" and args.stage == node["id"]:
                raise ValueError("Completed stage cannot be retrained in the same run")
            contracts.verify_certificate(work, root, node, plan)
            completed.add(node["id"])
            continue
        if args.stage and args.stage != node["id"]:
            continue
        if not set(node["deps"]) <= completed:
            raise ValueError("Missing completed dependencies: " + node["id"])
        # Recover a successful worker whose parent died before copying its certificate.
        existing = sorted((root / "attempts").glob("[0-9]*"))
        if existing and (existing[-1] / "complete.json").exists():
            contracts.verify_certificate(work, existing[-1], node, plan)
            shutil.copyfile(existing[-1] / "complete.json", root / "complete.json")
            completed.add(node["id"])
            continue
        folder = new_attempt(
            work,
            node,
            retry=args.command == "retry",
            reason=getattr(args, "reason", None),
        )
        env = {
            key: os.environ[key]
            for key in [
                "PATH",
                "HOME",
                "TMPDIR",
                "LANG",
                "LC_ALL",
                "CUDA_VISIBLE_DEVICES",
                "LD_LIBRARY_PATH",
            ]
            if key in os.environ
        }
        env.update(
            PYTHONHASHSEED=str(node["seed"]),
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="1",
            POLARS_MAX_THREADS="4",
            AVITO_ACTION_JOURNAL=str(work / "actions.jsonl"),
            AV_RUNS=str(work / "project/runs"),
            PYTHONPATH=str(work / "bundle/src"),
        )

        def low_priority():
            os.nice(19)
            if hasattr(os, "sched_getaffinity"):
                os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-4:])

        append(
            "stage_started",
            node["id"],
            {"run_id": plan["run_id"], "attempt": folder.name},
        )
        try:
            with (folder / "worker.log").open("x") as log:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "avito_repro.training.worker",
                        str(work),
                        str(folder),
                    ],
                    env=env,
                    cwd=work / "project",
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=lock_fds,
                    preexec_fn=low_priority if sys.platform == "linux" else None,
                )
            if result.returncode:
                raise RuntimeError("Stage failed; artifacts preserved: " + str(folder))
            contracts.verify_certificate(work, folder, node, plan)
            shutil.copyfile(folder / "complete.json", root / "complete.json")
        except BaseException as error:
            write_json(
                folder / "failure.json",
                {
                    "type": type(error).__name__,
                    "stage": node["id"],
                    "automatic_restart": False,
                },
            )
            raise
        completed.add(node["id"])
        append(
            "stage_verified",
            node["id"],
            {"certificate_sha256": digest(root / "complete.json")},
        )
        print(json.dumps({"completed": node["id"]}), flush=True)
    if not args.stage and len(completed) == len(plan["stages"]):
        target = (
            work
            / "project/research_claude/subs"
            / ("fresh_m43.parquet" if plan["m43"] else "fresh_best.parquet")
        )
        validate_submission(target, Path(plan["data"]))
        write_json(
            work / "complete.json",
            {
                "status": "FRESH_TRAINING_CHAIN_COMPLETED_ONCE",
                "run_id": plan["run_id"],
                "plan_sha256": digest(work / "plan.json"),
                "stages": len(completed),
                "submission": str(target.relative_to(work)),
                "submission_sha256": digest(target),
                "independent_full_training_repeat_verified": False,
            },
        )


def verify_run(root):
    plan = verify_plan(root, check_environment=False)
    proof = json.loads((root / "complete.json").read_text())
    if (
        proof.get("status") != "FRESH_TRAINING_CHAIN_COMPLETED_ONCE"
        or proof.get("run_id") != plan["run_id"]
        or proof.get("plan_sha256") != digest(root / "plan.json")
        or proof.get("stages") != len(plan["stages"])
    ):
        raise ValueError("Full-run identity differs")
    for node in plan["stages"]:
        contracts.verify_certificate(root, stage_root(root, node), node, plan)
    raw = json.loads((root / "raw_manifest.json").read_text())
    data = Path(plan["data"])
    for row in raw["files"]:
        path = data / row["path"]
        if (
            not path.resolve().is_relative_to(data.resolve())
            or digest(path) != row["sha256"]
        ):
            raise ValueError("Raw inputs no longer match the run")
    target = contracts.safe_path(root, proof["submission"])
    if digest(target) != proof["submission_sha256"]:
        raise ValueError("Submission changed")
    validate_submission(target, data)
    return plan, proof


def compare(left, right):
    left, right = left.resolve(), right.resolve()
    if left == right or left.samefile(right):
        raise ValueError("Two distinct run directories are required")
    pa, a = verify_run(left)
    pb, b = verify_run(right)
    if pa["run_id"] == pb["run_id"]:
        raise ValueError("Copies of one run are not independent runs")
    same_inputs = digest(left / "raw_manifest.json") == digest(
        right / "raw_manifest.json"
    )
    same_recipe = (
        pa["stages"] == pb["stages"]
        and pa["bundle_fingerprint"] == pb["bundle_fingerprint"]
    )
    same_env = pa["environment"] == pb["environment"]
    for node in pa["stages"]:

        def execution_env(root):
            dirs = sorted((stage_root(root, node) / "attempts").glob("[0-9]*"))
            last = dirs[-1]
            return [
                json.loads((last / name).read_text())
                for name in ["environment.json", "precision_after.json"]
            ]

        same_env = same_env and execution_env(left) == execution_env(right)
    from avito_repro.core import compare as compare_files

    try:
        values = compare_files(left / a["submission"], right / b["submission"])
    except AssertionError as error:
        values = {"status": "VALUES_DIFFER", "reason": str(error)}
    same_file = a["submission_sha256"] == b["submission_sha256"]
    result = {
        "verified_run_records": 2,
        "independent_execution_is_attested_not_cryptographically_proven": True,
        "same_inputs": same_inputs,
        "same_recipe": same_recipe,
        "same_environment": same_env,
        "new_submission_byte_identical": same_file,
        "file_comparison": values,
        "status": "PASS"
        if same_inputs and same_recipe and same_env and same_file
        else "FAILED",
        "historical_target_comparison": False,
    }
    write_json(left / "repeat_comparison.json", result)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--m43", action="store_true")
    p = sub.add_parser("init")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--m43", action="store_true")
    for name in ["run", "retry"]:
        p = sub.add_parser(name)
        p.add_argument("--work", type=Path, required=True)
        p.add_argument("--stage", required=name == "retry")
        if name == "retry":
            p.add_argument("--reason", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--left", type=Path, required=True)
    p.add_argument("--right", type=Path, required=True)
    args = ap.parse_args()
    if args.command == "plan":
        print(json.dumps(graph(args.m43), indent=2))
    elif args.command == "compare":
        raise SystemExit(compare(args.left, args.right))
    else:
        if args.command in {"run", "retry"}:
            work = args.work.resolve()
            bundle.verify(work)
            if not Path(__file__).resolve().is_relative_to(work / "bundle"):
                child_env = dict(
                    os.environ,
                    PYTHONPATH=str(work / "bundle/src"),
                    PYTHONNOUSERSITE="1",
                    PYTHONDONTWRITEBYTECODE="1",
                    AVITO_ACTION_JOURNAL=str(work / "actions.jsonl"),
                )
                bootstrap = "import sys,runpy; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module('avito_repro.training.pipeline',run_name='__main__')"
                raise SystemExit(
                    subprocess.call(
                        [
                            sys.executable,
                            "-I",
                            "-c",
                            bootstrap,
                            str(work / "bundle/src"),
                            *sys.argv[1:],
                        ],
                        env=child_env,
                    )
                )
        with action(
            "Training pipeline: " + args.command,
            {"work": str(args.work), "stage": getattr(args, "stage", None)},
        ):
            run(args)


if __name__ == "__main__":
    main()
