"""End-to-end trial of the stages on a tiny training run.

python scripts/smoke_end_to_end.py --work WORK [--steps train,finetune,hmatch,mix] [--show]

Takes the training stage of one line of a mix, shortens it (100 pretraining steps, three cycles
of 40 steps) under a new run name, then runs the real fine-tune on val from its last snapshot,
the horizon match and the mix of this single line with the future corrections. The data stages
must be done in WORK before. The scores are meaningless; the trial shows that every step starts
from the repository alone and that the outputs of one step are what the next one reads.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from avito_repro.stages import table  # noqa: E402
from avito_repro.stages.__main__ import describe, run  # noqa: E402


def swap(argv, option, value):
    out = list(argv)
    out[out.index(option) + 1] = value
    return out


def tiny_training(stage, run_name, pretrain_steps):
    stage = copy.deepcopy(stage)

    def shorten(argv):
        argv = swap(argv, "--run", run_name)
        if "--pretrain" in argv:
            argv = swap(argv, "--pretrain", str(pretrain_steps))
        return [*argv, "--smoke"]

    if stage.get("phases"):
        for phase in stage["phases"]:
            phase["argv"] = shorten(phase["argv"])
            phase["log"] = f"project/runs/{run_name}/train.jsonl"
    stage["argv"] = shorten(stage["argv"])
    stage["id"] = "train:" + run_name
    stage["makes"] = [f"project/runs/{run_name}/snapshots/c3/model.pt"]
    return stage


def tiny_finetune(stage, source_run, run_name):
    stage = copy.deepcopy(stage)
    original = stage["id"].removeprefix("finetune:")
    stage["argv"] = swap(stage["argv"], "--src", f"{source_run}/snapshots/c3")
    stage["argv"] = swap(stage["argv"], "--run", run_name)
    stage["needs"] = [f"project/runs/{source_run}/snapshots/c3/model.pt"] + [
        n for n in stage["needs"] if "/runs/" not in n
    ]
    stage["makes"] = [m.replace(original, run_name) for m in stage["makes"]]
    stage["id"] = "finetune:" + run_name
    return stage


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument(
        "--mix", type=Path, default=REPO / "configs/mixes/u49_t43_h49w6.json"
    )
    ap.add_argument("--line", default="seed149_d512L10_preM60L64_cmlm2_k3past")
    ap.add_argument("--name", default="smoke149")
    ap.add_argument("--pretrain-steps", type=int, default=100)
    ap.add_argument("--steps", default="train,finetune,hmatch,mix")
    ap.add_argument(
        "--show", action="store_true", help="print the commands, run nothing"
    )
    a = ap.parse_args()
    work = a.work.resolve()
    steps = a.steps.split(",")
    stages = {s["id"]: s for s in table.build(a.mix)}
    manifest = json.loads(a.mix.read_text())

    source_run = f"{a.name}_tiny"
    tuned_run = f"fut2full_{a.name}_s0"
    train = tiny_training(stages["train:" + a.line], source_run, a.pretrain_steps)
    first = next(
        s
        for i, s in stages.items()
        if i.startswith("finetune:") and "train:" + a.line in s["after"]
    )
    tune = tiny_finetune(first, source_run, tuned_run)
    mix_path = work / f"{a.name}_mix.json"
    mix = {
        "name": f"{a.name}_single_line",
        "note": "trial: one tiny line, no external branch",
        "lines": [
            {
                "line": f"hm_fut2full_{a.name}",
                "weight": 1.0,
                "runs": ["hm_" + tuned_run],
            }
        ],
        "extra_test": [],
        "z_eps": manifest["z_eps"],
        "correction": manifest["correction"],
    }
    layout = str(work / "layout.json")
    module = [sys.executable, "-m", "avito_repro.mix", "--layout", layout]
    hmatch = [*module, "hmatch", "--from-test", "--run", tuned_run]
    subs = str(work / "project/research_claude/subs")
    build = [*module, "--workers", "4", "build", "--mix", str(mix_path)]
    build += ["--out", subs, "--no-reference"]

    if a.show:
        print(describe(train, work), describe(tune, work), sep="\n")
        print(" ".join(hmatch), " ".join(build), json.dumps(mix), sep="\n")
        return
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    if "train" in steps:
        run(train, work)
    if "finetune" in steps:
        run(tune, work)
    if "hmatch" in steps:
        subprocess.run(hmatch, check=True, env=env)
    if "mix" in steps:
        if not mix_path.exists():
            mix_path.write_text(json.dumps(mix, indent=1) + "\n")
        subprocess.run(build, check=True, env=env)


if __name__ == "__main__":
    main()
