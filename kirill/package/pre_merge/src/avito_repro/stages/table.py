"""Stage table of a mix: every step from raw data to the submission file, in run order.

A stage is a dict:
  id       unique name, e.g. pack, train:seed149_..., finetune:fut2full_m49c3_s0, mix:NAME
  device   cpu or gpu
  script   original script (path inside the frozen sources) or module (python -m ...)
  argv     its arguments
  env      extra environment variables
  source   "fresh" or "fresh12" for the fresh branches: script is relative to
           <work>/<source>/<root>, the folder the stage runs in (python src/x.py, as on the pod)
  python   interpreter of the stage ({work} is replaced), if not the runner's own
  adapter  name of a source adapter (see adapters.py), if the script is not run as is
  phases   for a trainer that changes arguments at an event of its own log
  needs    files (relative to the working folder) that must exist before the stage
  makes    files that must exist after it
  after    ids of the stages that produce the needs
"""

import argparse
import ast
import json
from pathlib import Path

from .workdir import FRESH, FRESH12, REPO, SOURCES

LINES = REPO / "configs/lines"
SPLITS = ("train", "val", "test")
HORIZONS = (1, 3, 6, 12, 24, 48, 72)
FUTURE_MODELS = ("leak3", "leak4", "leak5")
CF_VECTORS = "project/research_claude/cf1111"


def cli_arguments(script, config):
    """Arguments of a script for a saved config: only options the script itself declares."""
    parser = argparse.ArgumentParser(add_help=False)
    for node in ast.walk(ast.parse((SOURCES / script).read_text())):
        is_option = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and all(
                isinstance(x, ast.Constant) and isinstance(x.value, str)
                for x in node.args
            )
        )
        if not is_option:
            continue
        kw = {}
        for k in node.keywords:
            if k.arg in ("action", "dest"):
                kw[k.arg] = ast.literal_eval(k.value)
        parser.add_argument(*[x.value for x in node.args], **kw)
    out = []
    for action in parser._actions:
        value = config.get(action.dest)
        if value is None or value == "":
            continue
        option = action.option_strings[-1]
        if action.nargs == 0:  # a flag: present only when it differs from its default
            if value != action.default:
                out.append(option)
        else:
            out += [option, str(value)]
    return out


def passports():
    return {p.stem: json.loads(p.read_text()) for p in sorted(LINES.glob("*.json"))}


def _snapshot(src):
    """<run>/snapshots/c3 -> (run, weights file relative to runs/)."""
    return src.split("/snapshots/")[0], f"{src}/model.pt"


def _inputs(passport):
    """Weights (relative to runs/) a source run reads: its init snapshot, or the student
    and teacher snapshots of a distillation."""
    config = passport["config"]
    if "teachers" in passport:
        snapshots = [config["src"], *config["teachers"].split(",")]
        return [f"{s}/model.pt" for s in snapshots]
    if passport["parent"]:
        return [config["init"].removeprefix("runs/")]
    return []


def data_stages(with_k3, with_cfv=False):
    packed = [f"packed/{s}/meta.json" for s in SPLITS]
    stages = [
        dict(
            id="pack",
            device="cpu",
            script="pack.py",
            argv=["train,val,test", "12"],
            needs=[],
            makes=packed,
            after=[],
            note="parquet shards -> flat arrays per feed, candidate and history event",
        ),
        dict(
            id="stats",
            device="cpu",
            script="stats.py",
            argv=[],
            needs=packed,
            makes=[f"packed/{s}/c_stats.npy" for s in SPLITS],
            after=["pack"],
            note="item statistics for every candidate row",
        ),
        dict(
            id="stats_lag",
            device="cpu",
            script="stats_lag.py",
            argv=[],
            needs=["packed/train/c_stats.npy"],
            makes=["packed/train/c_stats_lag.npy"],
            after=["stats"],
            note="train statistics that see only feeds older than a 2-10 day lag",
        ),
    ]
    for version in FUTURE_MODELS:
        stages.append(
            dict(
                id=version,
                device="cpu",
                script=f"research_fable/leak_train{version[-1]}.py",
                argv=[],
                adapter="future_model",
                needs=packed[1:],
                makes=[
                    f"project/research_fable/{version}_{f}.npy"
                    for f in ("adj_val", "adj_test", "X_val", "hasfut_test")
                ],
                after=["pack"],
                note="trees on train: what later shows of an item say about a contact",
            )
        )
    stages += [
        dict(
            id="f5_buckets",
            device="cpu",
            script="research_fable/f5_ext.py",
            argv=[],
            adapter="f5_buckets",
            needs=packed[1:],
            makes=[f"project/research_fable/f5_bucket_ext_{s}.npy" for s in SPLITS[1:]],
            after=["pack"],
            note="bucket of every val and test row by the next show of the same item",
        ),
        dict(
            id="future_features",
            device="cpu",
            script="research_claude/fut_X.py",
            argv=[],
            adapter="future_features",
            needs=packed[1:],
            makes=[f"project/research_claude/futX_{s}.npy" for s in SPLITS[1:]],
            after=["pack"],
            note="future features of val and test rows for the fine-tune head",
        ),
        dict(
            id="future_features_by_horizon",
            device="cpu",
            script="research_claude/fut_X_h.py",
            argv=[],
            needs=["project/research_claude/futX_val.npy"],
            makes=[f"project/research_claude/futX_val_h{h}.npy" for h in HORIZONS],
            after=["future_features"],
            note="val future features cut to 1-72 hours after the feed",
        ),
    ]
    if with_k3:
        k3 = "project/research_fable2/k3"
        ids = "project/research_fable2/p17_item_ids.npy"
        stages.append(
            dict(
                id="k3_items",
                device="cpu",
                script="research_fable2/p17_cover.py",
                argv=[],
                adapter="item_table",
                needs=packed,
                makes=[ids],
                after=["pack"],
                note="table of all candidate items",
            )
        )
        for mode in ("all", "s", "merge"):
            stages.append(
                dict(
                    id=f"k3_{mode}",
                    device="cpu",
                    script="research_fable2/k3_build.py",
                    argv=[mode],
                    needs=[ids],
                    makes=[f"{k3}/{s}_c_k3.npy" for s in SPLITS]
                    if mode == "merge"
                    else [],
                    after=["k3_items"] if mode != "merge" else ["k3_all", "k3_s"],
                    note="K3 input: closeness of the user to users who had the item in history",
                )
            )
        for mode in ("all", "s", "merge"):
            stages.append(
                dict(
                    id=f"k3_past_{mode}",
                    device="cpu",
                    script="research_fable2/k3_build_time.py",
                    argv=[mode, "0", "0", "pastb"],
                    needs=[ids, "packed/train/c_stats_lag.npy"],
                    makes=[f"{k3}/train_c_k3_pastb.npy"] if mode == "merge" else [],
                    after=["k3_items", "stats_lag"]
                    if mode != "merge"
                    else ["k3_past_all", "k3_past_s"],
                    note="K3 input for train rows from earlier train feeds only",
                )
            )
    if with_cfv:
        stages.append(
            dict(
                id="cf_vectors",
                device="cpu",
                script="research_claude/cf_build_1111.py",
                argv=[],
                needs=packed,
                makes=[f"{CF_VECTORS}/{f}.npy" for f in ("item_factors", "item_ids")],
                after=["pack"],
                note="item vectors: TF-IDF of one history per user, truncated SVD",
            )
        )
    return stages


def train_stage(passport, snapshots, book):
    """Training of one source run; snapshots are the weights later stages read.
    A distillation reads the train inputs of its student line."""
    config = dict(passport["config"])
    config.pop("deadline_utc", None)
    for key, value in (("local_only", True), ("resume", True)):
        if key in config:
            config[key] = value
    run, script = passport["run"], passport["script"]
    data = book[passport["parent"]]["config"] if "teachers" in passport else config
    needs = ["packed/train/meta.json", "packed/train/c_stats.npy"]
    after = ["stats"]
    if data.get("train_stats") == "c_stats_lag.npy":
        needs.append("packed/train/c_stats_lag.npy")
        after.append("stats_lag")
    if data.get("k3"):
        k3 = "project/research_fable2/k3"
        needs += [f"{k3}/{s}_c_k3.npy" for s in SPLITS] + [f"{k3}/{data['k3_train']}"]
        after += ["k3_merge", "k3_past_merge"]
    if data.get("cfv"):
        needs += [f"{CF_VECTORS}/{f}.npy" for f in ("item_factors", "item_ids")]
        after.append("cf_vectors")
    for weights in _inputs(passport):
        needs.append(f"project/runs/{weights}")
        after.append("train:" + weights.split("/")[0])
    stage = dict(
        id="train:" + run,
        device="gpu",
        script=script,
        argv=cli_arguments(script, config),
        env=dict(passport.get("env", {})),
        needs=needs,
        makes=sorted(f"project/runs/{s}" for s in snapshots),
        after=after,
        note="distillation from teacher snapshots"
        if "teachers" in passport
        else "training of a source run",
    )
    if passport.get("phases"):
        stage["phases"] = [
            dict(
                argv=cli_arguments(script, {**config, **phase["config_overrides"]}),
                until_event=phase.get("until_event"),
                log=f"project/runs/{run}/train.jsonl",
            )
            for phase in passport["phases"]
        ]
    return stage


def finetune_stage(run, entry):
    source, weights = _snapshot(entry["args"]["src"])
    needs = [f"project/runs/{weights}"]
    after = ["train:" + source]
    makes = [f"project/runs/{run}/{f}_scores.npy" for f in ("val", "test")]
    if entry["args"].get("train_stats") == "c_stats_lag.npy":
        needs.append("packed/train/c_stats_lag.npy")
        after.append("stats_lag")
    if entry["horizon_matched"]:
        needs += [f"project/research_claude/futX_{s}.npy" for s in SPLITS[1:]]
        needs += [f"project/research_claude/futX_val_h{h}.npy" for h in HORIZONS]
        after += ["future_features", "future_features_by_horizon"]
        makes += [f"project/runs/{run}/val_scores_h{h}.npy" for h in HORIZONS]
    return dict(
        id="finetune:" + run,
        device="gpu",
        script=entry["script"],
        argv=cli_arguments(entry["script"], entry["args"]),
        needs=needs,
        makes=makes,
        after=after,
        note="fine-tune on val, out-of-fold by time halves, then on all val for test",
    )


def build(mix_path):
    """Ordered stages for one mix manifest, or for a final manifest (configs/final):
    its anchor mix, then the fresh branch, then the final blend."""
    manifest = json.loads(Path(mix_path).read_text())
    if "anchor_mix" in manifest:
        from . import fresh

        anchor = REPO / manifest["anchor_mix"]
        stages = build(anchor)
        future = manifest.get("future_anchor_mix")
        if future:
            # Both anchor mixes are made of the same runs; only their mix stages differ.
            known = {stage["id"]: stage for stage in stages}
            for stage in build(REPO / future):
                if stage["id"] not in known:
                    stages.append(stage)
                elif stage != known[stage["id"]]:
                    raise ValueError(f"{stage['id']} differs between the anchor mixes")
            future = Path(future).stem
        stages += fresh.build(mix_path, anchor.stem, future)
        for stage in stages:
            stage.setdefault("env", {})
        return stages
    name = manifest["name"]
    members = [run for line in manifest["lines"] for run in line["runs"]]
    book = passports()
    recipe = {
        run: (p, entry) for p in book.values() for run, entry in p["finetunes"].items()
    }
    missing = [m for m in members if m.removeprefix("hm_") not in recipe]
    if missing:
        raise KeyError(f"No line passport for: {missing}")

    snapshots = {}  # source run -> weights files that are read later

    def require(run, weights):
        snapshots.setdefault(run, set()).add(weights)
        for path in _inputs(book[run]):
            require(path.split("/")[0], path)

    for member in members:
        _, entry = recipe[member.removeprefix("hm_")]
        require(*_snapshot(entry["args"]["src"]))

    with_k3 = any(book[run]["config"].get("k3") for run in snapshots)
    with_cfv = any(book[run]["config"].get("cfv") for run in snapshots)
    stages = data_stages(with_k3, with_cfv)

    done = set()

    def add_training(run):
        if run in done:
            return
        for path in _inputs(book[run]):
            add_training(path.split("/")[0])
        stages.append(train_stage(book[run], snapshots[run], book))
        done.add(run)

    for run in sorted(snapshots):
        add_training(run)
    matched = []
    for member in members:
        run = member.removeprefix("hm_")
        stages.append(finetune_stage(run, recipe[run][1]))
        if member != run:
            matched.append(run)
    if matched:
        stages.append(
            dict(
                id="horizon_match",
                device="cpu",
                module="avito_repro.mix",
                argv=[
                    "--layout",
                    "{work}/layout.json",
                    "hmatch",
                    "--from-test",
                    "--run",
                ]
                + matched,
                needs=[
                    f"project/runs/{r}/val_scores_h{HORIZONS[0]}.npy" for r in matched
                ],
                makes=[
                    f"project/runs/hm_{r}/{f}_scores.npy"
                    for r in matched
                    for f in ("val", "test")
                ],
                after=["finetune:" + r for r in matched],
                note="honest val scores under the future horizons of test",
            )
        )
    mix_after = ["finetune:" + m for m in members if not m.startswith("hm_")]
    mix_after += ["horizon_match"] if matched else []
    mix_after += [*FUTURE_MODELS, "f5_buckets"]
    extras = [e["path"] for e in manifest.get("extra_test", [])]
    if extras:
        for kind in ("v11_tree", "v11_neural", "v11_combine"):
            stages.append(
                dict(
                    id=kind,
                    device="cpu" if kind == "v11_combine" else "gpu",
                    module="avito_repro.stages.v11",
                    argv=[kind, "{work}"],
                    needs=[],
                    makes=[f"project/{p}" for p in extras]
                    if kind == "v11_combine"
                    else [],
                    after=["v11_tree", "v11_neural"] if kind == "v11_combine" else [],
                    note="external branch V11 (tree and small network), mixed in on test only",
                )
            )
        mix_after.append("v11_combine")
    stages.append(
        dict(
            id="mix:" + name,
            device="cpu",
            module="avito_repro.mix",
            argv=[
                "--layout",
                "{work}/layout.json",
                "--workers",
                "8",
                "build",
                "--mix",
                str(Path(mix_path).resolve()),
                "--out",
                "{work}/project/research_claude/subs",
                "--no-reference",
            ],
            needs=[f"project/runs/{m}/test_scores.npy" for m in members],
            makes=[f"project/research_claude/subs/{name}.parquet"],
            after=mix_after,
            note="weighted mix, future corrections, submission file",
        )
    )
    for stage in stages:
        stage.setdefault("env", {})
    return stages


def script_path(stage):
    """Frozen copy of a stage's script."""
    if stage.get("source") == "fresh":
        return FRESH / stage["root"] / stage["script"]
    if stage.get("source") == "fresh12":
        return FRESH12 / stage["root"] / stage["script"]
    return SOURCES / stage["script"]


def check(stages):
    """Static consistency: every needed file is made earlier, every script exists."""
    problems, made, seen = [], set(), set()
    for stage in stages:
        if "script" in stage and not script_path(stage).is_file():
            problems.append(f"{stage['id']}: no script {stage['script']}")
        for dep in stage["after"]:
            if dep not in seen:
                problems.append(f"{stage['id']}: runs before its dependency {dep}")
        for path in stage["needs"]:
            if path not in made:
                problems.append(f"{stage['id']}: nothing makes {path}")
        made.update(stage["makes"])
        seen.add(stage["id"])
    return problems
