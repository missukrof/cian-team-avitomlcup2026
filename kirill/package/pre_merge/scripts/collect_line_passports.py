"""Collect line passports from a finished working copy: recipe and reference numbers of every line.

python scripts/collect_line_passports.py --runs RUNS_DIR --mix configs/mixes/A.json [B.json ...] --out configs/lines

Reads only small text files of the runs (config.json, train.jsonl, result.json). One passport
per source run: how it was trained, what it was initialized from, val by cycle, and the val
fine-tunes that were made from its snapshots. Nothing is trained and no weights are read.
"""

import argparse
import json
from pathlib import Path
import re

# Trainer of each source run. A run folder does not record its script, so it is listed here.
TRAINERS = [
    (r"^f1_dcn_mlm_s31$", "train_nn_v8.py"),
    (r"^night_dcn_mlm$", "overnight.py"),
    (r"^(main_t4c4|night_lag)$", "overnight_t4.py"),
    (r"^pre1_mask$", "overnight2p.py"),
    (r"^seed(103_ssl|108_ssl_nce3|117_pre1_nce3|128_pre1_nce3)$", "overnight2.py"),
    (r"^seed1(24_preM15k|30_preM30k|33_preM60k)$", "fable_overnight3p.py"),
    (r"^seed\d+_d\d+L\d+_preM60L64$", "cl_overnight3p.py"),
    # Snapshots of this trainer drop the set-MLM parameters, so the fine-tune scripts load them.
    (r"^seed\d+_d\d+L\d+_preM60L64_cmlm$", "research_claude/cmlm_overnight3p.py"),
    (
        r"^seed\d+_d\d+L\d+_preM60L64_cmlm2_k3past$",
        "research_fable2/k3_overnight3p_v2.py",
    ),
    # Own item vectors in the tokens, ranking phase from a pretraining snapshot of line 145.
    (r"^seed\d+_d\d+L\d+_init145p10_cfv$", "research_claude/hp_overnight3p_v7.py"),
    # Distillation of a snapshot from raw teacher snapshots; the run keeps distill.json.
    (r"^dist3_m4[79]_a02_n300$", "research_claude/dist_train3_k3.py"),
]
# Runs whose trainer masks SSL targets only in histories of at least this many events.
MLM_MIN_LEN = {r"_preM60L64": "64", r"_init145p10_cfv": "64"}

# Fine-tune script by the name of the fine-tuned run.
FINETUNERS = [
    (r"^ftval_(lagc2|t4c4)_s\d+$", "finetune_t4.py"),
    (r"^ftval_", "finetune_t4v10.py"),
    (r"^fut2full_m4[79]c3_s\d+$", "research_fable2/k3_ft_fut2_c0.py"),
    (r"^fut2full_dist3_m4[79]_a02_n300_s\d+$", "research_fable2/k3_ft_fut2_c0.py"),
    (r"^fut2full_m50c3_s\d+$", "research_claude/cfv_ft_fut2_c0.py"),
    (r"^fut2full_", "research_claude/ft_fut2.py"),
]


def first_match(table, name):
    for pattern, value in table:
        if re.search(pattern, name):
            return value
    raise KeyError(f"No entry for {name}")


def rounded(d, keys=("val_all", "val_early", "val_late")):
    return {k: round(d[k], 6) for k in keys if k in d}


def parent_of(init):
    """runs/<run>/snapshots/c1/model.pt or runs/<run>/model.pt -> <run>."""
    if not init:
        return None
    rel = init.removeprefix("runs/")
    return (
        rel.split("/snapshots/")[0] if "/snapshots/" in rel else str(Path(rel).parent)
    )


def distill_passport(runs, name):
    """A distilled run: distill.json holds the arguments and val before and after."""
    saved = json.loads((runs / name / "distill.json").read_text())
    config = saved["args"]
    return {
        "run": name,
        "script": first_match(TRAINERS, name),
        "env": {},
        "config": config,
        "parent": config["src"].split("/snapshots/")[0],
        "teachers": [t.split("/snapshots/")[0] for t in config["teachers"].split(",")],
        "reference": {k: rounded(saved[k]) for k in ("before", "after")},
        "finetunes": {},
    }


def source_passport(runs, name):
    folder = runs / name
    if (folder / "distill.json").exists():
        return distill_passport(runs, name)
    config = json.loads((folder / "config.json").read_text())
    out = {
        "run": name,
        "script": first_match(TRAINERS, name),
        "env": {},
        "config": config,
    }
    for pattern, value in MLM_MIN_LEN.items():
        if re.search(pattern, name):
            out["env"]["MLM_MIN_LEN"] = value
    out["parent"] = parent_of(config.get("init", ""))
    pre = folder / "config_pretrain_64x2.json"
    if pre.exists():
        # Pretraining ran with another batch layout; the trainer was stopped at the event
        # pretrain_done and resumed with the layout of config.json.
        first = json.loads(pre.read_text())
        changed = {k: first[k] for k in first if first[k] != config.get(k)}
        out["phases"] = [
            {"until_event": "pretrain_done", "config_overrides": changed},
            {"config_overrides": {}},
        ]
    ref = {"snapshots": [], "eval": [], "restarts": 0}
    log = folder / "train.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("event")
            if kind == "snapshot":
                ref["snapshots"].append({"cycle": event["cycle"], **rounded(event)})
            elif kind == "eval":
                ref["eval"].append({"step": event["step"], **rounded(event)})
            elif kind == "resumed":
                ref["restarts"] += 1
            elif kind == "start":
                ref["steps_per_cycle"] = event.get("steps_per_cycle")
                ref["params"] = event.get("params")
    out["reference"] = ref
    out["finetunes"] = {}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--mix", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    members = []
    for path in a.mix:
        for line in json.loads(path.read_text())["lines"]:
            members += [r for r in line["runs"] if r not in members]
    passports = {}

    def need(name):
        if name not in passports:
            passports[name] = source_passport(a.runs, name)
            for run in [
                passports[name]["parent"],
                *passports[name].get("teachers", []),
            ]:
                if run:
                    need(run)
        return passports[name]

    for member in members:
        run = member.removeprefix("hm_")
        result = json.loads((a.runs / run / "result.json").read_text())
        args = result["args"]
        source = need(args["src"].split("/snapshots/")[0])
        entry = {
            "script": first_match(FINETUNERS, run),
            "args": args,
            "horizon_matched": member.startswith("hm_"),
            "reference": {
                "before": rounded(result["base"]),
                "after_oof": rounded(result["finetuned_oof"]),
            },
        }
        if "by_horizon" in result:
            entry["reference"]["by_horizon"] = result["by_horizon"]
        source["finetunes"][run] = entry
    a.out.mkdir(parents=True, exist_ok=True)
    for name, passport in sorted(passports.items()):
        target = a.out / f"{name}.json"
        if target.exists():
            raise FileExistsError(target)
        target.write_text(json.dumps(passport, indent=1) + "\n")
    print(json.dumps({"passports": len(passports), "finetunes": len(members)}))


if __name__ == "__main__":
    main()
