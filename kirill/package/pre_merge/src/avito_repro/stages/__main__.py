"""Stages from raw data to a submission file.

python -m avito_repro.stages setup --data COMPETITION --work WORK
python -m avito_repro.stages list  --mix configs/mixes/NAME.json [--work WORK]
python -m avito_repro.stages show  --mix configs/mixes/NAME.json --stage ID [--work WORK]
python -m avito_repro.stages run   --mix configs/mixes/NAME.json --stage ID --work WORK
python -m avito_repro.stages check --mix configs/mixes/NAME.json

--mix also takes a final manifest (configs/final/NAME.json): the stages of its anchor mix,
then those of the fresh branch, then the final blend.

setup copies the frozen sources into WORK with its own paths. run executes one stage; GPU
stages are run only when asked for explicitly by id. Nothing here starts on its own.
"""

import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from . import table, workdir
from .adapters import ADAPTERS


def command(stage, work, argv=None):
    """Full command line of a stage inside a working folder."""
    argv = stage["argv"] if argv is None else argv
    argv = [a.replace("{work}", str(work)) for a in argv]
    python = stage.get("python", sys.executable).replace("{work}", str(work))
    if "module" in stage:
        return [python, "-m", stage["module"], *argv]
    script = stage["script"]
    if stage.get("adapter"):
        script = f"_adapted/{stage['id'].replace(':', '_')}.py"
    return [python, script, *argv]


def folder(stage, work):
    """Folder a stage runs in: <work>/project, or <work>/<source>/<root> for the fresh branches."""
    if stage.get("source") in ("fresh", "fresh12"):
        return work / stage["source"] / stage["root"]
    return work / "project"


def is_done(stage, work):
    marker = work / "stages" / (stage["id"].replace(":", "_") + ".done")
    return marker.exists() and all((work / p).exists() for p in stage["makes"])


def describe(stage, work):
    lines = [f"{stage['id']}  [{stage['device']}]  {stage.get('note', '')}"]
    env = " ".join(
        f"{k}={v.replace('{work}', str(work))}" for k, v in stage["env"].items()
    )
    for phase in stage.get("phases") or [dict(argv=stage["argv"])]:
        text = " ".join(shlex.quote(x) for x in command(stage, work, phase["argv"]))
        lines.append("  command: " + (env + " " if env else "") + text)
        if phase.get("until_event"):
            lines.append(f"    stop at event {phase['until_event']} in {phase['log']}")
    if stage.get("source"):
        lines.append(f"  folder: {folder(stage, work)}")
    if stage.get("adapter"):
        lines.append(f"  adapter: {stage['adapter']} (part of {stage['script']})")
    lines.append("  needs: " + (", ".join(stage["needs"]) or "raw data"))
    lines.append("  makes: " + (", ".join(stage["makes"]) or "intermediate files"))
    return "\n".join(lines)


def has_event(path, name):
    if not path.exists():
        return False
    return any(f'"event": "{name}"' in line for line in path.read_text().splitlines())


def run(stage, work):
    """Execute one stage. Refuses when inputs are missing or the stage is already done."""
    if is_done(stage, work):
        print("already done:", stage["id"])
        return
    missing = [p for p in stage["needs"] if not (work / p).exists()]
    if missing:
        raise FileNotFoundError(f"{stage['id']} needs: {missing}")
    project = work / "project"
    cwd = folder(stage, work)
    if stage.get("adapter"):
        text = ADAPTERS[stage["adapter"]]((cwd / stage["script"]).read_text())
        adapted = cwd / command(stage, work)[1]
        adapted.parent.mkdir(exist_ok=True)
        adapted.write_text(text)
    env = dict(os.environ)
    env.update({k: v.replace("{work}", str(work)) for k, v in stage["env"].items()})
    src = str(workdir.REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join([str(project), src, env.get("PYTHONPATH", "")])
    log_path = work / "logs" / (stage["id"].replace(":", "_") + ".log")
    log_path.parent.mkdir(exist_ok=True)
    started = time.time()
    with log_path.open("a") as log:
        for phase in stage.get("phases") or [dict(argv=stage["argv"])]:
            event = phase.get("until_event")
            event_log = work / phase["log"] if event else None
            if event and has_event(event_log, event):
                continue
            cmd = command(stage, work, phase["argv"])
            log.write(f"\n$ {' '.join(shlex.quote(x) for x in cmd)}\n")
            log.flush()
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=log)
            if event:
                # The trainer saves its checkpoint before it writes the event.
                while proc.poll() is None and not has_event(event_log, event):
                    time.sleep(5)
                if proc.poll() is None:
                    proc.send_signal(signal.SIGTERM)
                proc.wait()
                if not has_event(event_log, event):
                    raise RuntimeError(f"{stage['id']}: ended before event {event}")
            elif proc.wait() != 0:
                raise RuntimeError(f"{stage['id']} failed, see {log_path}")
    absent = [p for p in stage["makes"] if not (work / p).exists()]
    if absent:
        raise RuntimeError(f"{stage['id']} finished without: {absent}")
    marker = work / "stages" / (stage["id"].replace(":", "_") + ".done")
    marker.write_text(
        json.dumps({"id": stage["id"], "seconds": round(time.time() - started)}) + "\n"
    )
    print("done:", stage["id"], f"{time.time() - started:.0f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("setup")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    for name in ("list", "show", "run", "check"):
        p = sub.add_parser(name)
        p.add_argument("--mix", type=Path, required=True)
        p.add_argument("--work", type=Path, required=name == "run")
        if name in ("show", "run"):
            p.add_argument("--stage", required=True)
    a = ap.parse_args()
    if a.action == "setup":
        print(json.dumps(workdir.setup(a.work, a.data), indent=1))
        return
    stages = table.build(a.mix)
    work = a.work.resolve() if a.work else Path("WORK")
    if a.action == "check":
        problems = table.check(stages)
        gpu = sum(s["device"] == "gpu" for s in stages)
        print(
            json.dumps(
                {"stages": len(stages), "gpu": gpu, "problems": problems}, indent=1
            )
        )
        raise SystemExit(1 if problems else 0)
    if a.action == "list":
        for stage in stages:
            state = "done" if a.work and is_done(stage, work) else "    "
            print(f"{state}  {stage['device']}  {stage['id']}")
        return
    found = [s for s in stages if s["id"] == a.stage]
    if not found:
        raise SystemExit(f"No stage {a.stage}; see list")
    if a.action == "show":
        print(describe(found[0], work))
    else:
        run(found[0], work)


if __name__ == "__main__":
    main()
