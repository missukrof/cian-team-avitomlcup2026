"""Turn the json written next to a submission by the original assembly script into a mix manifest.

python scripts/make_mix_manifest.py --sub-json subs/NAME.json --name NAME --out configs/mixes/NAME.json \
    [--md5 HEX] [--last-feeds-json eval.json] [--public 0.39] [--note "..."]

The sub json holds: runs [[run, weight]], extra [[path, weight]], cfg, val_base, val_corr.
Consecutive runs that differ only by the seed suffix _s<N> and share a weight become one line.
"""

import argparse
import json
from pathlib import Path
import re


def lines_of(runs):
    lines = []
    for run, weight in runs:
        stem = re.sub(r"_s\d+$", "", run)
        if lines and lines[-1]["line"] == stem and lines[-1]["weight"] == weight:
            lines[-1]["runs"].append(run)
        else:
            lines.append({"line": stem, "weight": weight, "runs": [run]})
    return lines


def manifest(name, sub, md5=None, last_feeds=None, public=None, note=None):
    cfg = dict(sub["cfg"])
    z_eps = cfg.pop("z_eps", 0.0)
    reference = {"val_base": sub["val_base"], "val_corr": sub["val_corr"]}
    if last_feeds:
        reference["last_feeds_corr"] = last_feeds
    if md5:
        reference["submission_md5"] = md5
    if public is not None:
        reference["public"] = public
    out = {"name": name}
    if note:
        out["note"] = note
    out.update(
        {
            "lines": lines_of(sub["runs"]),
            "extra_test": [{"path": p, "weight": w} for p, w in sub.get("extra", [])],
            "z_eps": z_eps,
            "correction": cfg,
            "reference": reference,
        }
    )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sub-json", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--md5")
    ap.add_argument("--last-feeds-json", type=Path)
    ap.add_argument("--public", type=float)
    ap.add_argument("--note")
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    last = None
    if a.last_feeds_json:
        last = json.loads(a.last_feeds_json.read_text())[a.name]["corr"]
    m = manifest(
        a.name, json.loads(a.sub_json.read_text()), a.md5, last, a.public, a.note
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
