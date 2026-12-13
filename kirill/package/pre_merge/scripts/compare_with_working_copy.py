"""Compare the files a stage made in a new working folder with an earlier working copy.

python scripts/compare_with_working_copy.py --work WORK --mix configs/mixes/NAME.json --stage ID \
    --old-packed OLD_PACKED --old-project OLD_PROJECT

Prints one json line per file: equal bytes or not, shape, and for unequal float arrays the
largest absolute difference. Reads only; exit code 1 if any file differs or is absent.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avito_repro.stages import table  # noqa: E402

CHUNK = 1 << 22


def compare(new, old):
    out = {"file": str(new)}
    if not new.exists() or not old.exists():
        return dict(
            out, equal=False, problem="absent in " + ("new" if old.exists() else "old")
        )
    if new.suffix != ".npy":
        return dict(out, equal=new.read_bytes() == old.read_bytes())
    a, b = np.load(new, mmap_mode="r"), np.load(old, mmap_mode="r")
    out.update(shape=list(a.shape), dtype=str(a.dtype))
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(out, equal=False, problem=f"old is {b.shape} {b.dtype}")
    worst, differ = 0.0, 0
    for i in range(0, max(len(a), 1), CHUNK):
        x, y = np.asarray(a[i : i + CHUNK]), np.asarray(b[i : i + CHUNK])
        if x.tobytes() == y.tobytes():
            continue
        same = (x == y) | ((x != x) & (y != y)) if x.dtype.kind == "f" else x == y
        differ += int((~same).sum())
        if x.dtype.kind in "fiu" and not same.all():
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))[~same]
            worst = max(worst, float(np.nanmax(d)))
    out["equal"] = differ == 0
    if differ:
        out.update(values_differ=differ, max_abs_diff=worst)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--mix", type=Path, required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--old-packed", type=Path, required=True)
    ap.add_argument("--old-project", type=Path, required=True)
    a = ap.parse_args()
    stage = next(s for s in table.build(a.mix) if s["id"] == a.stage)
    files = list(stage["makes"])
    if a.stage == "pack":
        files = []
        for split in table.SPLITS:
            meta = json.loads((a.work / "packed" / split / "meta.json").read_text())
            files += [f"packed/{split}/{k}.npy" for k in meta if k != "feeds"]
    ok = True
    for rel in files:
        if rel.startswith("packed/"):
            old = a.old_packed / rel.removeprefix("packed/")
        else:
            old = a.old_project / rel.removeprefix("project/")
        result = compare(a.work / rel, old)
        ok &= result["equal"]
        print(json.dumps(dict(result, stage=a.stage)), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
