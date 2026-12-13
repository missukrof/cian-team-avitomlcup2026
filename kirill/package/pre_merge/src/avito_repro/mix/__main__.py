"""Command line of the mix stage. CPU only.

python -m avito_repro.mix build    --layout L.json --mix configs/mixes/NAME.json --out DIR
python -m avito_repro.mix evaluate --layout L.json --mix configs/mixes/NAME.json
python -m avito_repro.mix hmatch   --layout L.json --run fut2full_m49c3_s0 [--out-runs DIR]
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import build as mix_build
from . import hmatch
from .layout import Layout
from .packed import PackedSplit

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="val metrics and the submission file")
    b.add_argument("--mix", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--save-val", action="store_true")
    b.add_argument(
        "--no-reference",
        action="store_true",
        help="newly trained lines: report, do not require the reference numbers",
    )

    e = sub.add_parser("evaluate", help="val metrics only, nothing is written")
    e.add_argument("--mix", type=Path, required=True)

    h = sub.add_parser("hmatch", help="val scores of a run under the test horizon mix")
    h.add_argument("--run", nargs="+", required=True)
    h.add_argument("--horizons", type=Path, default=ROOT / "configs/horizons.json")
    h.add_argument(
        "--out-runs", type=Path, help="default: the runs folder of the layout"
    )
    h.add_argument(
        "--from-test",
        action="store_true",
        help="horizon shares from the test timestamps instead of the stored file",
    )

    args = parser.parse_args()
    layout = Layout.load(args.layout)
    if args.command == "build":
        report = mix_build.build(
            layout, args.mix, args.out, args.workers, args.save_val
        )
        print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=1))
        if not args.no_reference and not all(report["matches_reference"].values()):
            sys.exit(2)
    elif args.command == "evaluate":
        name, members, _, cfg, reference = mix_build.load_manifest(args.mix)
        report, _ = mix_build.evaluate(layout, members, cfg, args.workers)
        report["matches_reference"] = mix_build.compare_with_reference(
            report, reference
        )
        print(json.dumps(dict(name=name, **report), indent=1))
    else:
        if args.from_test:
            probs = hmatch.test_horizon_shares(PackedSplit(layout.packed, "test"))
            print("test horizon shares", probs)
        else:
            probs = json.loads(args.horizons.read_text())["test_share"]
        n_cand = PackedSplit(layout.packed, "val").n_cand
        out_runs = args.out_runs or layout.runs
        for run in args.run:
            out = out_runs / f"hm_{run}"
            if out.exists():
                print("skip, exists:", out)
                continue
            scores = hmatch.matched_scores(layout.runs / run, n_cand, probs)
            out.mkdir(parents=True)
            np.save(out / "val_scores.npy", scores)
            (out / "test_scores.npy").symlink_to(layout.runs / run / "test_scores.npy")
            print("wrote", out)


if __name__ == "__main__":
    main()
