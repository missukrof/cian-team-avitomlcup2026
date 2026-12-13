"""Val table for a set of run snapshots: each net alone, rank-averaged ensembles of 2..K nets, pairwise correlation of
within-feed ranks, paired standard error of the difference against the best single net.

python compare.py --runs night_dcn_mlm/snapshots/c1,scr_recent_old/snapshots/c1 [--max-k 4] [--out logs/compare_x.md]
Ensembles use equal weights (as in blend.py with :1 each); "fut" columns add the later-feed correction.
"""

import argparse
import itertools
import json

import numpy as np

from blend import RUNS, evaluate, feed_rank, future_flags
from train_nn import Split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--max-k", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    names = args.runs.split(",")
    va = Split("val")
    fh, fc, _ = future_flags(va)
    corr_adj = 10.0 * fh - 0.5 * fc
    ranks = {
        n: feed_rank(va, np.load(f"{RUNS}/{n}/val_scores.npy").astype(np.float64))
        for n in names
    }

    rows = []
    for k in range(1, min(args.max_k, len(names)) + 1):
        for combo in itertools.combinations(names, k):
            s = sum(ranks[n] for n in combo) / k
            m0, nd0 = evaluate(va, s)
            m1, nd1 = evaluate(va, s + corr_adj)
            rows.append(
                {
                    "nets": combo,
                    "val": m0["val_all"],
                    "val_fut": m1["val_all"],
                    "early": m1["val_early"],
                    "late": m1["val_late"],
                    "nd": nd1,
                }
            )
    best1 = max((r for r in rows if len(r["nets"]) == 1), key=lambda r: r["val_fut"])
    for r in rows:
        d = r["nd"] - best1["nd"]
        r["d_best1"] = float(d.mean())
        r["se"] = float(d.std() / np.sqrt(len(d)))

    short = {n: n.replace("/snapshots/", ":") for n in names}
    lines = [
        "| сети | val | val с поправкой | ранние | поздние | к лучшей одной | ст. ошибка |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: -r["val_fut"]):
        lines.append(
            f"| {' + '.join(short[n] for n in r['nets'])} | {r['val']:.5f} | {r['val_fut']:.5f} | {r['early']:.5f} | "
            f"{r['late']:.5f} | {r['d_best1']:+.5f} | {r['se']:.5f} |"
        )
    lines += [
        "",
        "Корреляция рангов внутри ленты (Пирсон по всем кандидатам val):",
        "",
        "| | " + " | ".join(short[n] for n in names) + " |",
        "|---" * (len(names) + 1) + "|",
    ]
    for a in names:
        lines.append(
            f"| {short[a]} | "
            + " | ".join(f"{np.corrcoef(ranks[a], ranks[b])[0, 1]:.4f}" for b in names)
            + " |"
        )
    text = "\n".join(lines)
    print(text, flush=True)
    if args.out:
        open(args.out, "w").write(text + "\n")
        json.dump(
            [{k: v for k, v in r.items() if k != "nd"} for r in rows],
            open(args.out.rsplit(".", 1)[0] + ".json", "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
