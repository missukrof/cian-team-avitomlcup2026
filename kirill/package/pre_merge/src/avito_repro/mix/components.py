"""Check the components of a mix on val. CPU only, nothing is trained.

python -m avito_repro.mix.components --layout L.json --mix configs/mixes/NAME.json \
    --add-line hm_fut2full_m47c3 --out report.json

For every line: quality alone, change of the mix when the line is removed or reweighted,
correlation with the rest of the mix. For the assembly: weights fitted on one half of val by
time and checked on the other, the share of a block of lines, the z term and the strength of
the future correction. All numbers are reported for all val feeds and for the last feed of
each user; differences come with a standard error over feeds.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re

import numpy as np

from . import blend, corrections, metric
from .layout import Layout
from .packed import PackedSplit


class FastNdcg:
    """NDCG of every val feed in one vectorized pass (same tie rule as metric.ndcg_feed)."""

    def __init__(self, split):
        n_cand = split.n_cand
        if n_cand.min() < 1:
            raise ValueError("Empty feeds are not supported")
        self.off = split.c_off[:-1]
        self.fidx = np.repeat(np.arange(len(split)), n_cand)
        self.y = np.asarray(split["c_y"]).astype(np.float64)
        npos = np.add.reduceat(self.y, self.off).astype(np.int64)
        disc = 1.0 / np.log2(np.arange(2, n_cand.max() + 2))
        self.pos_disc = disc[np.arange(len(self.y)) - split.c_off[self.fidx]]
        self.ideal = np.r_[1.0, np.cumsum(disc)][npos]
        self.has_pos = npos > 0

    def __call__(self, scores):
        order = np.lexsort((self.y, -scores, self.fidx))
        dcg = np.add.reduceat(self.y[order] * self.pos_disc, self.off)
        return np.where(self.has_pos, dcg / self.ideal, 1.0)


def _transforms(job):
    path, off = job
    return blend.feed_transforms(np.load(path).astype(np.float64), off)


def line_sums(split, runs_dir, lines, workers):
    """Per line: sums of rank and z over its seeds, and the raw NDCG inputs of every seed."""
    jobs = [
        (str(runs_dir / run / "val_scores.npy"), split.c_off)
        for line in lines
        for run in line["runs"]
    ]
    with ProcessPoolExecutor(workers) as pool:
        parts = iter(pool.map(_transforms, jobs))
        out = []
        for line in lines:
            rank = z = None
            seeds = []
            for _ in line["runs"]:
                r, zz = next(parts)
                seeds.append(r)
                rank = r if rank is None else rank + r
                z = zz if z is None else z + zz
            out.append(
                {"rank": rank, "z": z, "n": len(line["runs"]), "seed_ranks": seeds}
            )
    return out


class Mix:
    """Mix scores for any line weights, z_eps and correction strength."""

    def __init__(self, layout, split, lines, cfg, workers):
        self.lines = lines
        self.names = [line["line"] for line in lines]
        self.sums = line_sums(split, layout.runs, lines, workers)
        in_hist, in_cand, _ = blend.future_flags(split)
        self.flags = (
            blend.IN_HISTORY_BONUS * in_hist - blend.IN_CANDIDATES_PENALTY * in_cand
        )
        y = np.asarray(split["c_y"]).astype(np.float64)
        full, _ = corrections.build(cfg, layout, y, with_test=False)
        no_model, _ = corrections.build(dict(cfg, k=0.0), layout, y, with_test=False)
        self.k0 = cfg["k"]
        self.corr_fixed = no_model["val"]  # bucket part, does not depend on k
        self.corr_model = (full["val"] - no_model["val"]) / self.k0  # per unit of k
        self.z_eps0 = cfg.get("z_eps", 0.0)

    def scores(self, weights, z_eps=None, k=None, corr=True):
        z_eps = self.z_eps0 if z_eps is None else z_eps
        k = self.k0 if k is None else k
        wsum = sum(w * s["n"] for w, s in zip(weights, self.sums))
        rank = z = 0.0
        for w, s in zip(weights, self.sums):
            if w:
                rank = rank + w * s["rank"]
                z = z + w * s["z"]
        out = rank / wsum + self.flags + z_eps * (z / wsum)
        if corr:
            out = out + k * self.corr_model + self.corr_fixed
        return out


def stats(nd, masks):
    return {name: round(float(nd[m].mean()), 6) for name, m in masks.items()}


def delta(nd, base, masks):
    """Mean difference to the base mix and its standard error over feeds, per feed group."""
    out = {}
    for name, m in masks.items():
        d = nd[m] - base[m]
        out[name] = [
            round(float(d.mean()), 6),
            round(float(d.std(ddof=1) / np.sqrt(len(d))), 6),
        ]
    return out


def fit_weights(
    mix, ndcg, start, mask, multipliers=(0.0, 0.5, 0.75, 1.5, 2.0), passes=3
):
    """Coordinate search over line weights that maximizes mean NDCG on the masked feeds."""
    weights = list(start)
    best = float(ndcg(mix.scores(weights))[mask].mean())
    for _ in range(passes):
        changed = False
        for i in range(len(weights)):
            for m in multipliers:
                trial = list(weights)
                trial[i] = weights[i] * m
                if sum(trial) == 0:
                    continue
                value = float(ndcg(mix.scores(trial))[mask].mean())
                if value > best + 1e-7:
                    best, weights, changed = value, trial, True
        if not changed:
            break
    return weights


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--layout", type=Path, required=True)
    ap.add_argument("--mix", type=Path, required=True)
    ap.add_argument(
        "--add-line", nargs="*", default=[], help="line prefixes outside the mix"
    )
    ap.add_argument("--add-seeds", type=int, default=6)
    ap.add_argument(
        "--block", default="^ftval_", help="regex of a block of lines to rescale"
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)

    layout = Layout.load(a.layout)
    manifest = json.loads(a.mix.read_text())
    cfg = dict(manifest["correction"], z_eps=manifest.get("z_eps", 0.0))
    lines = [dict(line) for line in manifest["lines"]]
    n_mix = len(lines)
    for prefix in a.add_line:
        runs = [f"{prefix}_s{s}" for s in range(a.add_seeds)]
        lines.append({"line": prefix, "weight": 0.0, "runs": runs})

    va = PackedSplit(layout.packed, "val")
    ndcg = FastNdcg(va)
    mix = Mix(layout, va, lines, cfg, a.workers)
    ts = np.asarray(va["timestamp"]).astype(np.int64)
    last = metric.last_feed_mask(va)
    early = ts < np.median(ts)
    masks = {
        "all": np.ones(len(va), bool),
        "last": last,
        "last_early": last & early,
        "last_late": last & ~early,
    }
    w0 = [line["weight"] for line in lines]
    base_nd = ndcg(mix.scores(w0))
    report = {
        "mix": manifest["name"],
        "feeds": {k: int(m.sum()) for k, m in masks.items()},
        "base": stats(base_nd, masks),
        "base_no_correction": stats(ndcg(mix.scores(w0, corr=False)), masks),
        "reference_val_corr": manifest.get("reference", {}).get("val_corr"),
        "lines": [],
    }
    print("base", report["base"], "reference", report["reference_val_corr"], flush=True)

    def others_rank(skip):
        tot, wsum = 0.0, 0.0
        for j, (w, s) in enumerate(zip(w0, mix.sums)):
            if j != skip and w:
                tot = tot + w * s["rank"]
                wsum += w * s["n"]
        return tot / wsum

    for i, line in enumerate(lines):
        s = mix.sums[i]
        solo = [0.0] * len(lines)
        solo[i] = 1.0
        row = {
            "line": line["line"],
            "weight": line["weight"],
            "seeds": s["n"],
            "one_seed_raw": stats(
                np.mean([ndcg(r) for r in s["seed_ranks"]], axis=0), masks
            ),
            "line_alone_no_correction": stats(
                ndcg(mix.scores(solo, corr=False)), masks
            ),
            "line_alone": stats(ndcg(mix.scores(solo)), masks),
            "corr_with_rest": round(
                float(np.corrcoef(s["rank"] / s["n"], others_rank(i))[0, 1]), 4
            ),
            "reweight": {},
        }
        base_w = line["weight"]
        trial_weights = (
            [0.0, base_w * 0.5, base_w * 2.0, base_w * 4.0]
            if i < n_mix
            else [1.0, 3.0, 6.0]
        )
        for w in trial_weights:
            trial = list(w0)
            trial[i] = w
            row["reweight"][str(w)] = delta(ndcg(mix.scores(trial)), base_nd, masks)
        report["lines"].append(row)
        print(json.dumps(row), flush=True)

    block = [bool(re.search(a.block, name)) for name in mix.names]
    report["block"] = {"regex": a.block, "lines": sum(block), "scale": {}}
    for f in (0.0, 0.25, 0.5, 2.0, 4.0):
        trial = [w * f if b else w for w, b in zip(w0, block)]
        report["block"]["scale"][str(f)] = delta(
            ndcg(mix.scores(trial)), base_nd, masks
        )
    print("block", json.dumps(report["block"]), flush=True)

    report["z_eps"] = {
        str(z): delta(ndcg(mix.scores(w0, z_eps=z)), base_nd, masks)
        for z in (0.0, 0.2, 0.4, 0.8, 1.0, 1.5, 2.5)
    }
    report["k"] = {
        str(k): delta(ndcg(mix.scores(w0, k=k)), base_nd, masks)
        for k in (0.0, 0.1, 0.2, 0.4, 0.5, 0.7, 1.0)
    }
    print(
        "z_eps", json.dumps(report["z_eps"]), "\nk", json.dumps(report["k"]), flush=True
    )

    report["weights_by_half"] = {}
    for fit_on, check_on in (("last_early", "last_late"), ("last_late", "last_early")):
        fitted = fit_weights(mix, ndcg, w0, masks[fit_on])
        d = delta(ndcg(mix.scores(fitted)), base_nd, masks)
        report["weights_by_half"][fit_on] = {
            "weights": dict(zip(mix.names, [round(w, 4) for w in fitted])),
            "gain_where_fitted": d[fit_on],
            "gain_on_other_half": d[check_on],
        }
        print("fit", fit_on, json.dumps(report["weights_by_half"][fit_on]), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
