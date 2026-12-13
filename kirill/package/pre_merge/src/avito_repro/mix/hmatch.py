"""Honest val scores of a future-aware line under the horizon distribution of test.

A line fine-tuned with future features is scored on val seven times, each time seeing only
the first H hours after the feed (val_scores_h{H}.npy). Test feeds have different amounts of
future data, so every val feed gets one horizon drawn from the test distribution. The draw is
fixed (same seed for every line), which keeps lines comparable inside a mix.
"""

import numpy as np

HORIZONS = (1, 3, 6, 12, 24, 48, 72)
SEED = 12345


def horizon_of_feed(n_feeds, probs):
    """Index into HORIZONS for every val feed; probs is the test share of each horizon."""
    p = np.array(probs[: len(HORIZONS)], dtype=np.float64)
    p = p / p.sum()
    return np.random.default_rng(SEED).choice(len(HORIZONS), size=n_feeds, p=p)


def matched_scores(run_dir, n_cand, probs):
    """val_scores of the run with one horizon per feed."""
    version = np.repeat(horizon_of_feed(len(n_cand), probs), n_cand)
    stack = np.stack([np.load(run_dir / f"val_scores_h{h}.npy") for h in HORIZONS])
    if stack.shape[1] != len(version):
        raise ValueError(f"{run_dir}: {stack.shape[1]} rows, expected {len(version)}")
    return stack[version, np.arange(len(version))]


def test_horizon_shares(test_split):
    """Share of test rows by the hours of data left after their feed, as the fine-tune sees it.

    Rows are assigned to the largest horizon not above their own; the shares are rounded to
    four digits, as they were stored by the first fine-tune run and used for every line.
    """
    ts = np.repeat(
        np.asarray(test_split["timestamp"]).astype(np.int64), test_split.n_cand
    )
    hours = (ts.max() - ts) / 3600.0
    idx = np.searchsorted(np.array(HORIZONS), hours, side="right") - 1
    idx = np.where(hours >= 96, len(HORIZONS), np.maximum(idx, 0))
    shares = np.bincount(idx, minlength=len(HORIZONS) + 1) / len(idx)
    return shares.round(4).tolist()[: len(HORIZONS)]
