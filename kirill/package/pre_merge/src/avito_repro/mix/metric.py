"""NDCG per feed and the val summaries used to compare mixes."""

import numpy as np

# Time window of val that an external baseline used for tuning; kept as a separate slice.
CODEX_TUNE = (1790106752, 1790237824)


def ndcg_feed(scores, y):
    """NDCG of one feed. Equal scores are ordered with negatives first (worst case)."""
    order = np.lexsort((y, -scores))
    ys = y[order]
    disc = 1.0 / np.log2(np.arange(2, len(ys) + 2))
    dcg = (ys * disc).sum()
    npos = int(y.sum())
    if npos == 0:
        return 1.0
    return dcg / disc[:npos].sum()


def ndcg_per_feed(split, scores):
    y = np.asarray(split["c_y"]).astype(np.float64)
    off = split.c_off
    return np.array(
        [
            ndcg_feed(scores[off[i] : off[i + 1]], y[off[i] : off[i + 1]])
            for i in range(len(split))
        ]
    )


def summary(split, nd):
    """Mean NDCG over all val feeds, the tuning window and the two halves by time."""
    ts = np.asarray(split["timestamp"])
    tune = (ts >= CODEX_TUNE[0]) & (ts < CODEX_TUNE[1])
    half = ts < np.median(ts)
    return {
        "val_all": round(float(nd.mean()), 6),
        "val_codex_tune": round(float(nd[tune].mean()), 6),
        "val_early": round(float(nd[half].mean()), 6),
        "val_late": round(float(nd[~half].mean()), 6),
    }


def last_feed_mask(split):
    """True for the last feed of each user (the feeds the leaderboard metric counts)."""
    n = len(split)
    user = np.asarray(split["user_id"])
    ts = np.asarray(split["timestamp"]).astype(np.int64)
    order = np.lexsort((np.arange(n), ts, user))
    last = np.zeros(n, bool)
    last[order[np.r_[user[order][1:] != user[order][:-1], True]]] = True
    return last


def last_feed_summary(split, nd):
    """Mean NDCG over all feeds, last feeds of users, the rest, and last feeds by time half."""
    ts = np.asarray(split["timestamp"]).astype(np.int64)
    last = last_feed_mask(split)
    half = ts < np.median(ts)
    return {
        "all": round(float(nd.mean()), 6),
        "last": round(float(nd[last].mean()), 6),
        "notlast": round(float(nd[~last].mean()), 6),
        "last_early": round(float(nd[last & half].mean()), 6),
        "last_late": round(float(nd[last & ~half].mean()), 6),
    }
