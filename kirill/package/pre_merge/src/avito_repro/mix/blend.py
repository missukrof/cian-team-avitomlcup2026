"""Weighted mix of line scores inside each feed.

score = mean(rank) + z_eps * mean(z) + future flags, where for every line and feed
rank is the position of a candidate scaled to [0, 1] and z is its standardized score.
The order of float64 operations follows the original scripts, so the result is bit-identical.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq

IN_HISTORY_BONUS = 10.0
IN_CANDIDATES_PENALTY = 0.5


def feed_transforms(scores, off):
    """Within-feed rank in [0, 1] (plus a 1e-7 * z tie-breaker) and z-score of one line."""
    rank = np.empty(len(scores), np.float64)
    zs = np.empty(len(scores), np.float64)
    for a, b in zip(off[:-1], off[1:]):
        x = scores[a:b].astype(np.float64)
        z = (x - x.mean()) / (x.std() + 1e-9)
        rank[a:b] = x.argsort(kind="stable").argsort() / max(b - a - 1, 1) + 1e-7 * z
        zs[a:b] = z
    return rank, zs


def integer_ranks(scores, off):
    """Within-feed integer ranks of the final scores; ties stay ties. Exact in float32."""
    out = np.empty(len(scores), np.float64)
    for a, b in zip(off[:-1], off[1:]):
        x = scores[a:b]
        out[a:b] = np.searchsorted(np.sort(x), x, side="left")
    return out


def future_flags(split):
    """Two flags per candidate from later feeds of the same user inside the same split.

    in_history: the candidate is in the history of a later feed (it was interacted with).
    in_candidates: the candidate is shown again as a candidate in a later feed.
    Returns the flags and the number of feeds that have a later feed.
    """
    users = np.asarray(split["user_id"])
    ts = np.asarray(split["timestamp"])
    c_item = np.asarray(split["c_item"])
    h_item = np.asarray(split["h_item"])
    c_off, h_off = split.c_off, split.h_off
    in_hist = np.zeros(len(c_item), bool)
    in_cand = np.zeros(len(c_item), bool)
    order = np.argsort(users, kind="stable")
    u_sorted = users[order]
    starts = np.flatnonzero(np.r_[True, u_sorted[1:] != u_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    n_feeds = 0
    for a, b in zip(starts, ends):
        if b - a < 2 or u_sorted[a] == 0:
            continue
        feeds = order[a:b]
        for f in feeds:
            later = feeds[ts[feeds] > ts[f]]
            if not len(later):
                continue
            n_feeds += 1
            hset, cset = set(), set()
            for g in later:
                hset.update(h_item[h_off[g] : h_off[g + 1]].tolist())
                cset.update(c_item[c_off[g] : c_off[g + 1]].tolist())
            cs = slice(c_off[f], c_off[f + 1])
            items = c_item[cs]
            in_hist[cs] = np.fromiter((x in hset for x in items), bool, len(items))
            in_cand[cs] = np.fromiter((x in cset for x in items), bool, len(items))
    return in_hist, in_cand, n_feeds


def external_scores(split, path):
    """Scores of an external test file (feed_id, item_id, score) in packed row order."""
    table = pq.read_table(path)
    ext = table["feed_id"].to_numpy().astype(np.int64) << 32 | table[
        "item_id"
    ].to_numpy().astype(np.int64)
    own = split.candidate_feed_ids().astype(np.int64) << 32 | np.asarray(
        split["c_item"]
    ).astype(np.int64)
    order = np.argsort(ext)
    idx = np.searchsorted(ext[order], own)
    if np.any(idx >= len(ext)) or not np.array_equal(ext[order][idx], own):
        raise ValueError(f"Keys of {path} differ from the packed split")
    return table["score"].to_numpy().astype(np.float64)[order][idx]


def _line_transforms(job):
    path, off, rows = job
    scores = np.load(path)
    if len(scores) != rows or not np.isfinite(scores).all():
        raise ValueError(f"Bad scores in {path}: {len(scores)} rows, expected {rows}")
    return feed_transforms(scores.astype(np.float64), off)


def weighted_rank_and_z(split, runs_dir, members, extras=(), workers=1):
    """Weighted means of rank and z over the lines of a mix.

    members: [(run_name, weight)] in manifest order; extras: [(parquet_path, weight)], test only.
    The sums are accumulated in member order, as in the original, to keep the bits.
    """
    off = split.c_off
    jobs = [
        (str(runs_dir / name / f"{split.name}_scores.npy"), off, split.rows)
        for name, _ in members
    ]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = pool.map(_line_transforms, jobs)
            return _accumulate(split, parts, members, extras)
    return _accumulate(split, map(_line_transforms, jobs), members, extras)


def _accumulate(split, parts, members, extras):
    tot_rank = tot_z = None
    wsum = 0.0
    for (rank, z), (_, w) in zip(parts, members):
        r, zz = rank * w, z * w
        tot_rank = r if tot_rank is None else tot_rank + r
        tot_z = zz if tot_z is None else tot_z + zz
        wsum += w
    for path, w in extras:
        rank, z = feed_transforms(external_scores(split, path), split.c_off)
        tot_rank = tot_rank + rank * w
        tot_z = tot_z + z * w
        wsum += w
    return tot_rank / wsum, tot_z / wsum, wsum


def mix_scores(mean_rank, mean_z, flags, z_eps):
    """mean(rank) + future flags + z_eps * mean(z); the operation order is fixed."""
    in_hist, in_cand = flags
    out = mean_rank + IN_HISTORY_BONUS * in_hist - IN_CANDIDATES_PENALTY * in_cand
    if z_eps:
        out = out + z_eps * mean_z
    return out
