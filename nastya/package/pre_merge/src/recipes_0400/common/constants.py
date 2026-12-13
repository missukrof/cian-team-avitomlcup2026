from __future__ import annotations

import numpy as np


MSK_OFFSET = 10800
TRAIN_DAY0 = 20702
TRAIN_LAST_DAY = 20715
GAP_DAYS = (20711, 20712)
VAL_DAYS = (20718, 20720)
TEST_DAYS = (20722, 20723, 20724, 20725)
PUBLIC_TS_CUT = 1790497920


CUT_DAYS = {
    'fresh': 1 << 30,
    'k4': 20712,
    'k7': 20709,
}


N_CATS = 64
N_TYP = 16
N_SRC = 40
MAX_HIST = 256
EMB_DIM = 128


MASS_Q = (56.0, 64.0, 62.0, 64.0, 62.0)
MASS_ZERO_IDX = (1, 4)
N_MASS = 2 * len(MASS_Q) + len(MASS_ZERO_IDX)
FLOOR_TOL = 1e-4
CEIL_TOL = 3e-4


NEAR_DUP_COS_THR = 0.98
AGE_PROX_TOL = 0.003


_F4_KNOT_X = np.array(
    [
        0.0,
        1.0 / 64.0,
        2.0 / 64.0,
        4.0 / 64.0,
        8.0 / 64.0,
        16.0 / 64.0,
        24.0 / 64.0,
        32.0 / 64.0,
        44.0 / 64.0,
        56.0 / 64.0,
        63.0 / 64.0,
        1.0,
    ],
    dtype=np.float64,
)

_F4_KNOT_LOG_SEC = np.log1p(
    np.array(
        [
            0.0,
            128.0,
            900.0,
            3600.0,
            10800.0,
            43200.0,
            86400.0,
            216000.0,
            604800.0,
            1814400.0,
            5184000.0,
            7776000.0,
        ],
        dtype=np.float64,
    )
)


def f4_to_age_seconds(f4: np.ndarray) -> np.ndarray:
    """Monotone conversion from quantile-binned f4 in [0, 1] to approximate item age in seconds."""
    x = np.clip(np.asarray(f4, dtype=np.float64), 0.0, 1.0)
    log_sec = np.interp(x, _F4_KNOT_X, _F4_KNOT_LOG_SEC)
    return np.expm1(log_sec).astype(np.float32)


def moscow_day(ts: np.ndarray) -> np.ndarray:
    """Convert Unix timestamp (seconds) to Moscow integer day index."""
    return (np.asarray(ts, dtype=np.int64) + MSK_OFFSET) // 86400


def user_group_key(user_id: np.ndarray, feed_id: np.ndarray) -> np.ndarray:
    uid = np.asarray(user_id, dtype=np.int64)
    fid = np.asarray(feed_id, dtype=np.int64)
    return np.where(uid > 0, uid, -np.abs(fid) - 1)


def scored_feed_mask(feed_id: np.ndarray, user_id: np.ndarray, ts: np.ndarray) -> np.ndarray:
    fid = np.asarray(feed_id, dtype=np.int64)
    uid = np.asarray(user_id, dtype=np.int64)
    t = np.asarray(ts, dtype=np.int64)
    n = len(fid)
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    keep = uid == 0
    named = np.flatnonzero(~keep)
    if len(named):
        order = np.lexsort((fid[named], t[named], uid[named]))
        sn = named[order]
        su = uid[sn]
        is_last = np.r_[su[:-1] != su[1:], True]
        keep[sn[is_last]] = True
    return keep
