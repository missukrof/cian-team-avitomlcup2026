from __future__ import annotations

import math

import numpy as np
import torch

N_FEATURES = 41
N_OBS = 6

F5_FLOOR, F5_CEIL, F5_TOL = 1.0 / 62, 61.0 / 62, 1e-5
MSK = 10800
H96 = 96 * 3600
PUB_H = int(60.5 * 3600)
PUB_TS = 1790497920
BASE_REGULAR, BASE_RANDOM = 0.016, 0.032
MULT_LO, MULT_HI = 0.6, 1.6
EVAL_EPOCH = 0x7FFF
DF_SCALE = (4.0, 4.0, 4.0, 4.0, 10.0)
DF_CLIP = 5.0
GAP_LO = 128.0
_LG = math.log(H96) - math.log(GAP_LO)


FEATURE_NAMES = [
    'x2_past_obs',
    'x2_fut_obs',
    'x2_dens',
    'x2_q_f5_missing',
    'x2_q_f5_floor',
    'x2_q_f5_ceil',
    'x2_f30_gap',
    'x2_f30_df5',
    'x2_f30_hour',
    'x2_f30_cross_msk',
    'x2_f30_cross_utc',
    'x2_f10_gap',
    'x2_f10_df5',
    'x2_f60_df5',
    'x2_f6h_gap',
    'x2_f6h_df5',
    'x2_s30_gap',
    'x2_s30_df5',
    'x2_last_1d_df5',
    'x2_last_1d_gap',
    'x2_last_4d_df5',
    'x2_last_4d_gap',
    'x2_df5_max5',
    'x2_df5_min5',
    'x2_n_30m',
    'x2_n_6h',
    'x2_n_1d',
    'x2_n_4d',
    'x2_n_all',
    'x2_past_n1d',
    'x2_past_n4d',
    'x2_past_gap',
    'x2_past_df5',
    'x2_past2_df5',
    'x2_has_first',
    'x2_has_second',
    'x2_has_1d',
    'x2_has_4d',
    'x2_has_past',
    'x2_covered',
    'x2_f30_f5_missing',
]
assert len(FEATURE_NAMES) == N_FEATURES
FI = {n: i for i, n in enumerate(FEATURE_NAMES)}
POLICIES_TRAIN = ('train', 'natural', 'public', 'private')
POLICIES_EVAL = ('natural', 'test', 'public', 'private')


def _mix64(x) -> np.ndarray:
    """SplitMix64 finaliser (numpy uint64) - per-feed draws."""
    z = np.asarray(x, dtype=np.uint64).copy()
    with np.errstate(over='ignore'):
        z += np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z ^= z >> np.uint64(31)
    return z


def feed_uniform(feed_id: np.ndarray, epoch: int, stream: int) -> np.ndarray:
    """U[0, 1) per (feed, epoch, stream); float64, deterministic on every machine."""
    with np.errstate(over='ignore'):
        k = np.asarray(feed_id).astype(np.uint64) * np.uint64(0xD6E8FEB86659FD93) + np.uint64(
            (int(epoch) * 1_000_003 + int(stream) * 7919 + 1) & 0xFFFFFFFFFFFFFFFF
        )
    return (_mix64(_mix64(k)) >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def _s64(x: int) -> int:
    x &= (1 << 64) - 1
    return x - (1 << 64) if x >= (1 << 63) else x


_PA, _PB, _PE = _s64(0x9E3779B97F4A7C15), _s64(0xC2B2AE3D27D4EB4F), _s64(0x165667B19E3779F9)
_M1, _M2 = _s64(0xBF58476D1CE4E5B9), _s64(0x94D049BB133111EB)


def pair_uniform(pool_feed: torch.Tensor, query_feed: torch.Tensor, epoch: int) -> torch.Tensor:
    """U[0, 1) per (pool feed, query feed, epoch) as float32 with 24 random bits; int64 arithmetic wraps, shifts are made logical."""
    h = pool_feed * _PA + query_feed * _PB + _s64((int(epoch) + 1) * 0x165667B19E3779F9)
    h = (h ^ ((h >> 30) & 0x3FFFFFFFF)) * _M1
    h = (h ^ ((h >> 27) & 0x1FFFFFFFFF)) * _M2
    h = h ^ ((h >> 31) & 0x1FFFFFFFF)
    return ((h >> 8) & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)


def pair_uniform_np(pool_feed, query_feed, epoch: int) -> np.ndarray:
    """numpy twin of pair_uniform (reference for the tests)"""
    a, b = np.asarray(pool_feed, np.int64), np.asarray(query_feed, np.int64)
    with np.errstate(over='ignore'):
        h = a * np.int64(_PA) + b * np.int64(_PB) + np.int64(_s64((int(epoch) + 1) * 0x165667B19E3779F9))
        h = (h ^ ((h >> np.int64(30)) & np.int64(0x3FFFFFFFF))) * np.int64(_M1)
        h = (h ^ ((h >> np.int64(27)) & np.int64(0x1FFFFFFFFF))) * np.int64(_M2)
        h = h ^ ((h >> np.int64(31)) & np.int64(0x1FFFFFFFF))
    return ((h >> np.int64(8)) & np.int64(0xFFFFFF)).astype(np.float32) * np.float32(1.0 / 16777216.0)


def policy_horizon(feed_id: np.ndarray, policy: str) -> np.ndarray:
    """The future horizon (seconds) that the hold-out policy 'public' / 'private' asks for a train feed, BEFORE the island cuts it:
    uniform in 60.5..96 h / 0..60.5 h.  A feed whose island leaves that much room reads exactly the geometry of a test feed."""
    assert policy in ('public', 'private')
    u = feed_uniform(feed_id, EVAL_EPOCH, 6)
    return PUB_H + u * (H96 - PUB_H) if policy == 'public' else u * PUB_H


def in_super_pool(feed_id: np.ndarray, share: float) -> np.ndarray:
    return feed_uniform(feed_id, -7, 3) < share


def gap_code(dt):
    """seconds -> [0, 1]: 0 at the time quantum (128 s), 1 at 96 h, logarithmic"""
    if torch.is_tensor(dt):
        return (torch.log(dt.clamp_min(GAP_LO).to(torch.float32)) - math.log(GAP_LO)) / _LG
    return ((np.log(np.maximum(np.asarray(dt, np.float64), GAP_LO)) - math.log(GAP_LO)) / _LG).astype(np.float32)


class Calendar:
    """Days (Moscow) that hold data, their islands (runs of consecutive data days) and the seconds of data between two moments."""

    def __init__(self, feed_ts: np.ndarray):
        ts = np.asarray(feed_ts, np.int64)
        assert len(ts), 'no feeds'
        self.t_min, self.t_max = int(ts.min()), int(ts.max())
        day = (ts + MSK) // 86400
        self.d0 = int(day.min())
        cnt = np.bincount(day - self.d0)
        self.has = cnt >= 0.2 * np.median(cnt[cnt > 0])
        nd = len(cnt)
        lo, hi = np.zeros(nd, np.int64), np.zeros(nd, np.int64)
        i = 0
        while i < nd:
            j = i
            if self.has[i]:
                while j + 1 < nd and self.has[j + 1]:
                    j += 1
                lo[i : j + 1], hi[i : j + 1] = (self.d0 + i) * 86400 - MSK, (self.d0 + j + 1) * 86400 - MSK
            else:
                lo[i] = hi[i] = (self.d0 + i) * 86400 - MSK
            i = j + 1
        self.isl_lo, self.isl_hi = np.maximum(lo, self.t_min), np.minimum(hi, self.t_max)
        self.cum = np.r_[0, np.cumsum(self.has)].astype(np.int64)

    def _di(self, t):
        return np.clip((np.asarray(t, np.int64) + MSK) // 86400 - self.d0, 0, len(self.has) - 1)

    def island(self, t) -> tuple[np.ndarray, np.ndarray]:
        di = self._di(t)
        return self.isl_lo[di], self.isl_hi[di]

    def obs_before(self, t) -> np.ndarray:
        t = np.asarray(t, np.int64)
        di = self._di(t)
        inside = np.clip(t - ((self.d0 + di) * 86400 - MSK), 0, 86400)
        return self.cum[di] * 86400 + self.has[di] * inside

    def observed(self, t1, t2) -> np.ndarray:
        """seconds between t1 and t2 that fall on data days"""
        return np.maximum(self.obs_before(t2) - self.obs_before(t1), 0)


class Engine:
    """Index of the pool rows of one part (sorted by item, time) + the per-feed draws.  Tensors live on `device`."""

    def __init__(
        self,
        item,
        ts,
        feed,
        user,
        f,
        *,
        all_feed_ts,
        device,
        train: bool,
        super_pool: float = 1.0,
        probe: int = 96,
        bank: dict | None = None,
        mult: tuple = (MULT_LO, MULT_HI),
    ):
        item, ts = np.asarray(item, np.int64), np.asarray(ts, np.int64)
        feed, user, f = np.asarray(feed, np.int64), np.asarray(user, np.int64), np.asarray(f, np.float32)
        assert len(item) == len(ts) == len(feed) == len(user) == len(f) and f.shape[1:] == (5,)
        assert (item >= 0).all() and (item < (1 << 31)).all() and (ts >= 0).all() and (ts < (1 << 32)).all()
        assert 0 < super_pool <= 1.0 and probe >= 8
        self.mult_lo, self.mult_hi = float(mult[0]), float(mult[1])
        assert 0 < self.mult_lo <= self.mult_hi and self.mult_hi > 1.0, f'bad density multiplier range {mult}'
        if train:
            assert super_pool >= BASE_RANDOM * self.mult_hi - 1e-9, (
                f'the super-pool {super_pool} is smaller than the largest pool share {BASE_RANDOM * self.mult_hi}'
            )
        key = (item << 32) | ts
        o = np.argsort(key, kind='stable')
        t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a[o].astype(dt))).to(device)
        self.key, self.feed, self.user, self.f = (
            t(key, np.int64),
            t(feed, np.int64),
            t(user, np.int64),
            t(f, np.float32),
        )
        self.n, self.device, self.train, self.super_pool, self.probe = (
            len(item),
            torch.device(device),
            bool(train),
            float(super_pool),
            int(probe),
        )
        self.cal = Calendar(all_feed_ts)
        self.bank = {k: np.sort(np.asarray(v, np.int64)) for k, v in (bank or {}).items()}
        self.stat = dict(rows=0, covered=0, truncated=0)

    @classmethod
    def build(
        cls,
        splits: list,
        *,
        device,
        train: bool,
        super_pool: float = 0.08,
        probe: int = 96,
        bank: dict | None = None,
        mult: tuple = (MULT_LO, MULT_HI),
    ) -> 'Engine':
        """splits: ln.data.Split objects whose feeds form the pool (train: one split; val: [val, test]; test: [test])."""
        it, ts, fd, us, ff, all_ts = [], [], [], [], [], []
        for sp in splits:
            assert sp.item is not None, 'the split was loaded without item ids'
            keep = in_super_pool(sp.feed_id, super_pool) if train else np.ones(sp.nf, bool)
            feeds = np.flatnonzero(keep)
            rows = sp.rows_of(feeds)
            code = np.repeat(feeds, sp.M_np[feeds])
            it.append(sp.item[rows])
            ts.append(sp.ts[code])
            fd.append(sp.feed_id[code])
            us.append(sp.user_id[code])
            ff.append(sp.c_f[torch.from_numpy(rows).to(sp.c_f.device)].float().cpu().numpy())
            all_ts.append(sp.ts)
        cat = np.concatenate
        return cls(
            cat(it),
            cat(ts),
            cat(fd),
            cat(us),
            cat(ff),
            all_feed_ts=cat(all_ts),
            device=device,
            train=train,
            super_pool=super_pool if train else 1.0,
            probe=probe,
            bank=bank,
            mult=mult,
        )

    def draw(self, feed_id, ts, random_order=None, *, policy: str, epoch: int = 0) -> dict:
        """-> dict of [feeds] arrays: thr (pool share of the feed; 1 = every pool row), hor / past (seconds), lmult (log of the density
        multiplier, 0 outside training), pe (the epoch of the pool draw)."""
        feed_id, ts = np.asarray(feed_id, np.int64), np.asarray(ts, np.int64)
        n = len(feed_id)
        assert policy in (POLICIES_TRAIN if self.train else POLICIES_EVAL), (
            f'policy {policy!r} is not defined for a {"train" if self.train else "val / test"} index'
        )
        if self.train:
            lo, hi = self.cal.island(ts)
            room_f, room_p = np.clip(hi - ts, 0, H96), np.clip(ts - lo, 0, H96)
            base = (
                np.where(np.asarray(random_order, bool), BASE_RANDOM, BASE_REGULAR)
                if random_order is not None
                else np.full(n, BASE_REGULAR)
            )
            if policy == 'train':
                lmult = math.log(self.mult_lo) + feed_uniform(feed_id, epoch, 1) * math.log(self.mult_hi / self.mult_lo)
                r = feed_uniform(feed_id, epoch, 2)
                hor = np.where(r < 0.10, 0.0, np.where(r < 0.25, H96, feed_uniform(feed_id, epoch, 3) * H96))
                r = feed_uniform(feed_id, epoch, 4)
                past = np.where(r < 0.20, 0.0, feed_uniform(feed_id, epoch, 5) * H96)
                pe = int(epoch)
            else:
                lmult, pe = np.zeros(n), EVAL_EPOCH
                if policy == 'natural':
                    hor, past = np.full(n, float(H96)), np.full(n, float(H96))
                else:
                    hor = policy_horizon(feed_id, policy)
                    past = H96 - hor
            return dict(
                thr=base * np.exp(lmult), hor=np.minimum(hor, room_f), past=np.minimum(past, room_p), lmult=lmult, pe=pe
            )
        hor = np.clip(self.cal.t_max - ts, 0, H96).astype(np.float64)
        past = np.clip(ts - self.cal.t_min, 0, H96).astype(np.float64)
        if policy != 'natural':
            assert policy in self.bank and len(self.bank[policy]), (
                f'no horizon bank for policy {policy!r} (the test split was not given)'
            )
            bk = self.bank[policy]
            hor = np.minimum(
                hor, bk[np.minimum((feed_uniform(feed_id, EVAL_EPOCH, 7) * len(bk)).astype(np.int64), len(bk) - 1)]
            )
        return dict(thr=np.ones(n), hor=hor, past=past, lmult=np.zeros(n), pe=EVAL_EPOCH)

    @torch.no_grad()
    def features(
        self, q_item: torch.Tensor, q_f: torch.Tensor, code: torch.Tensor, feed_id, ts, user_id, d: dict
    ) -> torch.Tensor:
        """q_item [n] int64, q_f [n, 5] float32, code [n] (row -> feed of the batch), feed_id / ts / user_id [feeds] numpy, d = draw(...)
        -> [n, N_FEATURES] float32 on the index device."""
        dev, P, N = self.device, self.probe, self.n
        n = len(q_item)
        out = torch.zeros((n, N_FEATURES), dtype=torch.float32, device=dev)
        if n == 0:
            return out
        tt = lambda a, dt: torch.from_numpy(np.ascontiguousarray(np.asarray(a).astype(dt))).to(dev)
        code = code.to(dev)
        ts_np = np.asarray(ts, np.int64)
        hor_np, past_np = np.floor(d['hor']).astype(np.int64), np.floor(d['past']).astype(np.int64)
        out[:, FI['x2_past_obs']] = tt(self.cal.observed(ts_np - past_np, ts_np) / H96, np.float32)[code]
        out[:, FI['x2_fut_obs']] = tt(self.cal.observed(ts_np, ts_np + hor_np) / H96, np.float32)[code]
        out[:, FI['x2_dens']] = tt(d['lmult'] / math.log(self.mult_hi), np.float32)[code]
        if N == 0:
            return out
        qt, qfd, qus = tt(ts_np, np.int64)[code], tt(feed_id, np.int64)[code], tt(user_id, np.int64)[code]
        hor, past = tt(hor_np, np.int64)[code], tt(past_np, np.int64)[code]
        thin = bool((np.asarray(d['thr']) < 1.0).any())
        thr = tt(np.asarray(d['thr']) / self.super_pool, np.float32)[code] if thin else None
        q_item = q_item.to(dev).long()
        q_f = q_f.to(dev).float()
        qk = (q_item << 32) | qt
        ar = torch.arange(P, device=dev)
        rows = torch.arange(n, device=dev)

        def window(start: torch.Tensor, step: int):
            ix = start[:, None] + step * ar[None]
            ok = (ix >= 0) & (ix < N)
            ix = ix.clamp(0, N - 1)
            k = self.key[ix]
            ok &= (k >> 32) == q_item[:, None]
            dt = ((k & 0xFFFFFFFF) - qt[:, None]) * step
            fd = self.feed[ix]
            el = ok & (dt > 0) & (fd != qfd[:, None]) & ~((qus[:, None] > 0) & (self.user[ix] == qus[:, None]))
            if thin:
                el &= pair_uniform(fd, qfd[:, None], d['pe']) < thr[:, None]
            return ix, dt, el, ok

        def pick(mask: torch.Tensor, ix: torch.Tensor, dt: torch.Tensor, kth: int = 0):
            if kth:
                mask = mask & (mask.cumsum(1) == kth + 1)
            has = mask.any(1)
            col = mask.to(torch.int8).argmax(1)
            return ix[rows, col], has, dt[rows, col]

        q_ok5 = q_f[:, 4] > 0

        def delta(ixs: torch.Tensor, has: torch.Tensor, j: int):
            if j == 4:
                has = has & q_ok5 & (self.f[ixs, 4] > 0)
            return torch.where(
                has, ((self.f[ixs, j] - q_f[:, j]) * DF_SCALE[j]).clamp(-DF_CLIP, DF_CLIP), torch.zeros((), device=dev)
            )

        out[:, FI['x2_q_f5_missing']] = (~q_ok5).float()
        out[:, FI['x2_q_f5_floor']] = ((q_f[:, 4] - F5_FLOOR).abs() < F5_TOL).float()
        out[:, FI['x2_q_f5_ceil']] = ((q_f[:, 4] - F5_CEIL).abs() < F5_TOL).float()

        ix, dt, el, ok = window(torch.searchsorted(self.key, qk, right=True), 1)
        self.stat['truncated'] += int((ok[:, -1] & (dt[:, -1] <= hor)).sum())
        el &= dt <= hor[:, None]
        e30 = el & (dt >= 1800)
        i30, h30, d30 = pick(e30, ix, dt)
        out[:, FI['x2_f30_gap']] = torch.where(h30, gap_code(d30), out.new_zeros(()))
        out[:, FI['x2_f30_df5']] = delta(i30, h30, 4)
        t30 = qt + d30
        out[:, FI['x2_f30_hour']] = torch.where(h30, ((t30 + MSK) % 86400).float() / 86400.0, out.new_zeros(()))
        out[:, FI['x2_f30_cross_msk']] = (h30 & (((qt + MSK) // 86400) != ((t30 + MSK) // 86400))).float()
        out[:, FI['x2_f30_cross_utc']] = (h30 & ((qt // 86400) != (t30 // 86400))).float()
        i10, h10, d10 = pick(el & (dt >= 600), ix, dt)
        out[:, FI['x2_f10_gap']] = torch.where(h10, gap_code(d10), out.new_zeros(()))
        out[:, FI['x2_f10_df5']] = delta(i10, h10, 4)
        i60, h60, _ = pick(el & (dt >= 3600), ix, dt)
        out[:, FI['x2_f60_df5']] = delta(i60, h60, 4)
        i6h, h6h, d6h = pick(el & (dt >= 21600), ix, dt)
        out[:, FI['x2_f6h_gap']] = torch.where(h6h, gap_code(d6h), out.new_zeros(()))
        out[:, FI['x2_f6h_df5']] = delta(i6h, h6h, 4)
        i2, h2, d2 = pick(e30, ix, dt, 1)
        out[:, FI['x2_s30_gap']] = torch.where(h2, gap_code(d2), out.new_zeros(()))
        out[:, FI['x2_s30_df5']] = delta(i2, h2, 4)

        def last(mask: torch.Tensor):
            has = mask.any(1)
            col = P - 1 - mask.flip(1).to(torch.int8).argmax(1)
            return ix[rows, col], has, dt[rows, col]

        il, hl1, dl = last(el & (dt >= 1800) & (dt <= 86400))
        out[:, FI['x2_last_1d_df5']] = delta(il, hl1, 4)
        out[:, FI['x2_last_1d_gap']] = torch.where(hl1, gap_code(dl), out.new_zeros(()))
        il, hl4, dl = last(el & (dt > 86400))
        out[:, FI['x2_last_4d_df5']] = delta(il, hl4, 4)
        out[:, FI['x2_last_4d_gap']] = torch.where(hl4, gap_code(dl), out.new_zeros(()))
        first5 = el & (el.cumsum(1) <= 5) & (self.f[ix, 4] > 0) & q_ok5[:, None]
        any5 = first5.any(1)
        df5 = ((self.f[ix, 4] - q_f[:, None, 4]) * DF_SCALE[4]).clamp(-DF_CLIP, DF_CLIP)
        out[:, FI['x2_df5_max5']] = torch.where(any5, df5.masked_fill(~first5, -1e9).amax(1), out.new_zeros(()))
        out[:, FI['x2_df5_min5']] = torch.where(any5, df5.masked_fill(~first5, 1e9).amin(1), out.new_zeros(()))
        cnt = lambda m: torch.log1p(m.sum(1).float()) * 0.5
        out[:, FI['x2_n_30m']] = cnt(el & (dt < 1800))
        out[:, FI['x2_n_6h']] = cnt(el & (dt >= 1800) & (dt < 21600))
        out[:, FI['x2_n_1d']] = cnt(el & (dt >= 21600) & (dt <= 86400))
        out[:, FI['x2_n_4d']] = cnt(el & (dt > 86400))
        out[:, FI['x2_n_all']] = cnt(el)
        cov = el.any(1)
        out[:, FI['x2_has_first']], out[:, FI['x2_has_second']] = h30.float(), h2.float()
        out[:, FI['x2_has_1d']], out[:, FI['x2_has_4d']], out[:, FI['x2_covered']] = (
            hl1.float(),
            hl4.float(),
            cov.float(),
        )
        out[:, FI['x2_f30_f5_missing']] = (h30 & ~(self.f[i30, 4] > 0)).float()

        ix, dt, el, ok = window(torch.searchsorted(self.key, qk, right=False) - 1, -1)
        el &= dt <= past[:, None]
        ip1, hp1, dp1 = pick(el, ix, dt)
        ip2, hp2, _ = pick(el, ix, dt, 1)
        out[:, FI['x2_past_n1d']] = cnt(el & (dt <= 86400))
        out[:, FI['x2_past_n4d']] = cnt(el & (dt > 86400))
        out[:, FI['x2_past_gap']] = torch.where(hp1, gap_code(dp1), out.new_zeros(()))

        out[:, FI['x2_past_df5']] = -delta(ip1, hp1, 4)
        ok2 = hp1 & hp2 & (self.f[ip1, 4] > 0) & (self.f[ip2, 4] > 0)
        out[:, FI['x2_past2_df5']] = torch.where(
            ok2, ((self.f[ip1, 4] - self.f[ip2, 4]) * DF_SCALE[4]).clamp(-DF_CLIP, DF_CLIP), out.new_zeros(())
        )
        out[:, FI['x2_has_past']] = hp1.float()
        self.stat['rows'] += n
        self.stat['covered'] += int(cov.sum())
        return out

    def batch(
        self, sp, b: dict, *, policy: str, epoch: int = 0, random_order: np.ndarray | None = None, out_device=None
    ) -> torch.Tensor:
        """b: Split.gather output of feeds of `sp` -> [B, M, N_FEATURES] on out_device (zeros in the padding).
        random_order [feeds of the batch] (train index only): the query feed was shown in random order."""
        cm = b['cm']
        B, M = cm.shape
        fi = b['fi'].detach().cpu().numpy()
        d = self.draw(sp.feed_id[fi], sp.ts[fi], random_order, policy=policy, epoch=epoch)
        code = torch.arange(B, device=cm.device)[:, None].expand(B, M)[cm]
        ci = b['ci'][cm].detach().cpu().numpy()
        x = self.features(torch.from_numpy(sp.item[ci]), b['f'][cm], code, sp.feed_id[fi], sp.ts[fi], sp.user_id[fi], d)
        dev = out_device if out_device is not None else cm.device
        out = torch.zeros((B, M, N_FEATURES), dtype=torch.float32, device=dev)
        out[cm.to(dev)] = x.to(dev)
        return out

    def stats(self, reset: bool = True) -> str:
        s = self.stat
        msg = f'rows {s["rows"]}, covered {s["covered"] / max(s["rows"], 1):.4f}, probe-truncated {s["truncated"] / max(s["rows"], 1):.5f}'
        if reset:
            self.stat = dict(rows=0, covered=0, truncated=0)
        return msg


def switch_off(x: torch.Tensor) -> torch.Tensor:
    """The counterfactual input 'the same observation window, nothing seen in it': the evidence columns are zeroed, the columns that
    describe the window stay.  score(x) - score(switch_off(x)) is then exactly 0 for a row whose item has no other appearance, so the
    difference is a NARROW layer (only rows with something to read move), like the future model and our f5t2."""
    x = x.clone()
    x[..., N_OBS:] = 0.0
    return x


def horizon_bank(test_ts: np.ndarray, test_user: np.ndarray) -> dict:
    """time-to-end (seconds, at most 96 h) of the SCORED test feeds: all of them / the Public part / the Private part"""
    from .data import scored_mask

    ts = np.asarray(test_ts, np.int64)
    keep = scored_mask(np.asarray(test_user, np.int64), ts)
    tte = np.clip(ts.max() - ts, 0, H96)
    pub = ts <= PUB_TS
    return dict(test=tte[keep], public=tte[keep & pub], private=tte[keep & ~pub])
