from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

QUANT = 128
DAY_SLOTS = 86400 // QUANT
GAP_MIN = 6 * 3600
FEED_BITS, SLOT_BITS, ITEM_BITS = 22, 14, 27
USER_BITS = 63 - SLOT_BITS - ITEM_BITS
FEED_MAX, SLOT_MAX = (1 << FEED_BITS) - 1, (1 << SLOT_BITS) - 1
KINDS = ('alive', 'expo', 'f5d')
LOSS_OF_KIND = {'alive': 'bce', 'expo': 'reg', 'f5d': 'reg'}
_NAME = re.compile(r'^(alive|expo|f5d)_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)$')


@dataclass(frozen=True)
class Channel:
    kind: str
    lo_days: float
    hi_days: float

    @property
    def name(self) -> str:
        return f'{self.kind}_{self.lo_days:g}_{self.hi_days:g}'

    @property
    def loss(self) -> str:
        return LOSS_OF_KIND[self.kind]

    def slots(self) -> tuple[int, int]:
        lo, hi = self.lo_days * DAY_SLOTS, self.hi_days * DAY_SLOTS
        if lo != int(lo) or hi != int(hi):
            raise ValueError(f'{self.name}: window bounds must be whole {QUANT} s slots ({DAY_SLOTS} per day)')
        return int(lo), int(hi)

    @classmethod
    def parse(cls, name: str) -> 'Channel':
        m = _NAME.match(name.strip())
        if not m:
            raise ValueError(f'channel {name!r}: expected <alive|expo|f5d>_<lo days>_<hi days>, e.g. alive_1_3')
        ch = cls(m.group(1), float(m.group(2)), float(m.group(3)))
        if not 0 <= ch.lo_days < ch.hi_days:
            raise ValueError(f'channel {name!r}: need 0 <= lo < hi')
        ch.slots()
        return ch


DEFAULT_CHANNELS = tuple(Channel.parse(n) for n in ('alive_0_1', 'alive_1_3', 'alive_3_6', 'expo_0_3', 'f5d_0_3'))


@dataclass(frozen=True)
class CoveredClock:
    t0: int
    gaps: tuple[tuple[int, int], ...]
    t_last: int

    @classmethod
    def from_timestamps(cls, ts: np.ndarray, min_gap: int = GAP_MIN) -> 'CoveredClock':
        u = np.unique(np.asarray(ts, dtype=np.int64))
        if not len(u):
            raise ValueError('no timestamps')
        if np.any((u - u[0]) % QUANT):
            raise ValueError(f'timestamps are not on a common {QUANT} s grid')
        d = np.diff(u)
        big = np.flatnonzero(d > min_gap)
        return cls(int(u[0]), tuple((int(u[i]), int(u[i + 1])) for i in big), int(u[-1]))

    def cut_before(self, ts: np.ndarray) -> np.ndarray:
        """Seconds cut out of the clock before each timestamp (0 before the first gap)."""
        ts = np.asarray(ts, dtype=np.int64)
        cut = np.zeros(ts.shape, np.int64)
        for a, b in self.gaps:
            if np.any((ts > a) & (ts < b)):
                raise ValueError(f'a timestamp falls inside the cut stretch ({a}, {b})')
            cut += np.where(ts >= b, (b - a) - QUANT, 0)
        return cut

    def slot(self, ts: np.ndarray) -> np.ndarray:
        """Covered-time slot (int64) of each timestamp: 0 for the first feed."""
        ts = np.asarray(ts, dtype=np.int64)
        return (ts - self.t0 - self.cut_before(ts)) // QUANT

    @property
    def last_slot(self) -> int:
        return int(self.slot(np.array([self.t_last]))[0])

    def to_dict(self) -> dict:
        return {
            't0': self.t0,
            't_last': self.t_last,
            'gaps': [list(g) for g in self.gaps],
            'last_slot': self.last_slot,
            'covered_days': round((self.last_slot + 1) / DAY_SLOTS, 3),
            'quant': QUANT,
        }


def _member(sorted_ids: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(found mask, rank) of ids in a sorted unique array."""
    r = np.searchsorted(sorted_ids, ids)
    ok = r < len(sorted_ids)
    ok[ok] = sorted_ids[r[ok]] == ids[ok]
    return ok, r


@dataclass
class FateIndex:
    key: np.ndarray
    f5: np.ndarray
    ukey: np.ndarray
    items: np.ndarray
    feeds: np.ndarray
    feed_slot: np.ndarray
    feed_user: np.ndarray
    users: np.ndarray
    clock: CoveredClock

    @classmethod
    def build(
        cls,
        item: np.ndarray,
        feed: np.ndarray,
        f5: np.ndarray,
        feed_ids: np.ndarray,
        feed_ts: np.ndarray,
        feed_users: np.ndarray,
        min_gap: int = GAP_MIN,
        anonymous_user: int = 0,
    ) -> 'FateIndex':
        feed_ids, feed_ts, feed_users = (np.asarray(a, dtype=np.int64) for a in (feed_ids, feed_ts, feed_users))
        order = np.argsort(feed_ids, kind='stable')
        feed_ids, feed_ts, feed_users = feed_ids[order], feed_ts[order], feed_users[order]
        if len(feed_ids) and np.any(np.diff(feed_ids) == 0):
            raise ValueError('repeated feed ids in the feed table')
        if len(feed_ids) > FEED_MAX + 1:
            raise ValueError(f'{len(feed_ids):,} feeds do not fit {FEED_BITS} bits')
        clock = CoveredClock.from_timestamps(feed_ts, min_gap)
        feed_slot = clock.slot(feed_ts)
        if feed_slot.max(initial=0) > SLOT_MAX:
            raise ValueError(
                f'covered time of {feed_slot.max() / DAY_SLOTS:.1f} days does not fit {SLOT_BITS} bits of {QUANT} s slots'
            )
        known = feed_users != anonymous_user
        users = np.unique(feed_users[known])
        if len(users) >= 1 << USER_BITS:
            raise ValueError(f'{len(users):,} users do not fit {USER_BITS} bits')
        feed_user = np.zeros(len(feed_ids), np.int64)
        feed_user[known] = np.searchsorted(users, feed_users[known]) + 1
        item, feed = np.asarray(item, dtype=np.int64), np.asarray(feed, dtype=np.int64)
        items = np.unique(item)
        if len(items) >= 1 << ITEM_BITS:
            raise ValueError(f'{len(items):,} items do not fit {ITEM_BITS} bits')
        ok, fr = _member(feed_ids, feed)
        if not ok.all():
            raise ValueError(f'{int((~ok).sum()):,} impressions of feeds missing from the feed table')
        ir = np.searchsorted(items, item)
        del item, ok
        slot = feed_slot[fr]
        o = np.argsort((ir << (SLOT_BITS + FEED_BITS)) | (slot << FEED_BITS) | fr, kind='stable')
        key_sorted = ((ir << (SLOT_BITS + FEED_BITS)) | (slot << FEED_BITS) | fr)[o]
        f5_sorted = np.asarray(f5, dtype=np.float32)[o]
        del o
        user = feed_user[fr]
        del fr
        ku = user > 0
        ukey = np.sort(((user[ku] - 1) << (ITEM_BITS + SLOT_BITS)) | (ir[ku] << SLOT_BITS) | slot[ku])
        return cls(key_sorted, f5_sorted, ukey, items, feed_ids, feed_slot, feed_user, users, clock)

    @property
    def n_rows(self) -> int:
        return len(self.key)


def _bound(ir: np.ndarray, slot: np.ndarray) -> np.ndarray:
    return (ir << (SLOT_BITS + FEED_BITS)) | (np.clip(slot, 0, SLOT_MAX) << FEED_BITS) | FEED_MAX


def _ubound(ur: np.ndarray, ir: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """The same for the (user, item, slot) key."""
    return (ur << (ITEM_BITS + SLOT_BITS)) | (ir << SLOT_BITS) | np.clip(slot, 0, SLOT_MAX)


def fate_values(
    index: FateIndex, row_feed: np.ndarray, row_item: np.ndarray, channels=DEFAULT_CHANNELS, chunk: int = 5_000_000
) -> np.ndarray:
    row_feed, row_item = np.asarray(row_feed, dtype=np.int64), np.asarray(row_item, dtype=np.int64)
    channels = tuple(channels)
    out = np.full((len(row_feed), len(channels)), np.nan, np.float32)
    last = index.clock.last_slot
    win = [c.slots() for c in channels]
    bounds = sorted({b for w in win for b in w})
    for a in range(0, len(row_feed), chunk):
        fq, iq = row_feed[a : a + chunk], row_item[a : a + chunk]
        okf, fr = _member(index.feeds, fq)
        oki, ir = _member(index.items, iq)
        if not (okf.all() and oki.all()):
            raise ValueError(
                f'{int((~okf).sum()):,} query feeds / {int((~oki).sum()):,} query items are not in the index'
            )
        s0 = index.feed_slot[fr]
        own = (ir << (SLOT_BITS + FEED_BITS)) | (s0 << FEED_BITS) | fr
        p = np.searchsorted(index.key, own)
        hit = p < len(index.key)
        hit[hit] = index.key[p[hit]] == own[hit]
        if not hit.all():
            raise ValueError(
                f'{int((~hit).sum()):,} query rows are not impressions of the index (wrong split or items filtered out)'
            )
        f5_now = index.f5[p]
        user = index.feed_user[fr]
        known = user > 0
        pos = {b: np.searchsorted(index.key, _bound(ir, s0 + b), side='right') for b in bounds}
        upos = {}
        if known.any():
            ur, irk, sk = user[known] - 1, ir[known], s0[known]
            upos = {b: np.searchsorted(index.ukey, _ubound(ur, irk, sk + b), side='right') for b in bounds}
        for k, (c, (lo, hi)) in enumerate(zip(channels, win)):
            observed = s0 + hi <= last
            n_all = pos[hi] - pos[lo]
            n_same = np.zeros(len(fq), np.int64)
            if known.any():
                n_same[known] = upos[hi] - upos[lo]
            n_other = n_all - n_same
            if c.kind == 'alive':
                v = (n_other > 0).astype(np.float32)
            elif c.kind == 'expo':
                v = np.log1p(n_other).astype(np.float32)
            else:
                has = n_all > 0
                v = np.full(len(fq), np.nan, np.float32)
                v[has] = index.f5[pos[hi][has] - 1] - f5_now[has]
            out[a : a + chunk, k] = np.where(observed, v, np.nan)
    return out


FEED_COLUMNS = ['feed_id', 'timestamp', 'user_id']


def scan_impressions(files: list[Path], items_needed: np.ndarray | None = None, log=print) -> dict[str, np.ndarray]:
    need = None if items_needed is None else np.unique(np.asarray(items_needed, dtype=np.int64))
    parts = {'item': [], 'feed': [], 'f5': []}
    ftab = {'feed_ids': [], 'feed_ts': [], 'feed_users': []}
    t0 = time.time()
    for k, f in enumerate(files):
        d = pl.read_parquet(f, columns=FEED_COLUMNS + ['item_id', 'f5'])
        ftab['feed_ids'].append(d['feed_id'].cast(pl.Int64).to_numpy())
        ftab['feed_ts'].append(d['timestamp'].cast(pl.Int64).to_numpy())
        ftab['feed_users'].append(d['user_id'].cast(pl.Int64).to_numpy())
        e = d.select(pl.col('feed_id').cast(pl.Int64), 'item_id', 'f5').explode(['item_id', 'f5'])
        item = e['item_id'].cast(pl.Int64).to_numpy()
        keep = slice(None) if need is None else _member(need, item)[0]
        parts['item'].append(item[keep])
        parts['feed'].append(e['feed_id'].to_numpy()[keep].astype(np.int32))
        parts['f5'].append(e['f5'].cast(pl.Float32).to_numpy()[keep])
        if (k + 1) % 64 == 0 or k + 1 == len(files):
            log(
                f'fate scan: {k + 1}/{len(files)} files, {sum(len(x) for x in parts["item"]):,} impressions kept | {time.time() - t0:.0f}s'
            )
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out.update({k: np.concatenate(v) for k, v in ftab.items()})
    if np.isnan(out['f5']).any():
        raise ValueError('missing f5 values in the impressions')
    return out


def build_index(
    files: list[Path], items_needed: np.ndarray | None = None, min_gap: int = GAP_MIN, log=print
) -> FateIndex:
    s = scan_impressions(files, items_needed, log)
    t0 = time.time()
    idx = FateIndex.build(s['item'], s['feed'], s['f5'], s['feed_ids'], s['feed_ts'], s['feed_users'], min_gap)
    log(
        f'fate index: {idx.n_rows:,} impressions of {len(idx.items):,} items in {len(idx.feeds):,} feeds, {len(idx.users):,} known users | '
        f'clock {idx.clock.to_dict()} | {time.time() - t0:.0f}s'
    )
    return idx


def fate_path(out: Path, split: str = 'train') -> Path:
    return Path(out) / f'fate_{split}.npz'


def summarize(values: np.ndarray, channels, day: np.ndarray | None = None, target: np.ndarray | None = None) -> dict:
    info = {}
    for k, c in enumerate(channels):
        v = values[:, k].astype(np.float64)
        ob = np.isfinite(v)
        d = {
            'observed': float(ob.mean()),
            'mean': float(v[ob].mean()) if ob.any() else None,
            'sd': float(v[ob].std()) if ob.any() else None,
            'loss': c.loss,
        }
        if day is not None and ob.any():
            dd = {}
            for u in np.unique(day):
                m = (day == u) & ob
                if m.any():
                    dd[str(int(u))] = [
                        round(float(m.sum() / max((day == u).sum(), 1)), 4),
                        round(float(v[m].mean()), 4),
                    ]
            d['by_day_observed_mean'] = dd
        if target is not None and c.kind == 'alive' and ob.any():
            t = target.astype(np.float64)
            d['ctr_alive_dead'] = [
                float(t[ob & (v > 0)].mean()) if (ob & (v > 0)).any() else None,
                float(t[ob & (v == 0)].mean()) if (ob & (v == 0)).any() else None,
            ]
        info[c.name] = d
    return info


def save_fate(path: Path, values: np.ndarray, channels, fingerprint: str, meta: dict) -> None:
    from ..nn.storage import save_npz_atomic

    save_npz_atomic(
        Path(path),
        {
            'values': values.astype(np.float16),
            'channels': np.array([c.name for c in channels]),
            'fingerprint': np.array(fingerprint),
        },
    )
    Path(path).with_suffix('.json').write_text(
        json.dumps(
            {
                **meta,
                'channels': [asdict(c) | {'name': c.name, 'loss': c.loss} for c in channels],
                'fingerprint': fingerprint,
            },
            indent=1,
        )
    )


def build_store_fate(
    out: Path, files: list[Path], split: str = 'train', channels=DEFAULT_CHANNELS, min_gap: int = GAP_MIN, log=print
) -> dict:
    from ..nn.distill import store_fingerprint
    from ..nn.memory import memory_report

    t0 = time.time()
    with np.load(Path(out) / f'feeds_{split}.npz') as z:
        fid, off, iid, day, tgt = (z[k] for k in ('feed_id', 'offsets', 'item_id', 'day', 'target'))
    fid, off, iid = fid.astype(np.int64), off.astype(np.int64), iid.astype(np.int64)
    idx = build_index(files, iid, min_gap, log)
    row_feed = np.repeat(fid, np.diff(off))
    vals = fate_values(idx, row_feed, iid, channels)
    clock, n_index = idx.clock.to_dict(), idx.n_rows
    del idx, row_feed
    summary = summarize(vals, channels, np.repeat(day, np.diff(off)), tgt)
    meta = {
        'split': split,
        'rows': int(len(iid)),
        'feeds': int(len(fid)),
        'files': len(files),
        'min_gap': int(min_gap),
        'index_impressions': int(n_index),
        'clock': clock,
        'seconds': round(time.time() - t0),
        'summary': summary,
    }
    save_fate(fate_path(out, split), vals, channels, store_fingerprint(fid, off, iid), meta)
    log(
        f'fate {split}: {len(iid):,} rows | '
        + ' | '.join(
            f'{k} obs {v["observed"]:.1%} mean {v["mean"]:.3f}' for k, v in summary.items() if v['mean'] is not None
        )
        + f' | {time.time() - t0:.0f}s | {memory_report()}'
    )
    return meta


@dataclass
class FateTargets:
    values: np.ndarray
    channels: tuple[Channel, ...]
    norm: dict

    @property
    def losses(self) -> tuple[str, ...]:
        return tuple(c.loss for c in self.channels)


def load_fate(
    path: Path, fingerprint: str | None = None, n_rows: int | None = None, names: list[str] | None = None
) -> FateTargets:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: build it with fate-build')
    meta = json.loads(path.with_suffix('.json').read_text())
    with np.load(path) as z:
        if fingerprint is not None and str(z['fingerprint']) != fingerprint:
            raise ValueError(
                f'{path.name} was built on another store (feeds / rows / candidates differ): rebuild it with fate-build'
            )
        have = [str(c) for c in z['channels']]
        names = have if names is None else list(names)
        missing = [n for n in names if n not in have]
        if missing or len(set(names)) != len(names) or not names:
            raise ValueError(f'fate channels {names}: the file has {have}')
        cols = [have.index(n) for n in names]
        raw = z['values']
        if n_rows is not None and raw.shape[0] != n_rows:
            raise ValueError(f'{path.name}: {raw.shape[0]} rows for a store of {n_rows}')
        values = raw[:, cols].astype(np.float32)
    channels = tuple(Channel.parse(n) for n in names)
    norm = {}
    for k, c in enumerate(channels):
        if c.loss == 'reg':
            s = meta['summary'][c.name]
            mu, sd = float(s['mean']), float(s['sd'])
            if not (math.isfinite(mu) and math.isfinite(sd) and sd > 0):
                raise ValueError(f'{path.name}: channel {c.name} has no usable spread (mean {mu}, sd {sd})')
            values[:, k] = (values[:, k] - mu) / sd
            norm[c.name] = [mu, sd]
        else:
            ob = np.isfinite(values[:, k])
            if ob.any() and not np.isin(values[ob, k], (0.0, 1.0)).all():
                raise ValueError(f'{path.name}: channel {c.name} is binary but holds other values')
    return FateTargets(values, channels, norm)


def attach_fate(store, out: Path, split: str = 'train', names: list[str] | None = None):
    from ..nn.distill import store_fingerprint

    store.fate = load_fate(
        fate_path(out, split), store_fingerprint(store.feed_id, store.offsets, store.item_id), len(store.target), names
    )
    return store


__all__ = [
    'Channel',
    'CoveredClock',
    'DEFAULT_CHANNELS',
    'FateIndex',
    'FateTargets',
    'attach_fate',
    'build_index',
    'build_store_fate',
    'fate_path',
    'fate_values',
    'load_fate',
    'save_fate',
    'scan_impressions',
    'summarize',
]
