from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from . import common as C

DAY0 = 20702
LAST_DAY = 20715
DAY_BITS = 16
HALF_LIVES = (2.0, 6.0)
TOPK = 16
D_MIN, D_MAX = 3, 10
NAMES = [f'{s}_h{h:g}' for h in HALF_LIVES for s in ('n', 'c', 'ctrx', 'u', 'u1')] + [
    'seen',
    'age',
    'idle',
    'hist_seen',
    'delta',
    'has_stats',
    'n2_pf',
    'ctrx2_pf',
    'u2_pf',
]
N_STATS = len(NAMES)
IMP_COLS, HIST_COLS = ('n', 'c', 'x'), ('u', 'u1')
N_DAYS = LAST_DAY - DAY0 + 1
NAMES_WIN = NAMES + ['win']


def stats_dir() -> Path:
    return C.STORE / 'item_stats'


def mirror_dir() -> Path:
    """the mirrored table of the forward windows (build_stats(mirror=True)), next to the backward one"""
    return C.STORE / 'item_stats_mirror'


def exam_curve(paths: list[str], log=print) -> np.ndarray:
    s = pl.concat([pl.read_parquet(p, columns=['pos', 'target']).explode(['pos', 'target']) for p in paths])
    g = s.group_by('pos').agg(c=pl.col('target').cast(pl.Int64).sum(), n=pl.len())
    c, n = np.zeros(300), np.zeros(300)
    pos = np.clip(g['pos'].to_numpy().astype(np.int64), 0, 299)
    np.add.at(c, pos, g['c'].to_numpy())
    np.add.at(n, pos, g['n'].to_numpy())
    out = np.empty(300)
    for i in range(300):
        w = 0 if i < 20 else (2 if i < 60 else 8)
        lo, hi = max(0, i - w), min(300, i + w + 1)
        out[i] = c[lo:hi].sum() / max(n[lo:hi].sum(), 1.0)
    log(
        f'examination curve from {len(paths)} files: CTR pos 0 {out[0]:.4f}, 10 {out[10]:.4f}, 50 {out[50]:.4f}, 200 {out[200]:.4f}'
    )
    return out


def _encode(frame: pl.DataFrame, cols: tuple) -> tuple[np.ndarray, np.ndarray]:
    frame = frame.sort('item_id', 'd')
    keys = frame['item_id'].cast(pl.Int64).to_numpy() * DAY_BITS + frame['d'].cast(pl.Int64).to_numpy()
    assert keys.max() < 2**32 and (np.diff(keys) > 0).all(), 'key overflow or duplicate (item, day) entries'
    d = pl.col('d').cast(pl.Float64)
    rec = frame.select(
        [
            ((pl.col(c).cast(pl.Float64) * 2.0 ** (d / h)).cum_sum().over('item_id') * 2.0 ** (-d / h))
            .log1p()
            .alias(f'{c}{h:g}')
            for h in HALF_LIVES
            for c in cols
        ]
    ).to_numpy()
    return keys.astype(np.uint32), rec.astype(np.float16)


def build_stats(
    files: str | None = None,
    chunk: int = 32,
    force: bool = False,
    curve: np.ndarray | None = None,
    log=print,
    mirror: bool = False,
) -> Path:
    out = mirror_dir() if mirror else stats_dir()
    paths = C.impression_files('train')
    rng = files or f'0:{len(paths)}'
    if (out / '.done').exists() and not force:
        built = json.loads((out / 'meta.json').read_text()).get('range')
        if built == rng:
            log(f'item stats: ready in {out} (train files {rng}), skipped (force=True rebuilds)')
            return out
        log(f'item stats: the table in {out} covers train files {built}, {rng} requested — rebuilding')
    if files:
        a, b = map(int, files.split(':'))
        paths = paths[a:b]
    t0 = time.time()
    if mirror and curve is None and (stats_dir() / '.done').exists():
        back = json.loads((stats_dir() / 'meta.json').read_text())
        curve = back['curve'] if back.get('range') == rng else None
    curve = exam_curve(paths[:: max(1, len(paths) // 32)], log) if curve is None else np.asarray(curve, np.float64)
    cs = pl.lit(pl.Series('curve', curve.astype(np.float32)))
    day = ((pl.col('timestamp').cast(pl.Int64) + 3 * 3600) // 86400 - DAY0).cast(pl.Int16).alias('d')
    imp_parts, hist_parts = [], []
    for k in range(0, len(paths), chunk):
        df = pl.concat(
            [
                pl.read_parquet(
                    p,
                    columns=[
                        'timestamp',
                        'user_id',
                        'item_id',
                        'pos',
                        'target',
                        'history__item_id',
                        'history__event_type',
                    ],
                )
                for p in paths[k : k + chunk]
            ]
        ).with_columns(day)
        df = df.filter((pl.col('d') >= 0) & (pl.col('d') < DAY_BITS))
        imp = df.select('d', 'item_id', 'pos', 'target').explode(['item_id', 'pos', 'target'])
        imp = imp.with_columns(x=cs.gather(pl.col('pos').cast(pl.Int64).clip(0, 299)))
        imp_parts.append(
            imp.group_by('item_id', 'd').agg(
                n=pl.len().cast(pl.Float32), c=pl.col('target').cast(pl.Float32).sum(), x=pl.col('x').sum()
            )
        )
        h = df.select(
            'd',
            'user_id',
            it=pl.col('history__item_id').list.head(TOPK),
            t=pl.col('history__event_type').list.head(TOPK),
        )
        h = h.explode(['it', 't']).drop_nulls('it')
        hist_parts.append(h.group_by('it', 'd', 'user_id').agg(t1=(pl.col('t') == 1).any()))
        log(f'item stats: files {k}–{min(k + chunk, len(paths))} of {len(paths)} ({time.time() - t0:.0f}s)')
        del df, imp, h
    imp = pl.concat(imp_parts).group_by('item_id', 'd').agg(pl.col('n').sum(), pl.col('c').sum(), pl.col('x').sum())
    del imp_parts
    hist = (
        pl.concat(hist_parts)
        .group_by('it', 'd', 'user_id')
        .agg(pl.col('t1').any())
        .group_by('it', 'd')
        .agg(u=pl.len().cast(pl.Float32), u1=pl.col('t1').cast(pl.Float32).sum())
        .rename({'it': 'item_id'})
    )
    del hist_parts
    if mirror:
        flip = lambda fr: fr.filter(pl.col('d') < N_DAYS).with_columns(
            d=(N_DAYS - 1 - pl.col('d').cast(pl.Int32)).cast(pl.Int16)
        )
        imp, hist = flip(imp), flip(hist)
    out.mkdir(parents=True, exist_ok=True)
    (out / '.done').unlink(missing_ok=True)
    meta = {
        'day0': DAY0,
        'last_day': LAST_DAY,
        'day_bits': DAY_BITS,
        'half_lives': list(HALF_LIVES),
        'topk': TOPK,
        'files': len(paths),
        'range': rng,
        'curve': curve.tolist(),
    }
    if mirror:
        meta['mirror'] = True
    keys, rec = _encode(imp, IMP_COLS)
    first = imp.sort('item_id', 'd').select(pl.col('d').min().over('item_id')).to_series().to_numpy().astype(np.int8)
    np.save(out / 'imp_keys.npy', keys)
    np.save(out / 'imp_rec.npy', rec)
    np.save(out / 'imp_first.npy', first)
    meta.update(imp_entries=int(len(keys)), imp_items=int(imp['item_id'].n_unique()))
    del imp, keys, rec, first
    keys, rec = _encode(hist, HIST_COLS)
    np.save(out / 'hist_keys.npy', keys)
    np.save(out / 'hist_rec.npy', rec)
    meta.update(hist_entries=int(len(keys)), hist_items=int(hist['item_id'].n_unique()))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    (out / '.done').write_text(time.strftime('%F %T'))
    size = sum(f.stat().st_size for f in out.glob('*.npy')) / 2**30
    log(
        f'item stats: {meta["imp_entries"]} impression entries ({meta["imp_items"]} items), {meta["hist_entries"]} history entries '
        f'({meta["hist_items"]} items), {size:.2f} GB in {out} ({time.time() - t0:.0f}s)'
    )
    return out


def rank_pct(v: np.ndarray, cv: np.ndarray) -> np.ndarray:
    """within-feed percentile of v [B, M] over valid slots (average rank of ties, as feats.feats_batch)"""
    V = cv[:, :, None] & cv[:, None, :]
    lt = v[:, None, :] < v[:, :, None]
    eq = v[:, None, :] == v[:, :, None]
    n = np.maximum(cv.sum(1, keepdims=True), 1)
    return ((lt & V).sum(2) + ((eq & V).sum(2) + 1) / 2 - 0.5) / n


def train_delta(feed_id: np.ndarray, day: np.ndarray, epoch: int, seed: int, two: bool = False) -> np.ndarray:
    span = np.minimum(D_MAX, day.astype(np.int64) - DAY0) - D_MIN + 1
    if two:
        span = np.full_like(span, D_MAX - D_MIN + 1)
    h = (
        feed_id.astype(np.uint64) * np.uint64(2654435761)
        + np.uint64(epoch + 1) * np.uint64(40503)
        + np.uint64(seed) * np.uint64(97)
    ) % np.uint64(1 << 31)
    return np.where(span > 0, D_MIN + h.astype(np.int64) % np.maximum(span, 1), 0)


def eval_delta(day: np.ndarray) -> np.ndarray:
    """val / test: statistics as of the last full train day"""
    return np.maximum(day.astype(np.int64) - LAST_DAY, 1)


class StatsTable:
    def __init__(self, path: Path | None = None, two: bool = False, win: bool = False):
        p = Path(path) if path else stats_dir()
        if not (p / '.done').exists():
            raise FileNotFoundError(f'no finished item statistics in {p}: run `avito-ranker-v2 build-stats`')
        self.path = p
        self.meta = json.loads((p / 'meta.json').read_text())
        assert (
            self.meta['day0'] == DAY0
            and self.meta['day_bits'] == DAY_BITS
            and tuple(self.meta['half_lives']) == HALF_LIVES
        )
        load = lambda n: np.load(p / f'{n}.npy')
        self.imp_keys, self.imp_rec, self.imp_first = load('imp_keys'), load('imp_rec'), load('imp_first')
        self.hist_keys, self.hist_rec = load('hist_keys'), load('hist_rec')
        self.imp_start, self.hist_start = self._index(self.imp_keys), self._index(self.hist_keys)
        self.mir = None
        self._flags(two, win)

    def _flags(self, two: bool, win: bool) -> None:
        self.two, self.win = bool(two), bool(win or two)
        self.names = NAMES_WIN if self.win else NAMES
        self.n_stats = len(self.names)
        if self.two and self.mir is None:
            self.mir = self._mirror()

    def _mirror(self) -> SimpleNamespace:
        """the mirrored table (≈ as much RAM again), with the attribute names of the backward one"""
        p = self.path.with_name(self.path.name + '_mirror')
        if not (p / '.done').exists():
            raise FileNotFoundError(
                f'no finished mirrored item statistics in {p}: run `python -m avito_ranker_v2.stats mirror`'
            )
        meta = json.loads((p / 'meta.json').read_text())
        if (
            not meta.get('mirror')
            or meta['day0'] != DAY0
            or meta['day_bits'] != DAY_BITS
            or tuple(meta['half_lives']) != HALF_LIVES
            or meta.get('range') != self.meta.get('range')
            or meta.get('curve') != self.meta.get('curve')
        ):
            raise ValueError(
                f'{p} is not the mirror of {self.path} (other train files, examination curve or settings): rebuild it '
                'with `python -m avito_ranker_v2.stats mirror --force`'
            )
        load = lambda n: np.load(p / f'{n}.npy')
        t = SimpleNamespace(
            meta=meta,
            imp_keys=load('imp_keys'),
            imp_rec=load('imp_rec'),
            imp_first=load('imp_first'),
            hist_keys=load('hist_keys'),
            hist_rec=load('hist_rec'),
        )
        t.imp_start, t.hist_start = self._index(t.imp_keys), self._index(t.hist_keys)
        return t

    def variant(self, two: bool = False, win: bool = False) -> 'StatsTable':
        t = copy.copy(self)
        t._flags(two, win)
        return t

    @staticmethod
    def _index(keys: np.ndarray) -> np.ndarray:
        items = (keys >> np.uint32(4)).astype(np.int64) if DAY_BITS == 16 else keys.astype(np.int64) // DAY_BITS
        n = int(items[-1]) + 2 if len(items) else 2
        start = np.zeros(n + 1, np.int32)
        np.cumsum(np.bincount(items, minlength=n), out=start[1:])
        return start

    @staticmethod
    def _lookup(keys, start, rec, item, k):
        if len(keys) == 0:
            z = np.zeros(item.shape, np.int64)
            return z.astype(bool), np.zeros(item.shape + (rec.shape[-1],)), z, z
        it = np.minimum(item.astype(np.int64), len(start) - 2)
        s = start[it].astype(np.int64)
        cnt = np.where(item < len(start) - 2, start[it + 1] - s, 0)
        j = np.arange(DAY_BITS)
        idx = np.minimum(s[..., None] + j, max(len(keys) - 1, 0))
        days = (keys[idx] % DAY_BITS).astype(np.int64) if len(keys) else np.zeros(idx.shape, np.int64)
        c = ((j < cnt[..., None]) & (days <= k[..., None])).sum(-1)
        found = (c > 0) & (k >= 0)
        e0 = np.where(found, s + c - 1, 0)
        de = np.where(found, np.take_along_axis(days, np.maximum(c - 1, 0)[..., None], -1)[..., 0], 0)
        vals = np.expm1(rec[e0].astype(np.float64))
        per = vals.shape[-1] // len(HALF_LIVES)
        decay = np.concatenate([np.repeat((2.0 ** (-(k - de) / h))[..., None], per, -1) for h in HALF_LIVES], -1)
        return found, np.where(found[..., None], vals * decay, 0.0), de, e0

    @classmethod
    def _side(cls, t, item, k):
        f_imp, P, last, e = cls._lookup(t.imp_keys, t.imp_start, t.imp_rec, item, k)
        f_his, Q, _, _ = cls._lookup(t.hist_keys, t.hist_start, t.hist_rec, item, k)
        first = t.imp_first[e].astype(np.int64)
        return f_imp, P, np.maximum(k - first, 0), np.maximum(k - last, 0), f_his, Q

    def features(
        self, item: np.ndarray, day: np.ndarray, delta: np.ndarray, cv: np.ndarray, side: str = 'both'
    ) -> np.ndarray:
        has = delta > 0
        k = np.minimum(np.where(has, day.astype(np.int64) - delta - DAY0, -1), LAST_DAY - DAY0)
        if side == 'f':
            k = np.full_like(k, -1)
        wb = np.clip(k + 1, 0, N_DAYS)
        k = np.broadcast_to(k[:, None], item.shape)
        f_imp, P, age, idle, f_his, Q = self._side(self, item, k)
        wf = np.zeros_like(wb)
        if self.two and side != 'b':
            kf = np.where(has, LAST_DAY - day.astype(np.int64) - delta, -1)
            wf = np.clip(kf + 1, 0, N_DAYS)
            if (kf >= 0).any():
                g_imp, Pf, age_f, idle_f, g_his, Qf = self._side(
                    self.mir, item, np.broadcast_to(kf[:, None], item.shape)
                )
                P = P + Pf
                if side == 'f':
                    Q, f_his = Q + Qf, f_his | g_his

                age = np.maximum(np.where(f_imp, age, 0), np.where(g_imp, age_f, 0))
                idle = np.where(f_imp & g_imp, np.minimum(idle, idle_f), np.where(g_imp, idle_f, idle))
                f_imp = f_imp | g_imp
        if self.two:
            has = (wb + wf) > 0
            delta = np.where(has, delta, 0)
        cols = []
        for j, h in enumerate(HALF_LIVES):
            n, c, x = P[..., 3 * j], P[..., 3 * j + 1], P[..., 3 * j + 2]
            u, u1 = Q[..., 2 * j], Q[..., 2 * j + 1]
            ctrx = np.log((c + 1.0) / (x + 1.0))
            if j == 0:
                n2, ctrx2, u2 = n, ctrx, u
            cols += [np.log1p(n) / 10, np.log1p(c) / 5, ctrx, np.log1p(u) / 8, np.log1p(u1) / 8]
        cols += [
            f_imp.astype(np.float64),
            np.where(f_imp, np.log1p(age) / np.log(15), 0.0),
            np.where(f_imp, np.log1p(idle) / np.log(15), 0.0),
            f_his.astype(np.float64),
            np.broadcast_to((delta / 10.0)[:, None], item.shape),
            np.broadcast_to(has[:, None].astype(np.float64), item.shape),
            rank_pct(n2, cv),
            rank_pct(ctrx2, cv),
            rank_pct(u2, cv),
        ]
        if self.win:
            cols.append(np.broadcast_to(((wb + wf) / N_DAYS)[:, None], item.shape))
        X = np.stack(cols, -1)
        X[~cv] = 0.0
        return X.astype(np.float32)


GATE_COLS, GATE_INFO = ('ctrx_h2', 'n_h2', 'u_h2'), ('u1_h2',)


def lift_rule(auc_b: float, auc_f: float, tol: float = 0.15) -> tuple[float, bool]:
    lb, lf = auc_b - 0.5, auc_f - 0.5
    return (lf / lb if lb != 0 else 1.0 if lf == 0 else float('inf')), bool(abs(lf - lb) <= tol * abs(lb) + 1e-9)


def sides_gate(
    tag: str, feeds: int = 20000, delta: int = D_MIN, min_days: int = 4, seed: int = 0, folds: int = 10, log=print
) -> dict:
    from .model import Store

    tab = StatsTable(two=True)
    st = Store(C.STORE / tag)
    d = st.day.astype(np.int64) - DAY0
    npos = np.add.reduceat(st.tgt.astype(np.int64), st.c_off[:-1])
    idx = np.flatnonzero((d - delta + 1 >= min_days) & (N_DAYS - d - delta >= min_days) & (npos > 0) & (npos < st.M))
    if not len(idx):
        raise SystemExit(
            f'{tag}: no feed with both classes and >= {min_days} train days on both sides at Δ = {delta} '
            f'(feed days {np.unique(d).tolist()}): another --train store, or a smaller --min_days'
        )
    if len(idx) > feeds:
        idx = np.sort(np.random.default_rng(seed).choice(idx, feeds, replace=False))
    idx = idx[np.argsort(st.M[idx], kind='stable')]
    names = GATE_COLS + GATE_INFO
    col = [NAMES.index(n) for n in names]
    fid, tgt, xb, xf = [], [], [], []
    i = 0
    while i < len(idx):
        j = i + 1
        while j < len(idx) and (j - i + 1) * st.M[idx[j]] <= 40000:
            j += 1
        bi = idx[i:j]
        i = j
        M = st.M[bi]
        r = np.arange(int(M.max()))
        cv = r[None] < M[:, None]
        ci = np.where(cv, st.c_off[bi][:, None] + r[None], 0)
        dl = np.full(len(bi), delta, np.int64)
        fid.append(np.repeat(st.feed_id[bi].astype(np.int64), M))
        tgt.append(st.tgt[ci][cv])
        xb.append(tab.features(st.item[ci], st.day[bi], dl, cv, side='b')[cv][:, col])
        xf.append(tab.features(st.item[ci], st.day[bi], dl, cv, side='f')[cv][:, col])
    fid, tgt, xb, xf = np.concatenate(fid), np.concatenate(tgt), np.concatenate(xb), np.concatenate(xf)
    fold = (fid * 2654435761 % (1 << 31)) % folds
    res = {'feeds': int(len(idx)), 'delta': delta, 'min_days': min_days, 'columns': {}, 'info': {}}
    log(f'sides gate on {tag}: {len(idx)} feeds with >= {min_days} train days on both sides at Δ = {delta}')
    log(
        f'  {"column":8s} {"AUC backward":>13s} {"AUC forward":>12s} {"AUC f/b":>8s} {"lift f/b":>9s} {"± se":>6s}  verdict'
    )
    for c, nm in enumerate(names):
        ab, af = C.feed_auc(fid, xb[:, c], tgt), C.feed_auc(fid, xf[:, c], tgt)
        parts = [
            (C.feed_auc(fid[m], xb[m, c], tgt[m]), C.feed_auc(fid[m], xf[m, c], tgt[m]))
            for m in (fold == q for q in range(folds))
            if m.any()
        ]
        dif = np.array([f - b for b, f in parts if np.isfinite(b) and np.isfinite(f)])
        se = float(dif.std(ddof=1) / np.sqrt(len(dif))) if len(dif) > 1 else float('nan')
        ratio, ok = lift_rule(ab, af)
        se_r = se / abs(ab - 0.5) if ab != 0.5 else float('nan')
        res['columns' if nm in GATE_COLS else 'info'][nm] = {
            'backward': round(ab, 5),
            'forward': round(af, 5),
            'auc_ratio': round(af / ab, 4),
            'lift_ratio': round(ratio, 4),
            'se_lift_ratio': round(se_r, 4),
            'ok': ok,
        }
        log(
            f'  {nm:8s} {ab:13.5f} {af:12.5f} {af / ab:8.4f} {ratio:9.3f} {se_r:6.3f}  {"within ±15%" if ok else "OUTSIDE ±15%"}'
            + ('' if nm in GATE_COLS else ' (not in the rule)')
        )
    res['fair'] = all(v['ok'] for v in res['columns'].values())
    log(
        'rule: the forward lift (AUC − 0.5) of every column within ±15% of the backward lift -> --stats2 is a fair emulation of '
        'what val / test see; otherwise use --stats_win only'
    )
    log(
        f'verdict: {"FAIR — --stats2 may be used" if res["fair"] else "NOT fair — use --stats_win only"}'
        + ('' if len(idx) >= 2000 else f' (only {len(idx)} feeds: the ± are wide, take a larger store)')
    )
    return res


def main(argv=None) -> dict | Path:
    ap = argparse.ArgumentParser(
        prog='python -m avito_ranker_v2.stats',
        description='two-sided item statistics: the mirrored table '
        'of the forward windows and the gate of train --stats2 (the backward table: avito-ranker-v2 build-stats)',
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser(
        'mirror', help='build <STORE>/item_stats_mirror/ (one more pass over train, as build-stats: ≈ 10 min, ≈ 2 GB)'
    )
    m.add_argument(
        '--files', default=None, help='range of train files A:B (default: all; must be the range of the backward table)'
    )
    m.add_argument('--chunk', type=int, default=32, help='train files per aggregation chunk')
    m.add_argument('--force', action='store_true', help='rebuild a finished table')
    s = sub.add_parser(
        'sides', help='gate of --stats2: within-feed AUC of the click, backward-only vs forward-only statistics'
    )
    s.add_argument('--train', required=True, help='train store tag (needs feeds of train days 6–7)')
    s.add_argument('--feeds', type=int, default=20000, help='feeds sampled among the eligible ones')
    s.add_argument('--delta', type=int, default=D_MIN, help='staleness of both sides (days)')
    s.add_argument('--min_days', type=int, default=4, help='train days required inside each window')
    a = ap.parse_args(argv)
    say = lambda msg: print(msg, flush=True)
    if a.cmd == 'mirror':
        return build_stats(a.files, a.chunk, force=a.force, log=say, mirror=True)
    return sides_gate(a.train, a.feeds, a.delta, a.min_days, log=say)


if __name__ == '__main__':
    from avito_ranker_v2.stats import main as _main

    sys.exit(0 if _main() is not None else 1)
