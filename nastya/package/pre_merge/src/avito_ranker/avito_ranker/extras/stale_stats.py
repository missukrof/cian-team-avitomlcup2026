from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from ..data import impression_files
from ..debias import ctr_curve, load_curve, save_curve
from ..stats import DIRECTIONS, STAT_FEATURES, attach_stats, scan_item_day

LAG_MIN, LAG_MAX = 3, 9
STALE_SHIFT = 4
SPAN_MIN_SHARE = 0.01


def store_keys(out: Path, split: str) -> pl.DataFrame:
    """(feed_id, item_id, category_id, day) per row of feeds_{split}.npz, in store order."""
    with np.load(Path(out) / f'feeds_{split}.npz') as z:
        fid, off, iid, cat, day = (z[k] for k in ('feed_id', 'offsets', 'item_id', 'cat', 'day'))
    m = np.diff(off)
    return pl.DataFrame(
        {
            'feed_id': np.repeat(fid.astype(np.int64), m),
            'item_id': iid.astype(np.int64),
            'category_id': cat.astype(np.int16),
            'day': np.repeat(day.astype(np.int16), m),
        }
    )


def build_stats_dir(out: Path, stats_dir: Path, train_dir: Path, curve_path: Path, log=print) -> dict:
    """item_day / cat_day tables (stats.scan_item_day) for every item of the train / val / test stores; the CTR curve is built from
    train first when `curve_path` is missing."""
    stats_dir = Path(stats_dir)
    if (stats_dir / 'scan.json').exists():
        return json.loads((stats_dir / 'scan.json').read_text())
    if not Path(curve_path).exists():
        Path(curve_path).parent.mkdir(parents=True, exist_ok=True)
        save_curve(ctr_curve(impression_files(train_dir)), Path(curve_path))
        log(f'ctr curve -> {curve_path}')
    items = []
    for split in ('train', 'val', 'test'):
        p = Path(out) / f'feeds_{split}.npz'
        if p.exists():
            with np.load(p) as z:
                items.append(np.unique(z['item_id']))
    needed = np.unique(np.concatenate(items)).astype(np.int32)
    log(f'item stats: {len(needed):,} items')
    return scan_item_day(train_dir, needed, load_curve(Path(curve_path)), stats_dir)


def feed_lag(feed_id: pl.Expr) -> pl.Expr:
    return (LAG_MIN + (feed_id.cast(pl.UInt64) * 2246822519) % (2**32) % (LAG_MAX - LAG_MIN + 1)).cast(pl.Int32)


def train_days(stats_dir: Path) -> np.ndarray:
    """Increasing train days of the statistics tables that hold >= SPAN_MIN_SHARE of the busiest day's impressions (cat_day.parquet
    sums every train impression): the days with real data. The real train has 12 of them in 6-19 Sep (none on 15-16 Sep) plus tails
    of a few thousand impressions past midnight (20711, 20716), which are not days of data."""
    days = (
        pl.read_parquet(Path(stats_dir) / 'cat_day.parquet', columns=['day', 'n'])
        .group_by('day')
        .agg(pl.col('n').sum())
    )
    return np.sort(days.filter(pl.col('n') >= SPAN_MIN_SHARE * days['n'].max())['day'].to_numpy().astype(np.int64))


def train_span(stats_dir: Path) -> tuple[int, int]:
    """(first, last) train day = the first and last day of train_days: 20702..20715 on the real data, 14 calendar days (the tail on
    20716 must not stretch the span, or val / test would see 14 of 15 days)."""
    days = train_days(stats_dir)
    return int(days[0]), int(days[-1])


def window_share(day: pl.Expr, lag: pl.Expr | int, first: int, last: int, direction: str = 'past') -> pl.Expr:
    """Column `win`: the share of the train calendar days first..last that lie inside the visible window(s) of a feed of `day` seen with
    `lag` - past: days <= day - lag, future: days >= day + lag, both: the two together (they never overlap for lag >= 1). Calendar
    days, with or without impressions (train has none on 15-16 Sep): the column says how long the window is, it_days how full."""
    n = last - first + 1
    d, lg = day.cast(pl.Int32), (lag.cast(pl.Int32) if isinstance(lag, pl.Expr) else pl.lit(int(lag), pl.Int32))
    past = (pl.min_horizontal(d - lg, pl.lit(last, pl.Int32)) - first + 1).clip(0, n)
    future = (last - pl.max_horizontal(d + lg, pl.lit(first, pl.Int32)) + 1).clip(0, n)
    days = {'past': past, 'future': future, 'both': past + future}[direction]
    return (days / n).cast(pl.Float32)


def build(
    out: Path,
    split: str,
    stats_dir: Path,
    out_dir: Path,
    half_life_days: float = 3.0,
    smoothing: float = 20.0,
    random_lag: bool = False,
    day_shift: int = 0,
    cutoff_day: int | None = None,
    chunk_feeds: int = 150_000,
    log=print,
    direction: str = 'past',
    win: bool = False,
) -> list[Path]:
    """Parquet parts (feed_id, item_id, STAT_FEATURES) for every store row, sorted by feed_id. random_lag: lag LAG_MIN..LAG_MAX days by
    feed (train); else lag LAG_MIN. day_shift: compute as of day + shift (the val `stale` version). cutoff_day: statistics of train days
    <= cutoff_day only (lag = feed day - cutoff_day; the decay still counts from the feed's own day) - the split as if train had ended on
    that day: on val, the coverage and age the statistics have on test (stage N, versions c2 / c5).
    direction: the train days a row sees with its lag (stats.attach_stats) - past (default: the st block), both (block s2: also the days
    >= day + lag; changes train rows only - val / test have no train day after them) or future (side_gate only). win: one more
    column `win` after STAT_FEATURES - the share of the train calendar days inside the row's window(s) (window_share). Defaults = the st
    sources, byte for byte."""
    if cutoff_day is not None and (random_lag or day_shift):
        raise ValueError('cutoff_day excludes random_lag and day_shift')
    if direction not in DIRECTIONS:
        raise ValueError(f'direction must be one of {DIRECTIONS}, got {direction!r}')
    side = {} if direction == 'past' else {'direction': direction}
    span = train_span(stats_dir) if win else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = store_keys(out, split)
    if cutoff_day is not None and int(keys['day'].min()) - int(cutoff_day) < 1:
        raise ValueError(
            f'cutoff day {cutoff_day} is not before every feed day of {split} (first day {int(keys["day"].min())})'
        )
    feeds = keys['feed_id'].unique(maintain_order=True).to_numpy()
    t0 = time.time()
    parts = []
    for k, a in enumerate(range(0, len(feeds), chunk_feeds)):
        path = out_dir / f'part-{k:04d}.parquet'
        parts.append(path)
        if path.exists():
            continue
        lo, hi = int(feeds[a]), int(feeds[min(a + chunk_feeds, len(feeds)) - 1])
        chunk = keys.filter(pl.col('feed_id').is_between(lo, hi)).with_columns(
            (pl.col('day') + day_shift).cast(pl.Int16)
        )
        if random_lag:
            lags = chunk.with_columns(feed_lag(pl.col('feed_id')).alias('lag'))
        elif cutoff_day is not None:
            lags = chunk.with_columns((pl.col('day').cast(pl.Int32) - int(cutoff_day)).alias('lag'))
        else:
            lags = chunk.with_columns(pl.lit(LAG_MIN).alias('lag'))
        res = []
        for lag in sorted(lags['lag'].unique().to_list()):
            sub = lags.filter(pl.col('lag') == lag).drop('lag')
            res.append(
                attach_stats(sub, stats_dir, int(lag), half_life_days, smoothing, **side).select(
                    pl.col('feed_id').cast(pl.Int64),
                    pl.col('item_id').cast(pl.Int64),
                    *STAT_FEATURES,
                    *([window_share(pl.col('day'), int(lag), *span, direction).alias('win')] if win else []),
                )
            )
        pl.concat(res).sort('feed_id', 'item_id').write_parquet(path)
        if k % 5 == 0:
            log(
                f'stats {split}{" (random lag)" if random_lag else ""}{f" day+{day_shift}" if day_shift else ""}'
                f'{f" train days <= {cutoff_day}" if cutoff_day is not None else ""}'
                f'{f" window {direction}" if direction != "past" else ""}{f" + win (train days {span[0]}..{span[1]})" if win else ""}: '
                f'{min(a + chunk_feeds, len(feeds)):,}/{len(feeds):,} feeds | {time.time() - t0:.0f}s'
            )
    return parts


def within_feed_auc(frame: pl.DataFrame, col: str) -> pl.DataFrame:
    """(feed_id, auc) - per feed with a click and a non-click, the share of its (clicked, not clicked) candidate pairs that `col` orders
    correctly, ties 1/2 (rank-sum form); feeds without both are left out. Needs feed_id and target."""
    pos = pl.col('target') > 0
    return (
        frame.with_columns(pl.col(col).rank(method='average').over('feed_id').alias('_rank'))
        .group_by('feed_id')
        .agg(
            pl.col('_rank').filter(pos).sum().alias('r'),
            pos.sum().cast(pl.Float64).alias('p'),
            pl.len().cast(pl.Float64).alias('n'),
        )
        .filter((pl.col('p') > 0) & (pl.col('p') < pl.col('n')))
        .select(
            'feed_id',
            ((pl.col('r') - pl.col('p') * (pl.col('p') + 1) / 2) / (pl.col('p') * (pl.col('n') - pl.col('p')))).alias(
                'auc'
            ),
        )
        .sort('feed_id')
    )


GATE_FEATURES = ('it_ctr_exp', 'it_n')


def side_gate(
    out: Path,
    stats_dir: Path,
    half_life_days: float = 3.0,
    smoothing: float = 20.0,
    sample_feeds: int = 20_000,
    min_days: int = 4,
    tolerance: float = 0.15,
    seed: int = 0,
    features: tuple[str, ...] = GATE_FEATURES,
    log=print,
) -> dict:
    """Is the future side of block s2 a fair stand-in for the past one? On a sample of the train feeds whose past AND future windows
    (the feed's own st lag) both span >= min_days train calendar days, each feature is computed twice at the same lag - from the past
    side only and from the future side only - and its within-feed AUC of the click is compared on the same feeds.
    Rule, decided on the FIRST feature (it_ctr_exp; the others are printed as information, a count column may hardly separate clicks
    at all): the future side's AUC excess over 0.5 is within +-tolerance of the past side's -> s2 emulates test conditions fairly
    ("ok"); otherwise only `win` should be added (kind sw). The ratio is of the EXCESS over 0.5 (the feature's signal), not of the AUC
    itself: two AUCs of 0.50 and 0.58 differ by 14% as numbers and by everything as signals. A much stronger future side would mean
    the statistics of later days know the click (shown more after being clicked) - a leak test rows never have; a much weaker one,
    that the two sides are not exchangeable.
    Why it is cheap: feed-level arrays first, then only the sampled rows' items; the statistics tables are joined to ~sample * 31 rows.
    Returns {"ok", "eligible", "feeds", "span", "days", "coverage", "features": {name: {past, future, se, diff, diff_se, ratio, ok}}}."""
    with np.load(Path(out) / 'feeds_train.npz') as z:
        fid, off, day = z['feed_id'].astype(np.int64), z['offsets'].astype(np.int64), z['day'].astype(np.int64)
    data_days = train_days(stats_dir)
    first, last = int(data_days[0]), int(data_days[-1])
    n_days = last - first + 1
    feeds = pl.DataFrame({'feed': np.arange(len(fid)), 'feed_id': fid, 'day': day}).with_columns(
        feed_lag(pl.col('feed_id')).alias('lag')
    )
    feeds = feeds.with_columns(
        *(
            (window_share(pl.col('day'), pl.col('lag'), first, last, d) * n_days).round().cast(pl.Int32).alias(d)
            for d in ('past', 'future')
        )
    )
    elig = feeds.filter((pl.col('past') >= min_days) & (pl.col('future') >= min_days))
    if not elig.height:
        raise ValueError(
            f'no train feed has >= {min_days} train days on both sides of its lag (train days {first}..{last}, lags '
            f'{LAG_MIN}..{LAG_MAX}): lower min_days'
        )
    rng = np.random.default_rng(seed)
    take = elig[np.sort(rng.choice(elig.height, size=min(sample_feeds, elig.height), replace=False))]
    f = take['feed'].to_numpy()
    lengths = off[f + 1] - off[f]
    rows = np.repeat(off[f], lengths) + np.arange(int(lengths.sum())) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    with np.load(Path(out) / 'feeds_train.npz') as z:
        keys = pl.DataFrame(
            {
                'feed_id': np.repeat(fid[f], lengths),
                'item_id': z['item_id'][rows].astype(np.int64),
                'category_id': z['cat'][rows].astype(np.int16),
                'day': np.repeat(day[f], lengths).astype(np.int16),
                'target': z['target'][rows].astype(np.int8),
                'lag': np.repeat(take['lag'].to_numpy(), lengths),
            }
        )
    sides = {}
    for d in ('past', 'future'):
        parts = [
            attach_stats(
                keys.filter(pl.col('lag') == lag).drop('lag'),
                stats_dir,
                int(lag),
                half_life_days,
                smoothing,
                direction=d,
            ).select('feed_id', 'target', 'it_seen', *features)
            for lag in sorted(keys['lag'].unique().to_list())
        ]
        sides[d] = pl.concat(parts)
    dd = take['day'].to_numpy() - take['lag'].to_numpy(), take['day'].to_numpy() + take['lag'].to_numpy()
    res = {
        'eligible': elig.height,
        'feeds': take.height,
        'rows': keys.height,
        'span': [first, last],
        'min_days': int(min_days),
        'tolerance': float(tolerance),
        'groups': {
            f'day {d} lag {g}': n for d, g, n in take.group_by('day', 'lag').len().sort('day', 'lag').iter_rows()
        },
        'days': {
            'past': float(take['past'].mean()),
            'future': float(take['future'].mean()),
            'past_with_data': float(np.searchsorted(data_days, dd[0], side='right').mean()),
            'future_with_data': float((len(data_days) - np.searchsorted(data_days, dd[1], side='left')).mean()),
        },
        'coverage': {d: float(sides[d]['it_seen'].mean()) for d in sides},
        'features': {},
    }
    log(
        f's2 gate: {take.height:,} of {elig.height:,} eligible train feeds ({keys.height:,} rows; {res["groups"]}) | train days {first}..{last} | '
        f'window past {res["days"]["past"]:.1f} days ({res["days"]["past_with_data"]:.1f} with data), future {res["days"]["future"]:.1f} '
        f'({res["days"]["future_with_data"]:.1f} with data) | rows with statistics: past {res["coverage"]["past"]:.3f}, future '
        f'{res["coverage"]["future"]:.3f}'
    )
    for c in features:
        a = within_feed_auc(sides['past'], c).join(within_feed_auc(sides['future'], c), on='feed_id', suffix='_future')
        p, q = a['auc'].to_numpy(), a['auc_future'].to_numpy()
        se = lambda v: float(v.std() / np.sqrt(len(v)))

        ratio = float((q.mean() - 0.5) / (p.mean() - 0.5)) if abs(p.mean() - 0.5) > 3 * se(p) else None
        r = {
            'past': float(p.mean()),
            'past_se': se(p),
            'future': float(q.mean()),
            'future_se': se(q),
            'diff': float((q - p).mean()),
            'diff_se': se(q - p),
            'auc_feeds': len(p),
            'ratio': ratio,
            'ok': ratio is not None and abs(ratio - 1.0) <= tolerance,
        }
        res['features'][c] = r
        log(
            f'  {c}: within-feed AUC past {r["past"]:.4f} +- {r["past_se"]:.4f} | future {r["future"]:.4f} +- {r["future_se"]:.4f} | '
            f'future - past {r["diff"]:+.4f} +- {r["diff_se"]:.4f} ({len(p):,} feeds) | ratio of the excess over 0.5 '
            + (
                f'{ratio:.3f} -> {"within" if r["ok"] else "OUTSIDE"} +-{tolerance:.0%}'
                if ratio is not None
                else 'n/a (the past side does not separate clicks)'
            )
            + ('' if c == features[0] else ' (information)')
        )
    res['ok'] = res['features'][features[0]]['ok']
    also = [c for c in features[1:] if res['features'][c]['ratio'] is not None and not res['features'][c]['ok']]
    log(
        f'rule ({features[0]}): future within +-{tolerance:.0%} of past -> s2 is a fair emulation of test conditions; otherwise only the '
        f'`win` column should be added (extra-build --kind sw) => '
        + ('FAIR: use s2' if res['ok'] else 'NOT FAIR: add only win (sw)')
        + (f' | also outside: {", ".join(also)}' if also else '')
    )
    return res
