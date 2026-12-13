from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker import future_model as FM

TARGETS = ('val', 'test')


def log(m):
    print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)


def split_files(data: Path, split: str) -> list[Path]:
    return sorted((data / split / 'impressions').glob('*.parquet'))


def link_root(src: Path, out: Path) -> list[str]:
    """the parallel store root; returns the names of the stores that get an xs.npy"""
    out.mkdir(parents=True, exist_ok=True)
    targets = []
    for e in sorted(src.iterdir()):
        dst = out / e.name
        if e.is_dir() and (e.name.startswith('train_') or e.name in TARGETS):
            dst.mkdir(exist_ok=True)
            for f in e.iterdir():
                if f.name in ('xs.npy', 'xc16.npy'):
                    raise SystemExit(f'{f} exists in the shared store - unexpected, stop')
                if not (dst / f.name).exists():
                    (dst / f.name).symlink_to(f.resolve())
            targets.append(e.name)
        elif not dst.exists():
            dst.symlink_to(e.resolve())
    return targets


def store_rows(store: Path) -> pl.DataFrame:
    fe, c = np.load(store / 'feeds.npz'), np.load(store / 'cand.npz')
    m = np.diff(fe['c_off']).astype(np.int64)
    return pl.DataFrame(
        {
            'feed_id': np.repeat(fe['feed_id'].astype(np.int64), m),
            'item_id': c['item'].astype(np.int64),
            'row': np.arange(int(m.sum()), dtype=np.int64),
        }
    )


def _world(args):
    os.environ.setdefault('OMP_NUM_THREADS', '3')
    files, w, model_dir, hz, data_end, tmp = args
    t0 = time.time()
    p = Path(tmp) / f'world_{w:02d}.parquet'
    if p.exists():
        return w, -1, 0.0
    rows = FM.read_split_rows([Path(f) for f in files], pl.col('feed_id') % FM.RATE == w)
    if rows.height == 0:
        pl.DataFrame(
            schema={'feed_id': pl.Int64, 'item_id': pl.Int64, 'adj': pl.Float32, 'cov': pl.Float32, 'obs': pl.Float32}
        ).write_parquet(p)
        return w, 0, time.time() - t0
    src = FM.make_source(rows)
    rng = np.random.default_rng([0, w, 991])
    feeds = rows.select('feed_id', 'timestamp').unique().sort('feed_id')
    ft = feeds['timestamp'].to_numpy().astype(np.int64)
    h = rng.choice(np.asarray(hz, np.int64), feeds.height, replace=True)
    pp = rng.uniform(FM.FX_PAST[0], FM.FX_PAST[1], feeds.height).astype(np.int64)
    hzf = pl.DataFrame({'feed_id': feeds['feed_id'], 'fut_end': np.minimum(ft + h, data_end), 'past_start': ft - pp})
    r = rows.with_row_index('_r').join(hzf, on='feed_id', how='left').sort('_r').drop('_r')
    _, A = FM.load_models(Path(model_dir))
    d = FM.fx_unique_keys(FM.fx_input_frame(r, src, r['fut_end'].to_numpy(), r['past_start'].to_numpy(), A))
    q = p.with_suffix('.part')
    d.write_parquet(q)
    os.replace(q, p)
    return w, d.height, time.time() - t0


def put(xs: np.ndarray, rows: pl.DataFrame, vals: pl.DataFrame) -> int:
    """write the values of (feed_id, item_id) into the xs rows; returns the number of rows filled"""
    j = rows.join(vals, on=['feed_id', 'item_id'], how='inner')
    r = j['row'].to_numpy()
    xs[r, 0] = j['adj'].to_numpy().astype(np.float16)
    xs[r, 1] = j['cov'].to_numpy().astype(np.float16)
    xs[r, 2] = (j['obs'].to_numpy() / 24.0).astype(np.float16)
    return len(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--stores', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument(
        '--skip-sanity', dest='skip_sanity', action='store_true', help='tests only: no coverage-ratio check'
    )
    a = ap.parse_args()
    t0 = time.time()
    data, src_root, out, md = Path(a.data), Path(a.stores), Path(a.out), Path(a.models)
    for k in range(3):
        if not (md / f'f{k}' / 'fm_A.txt').exists():
            sys.exit(f'no fold model {md / f"f{k}"}')
    if (out / '.uf_done').exists():
        log(f'{out}/.uf_done exists - nothing to do')
        return
    targets = link_root(src_root, out)
    log(f'store root {out}: {len(targets)} stores get xs.npy ({", ".join(targets[:3])}, ...)')
    tmp = out / '.uf_tmp'
    tmp.mkdir(exist_ok=True)

    keys, xs, part = {}, {}, {}
    for t in targets:
        k = store_rows(src_root / t)
        keys[t] = k
        xp = out / t / 'xs.npy.part'
        xs[t] = np.lib.format.open_memmap(xp, mode='w+', dtype=np.float16, shape=(k.height, 3))
        xs[t][:] = np.nan
        if t.startswith('train_'):
            part[t] = {
                kk[0]: v
                for kk, v in k.with_columns((pl.col('feed_id') % FM.RATE).alias('w'))
                .partition_by('w', as_dict=True)
                .items()
            }
            del keys[t]
    log(
        f'keys: {sum(sum(v.height for v in d.values()) for d in part.values()) + sum(k.height for k in keys.values()):,} rows in '
        f'{len(xs)} stores ({time.time() - t0:.0f}s)'
    )
    tr = FM.read_split_rows(split_files(data, 'test'))
    test_end = int(tr['timestamp'].max())
    hz = FM.test_horizons(tr.select('feed_id', 'timestamp').unique()['timestamp'].to_numpy(), test_end)
    train_files = [str(f) for f in split_files(data, 'train')]
    data_end = int(pl.scan_parquet(train_files).select(pl.col('timestamp').max()).collect().item())
    jobs = [(train_files, w, str(md / f'f{w % 3}'), hz['test'], data_end, str(tmp)) for w in range(FM.RATE)]
    filled = dict.fromkeys(xs, 0)
    with get_context('spawn').Pool(a.workers) as pool:
        for w, n, sec in pool.imap_unordered(_world, jobs):
            vals = pl.read_parquet(tmp / f'world_{w:02d}.parquet')
            got = 0
            for t, parts in part.items():
                rows = parts.get(w)
                if rows is not None:
                    c = put(xs[t], rows, vals)
                    filled[t] += c
                    got += c
            (tmp / f'world_{w:02d}.parquet').unlink()
            log(f'   world {w}: {vals.height:,} values -> {got:,} store rows ({sec:.0f}s; {time.time() - t0:.0f}s)')

    vr = FM.read_split_rows(split_files(data, 'val'))
    srcv = FM.make_source(pl.concat([vr, tr.select(vr.columns)]))
    vfeeds = vr.select('feed_id', 'timestamp').unique().sort('feed_id')
    hv = np.random.default_rng([12345, 0]).choice(hz['test'], vfeeds.height, replace=True)
    vend = pl.DataFrame({'feed_id': vfeeds['feed_id'], 'fut_end': vfeeds['timestamp'].to_numpy() + hv})
    vr = vr.with_row_index('_r').join(vend, on='feed_id', how='left').sort('_r').drop('_r')
    tr = tr.with_columns(pl.lit(test_end, pl.Int64).alias('fut_end'))
    models = [FM.load_models(md / f'f{k}')[1] for k in range(3)]
    info = {'models': str(md), 'train_worlds': FM.RATE}
    for name, rows in (('val', vr), ('test', tr)):
        ps = []
        for k in range(3):
            r = rows.filter(pl.col('feed_id') % 3 == k)
            ps.append(
                FM.fx_input_frame(r, srcv, r['fut_end'].to_numpy(), np.full(r.height, -(1 << 40), np.int64), models[k])
            )
        vals = FM.fx_unique_keys(pl.concat(ps))
        filled[name] = put(xs[name], keys[name], vals)
        info[name] = {'covered': float(vals['cov'].mean()), 'adj_sd': float(vals['adj'].std())}
        log(
            f'   {name}: {filled[name]:,} store rows, later show readable {vals["cov"].mean():.1%}, adj sd {vals["adj"].std():.3f}'
        )

    bad = {t: int(np.isnan(xs[t][:, 0].astype(np.float32)).sum()) for t in xs}
    covtr = float(np.mean([np.nanmean(xs[t][:, 1].astype(np.float32)) for t in xs if t.startswith('train_')]))
    info['train'] = {'covered': covtr}
    info['missing_rows'] = bad
    c = [covtr, info['val']['covered'], info['test']['covered']]
    log(
        f'checks: rows without a value {sum(bad.values()):,}; later show readable train / val / test {c[0]:.1%} / {c[1]:.1%} / {c[2]:.1%}'
    )
    if sum(bad.values()) or (not a.skip_sanity and (max(c) > 2 * min(c) or min(c) <= 0.02)):
        sys.exit('CHECKS FAILED - xs files left as .part, not used')
    names = list(xs)
    for t in names:
        xs[t].flush()
    xs.clear()
    for t in names:
        os.replace(out / t / 'xs.npy.part', out / t / 'xs.npy')
    shutil.rmtree(tmp, ignore_errors=True)
    (out / 'uf_inputs.json').write_text(json.dumps(info, indent=1))
    (out / '.uf_done').write_text(time.strftime('%F %T'))
    log(f'done in {time.time() - t0:.0f}s: {out}/*/xs.npy (3 columns: adj, cov, obs / 24)')


if __name__ == '__main__':
    main()
