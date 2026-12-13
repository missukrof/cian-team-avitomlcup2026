from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker import future_hist as H
from avito_ranker import future_model as FM

TRAIN_W, VALID_W, REPORT_W, R1_W = tuple(range(16)), (16, 17), 18, (70, 71, 72, 73)
FULL_W = (REPORT_W,) + R1_W
READ_COLS = FM.RAW_COLS + ['user_id'] + H.HIST_COLS
COMPANION = 37


def files(data: Path, split: str) -> list[Path]:
    return sorted((data / split / 'impressions').glob('*.parquet'))


def log(m):
    print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)


def _world(args):
    data, cache, w, rate, seed, neg_keep, data_end, max_files, full_w = args
    t0 = time.time()
    meta = {
        'rate': rate,
        'world': w,
        'seed': seed,
        'neg_keep': None if w in full_w else neg_keep,
        'data_end': data_end,
        'features': FM.FEATURES,
        'h': H.H_ALL,
        'pos_recent': H.POS_RECENT,
        'companion': (w + COMPANION) % rate,
    }
    p = Path(cache) / f'world_{w}.npz'
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            if json.loads(str(z['meta'])) == meta:
                return w, 'cached', 0.0
    tr = files(Path(data), 'train')[: max_files or None]
    comp = (w + COMPANION) % rate
    both = (
        pl.scan_parquet(tr)
        .select(READ_COLS + ['target'])
        .filter((pl.col('feed_id') % rate == w) | (pl.col('feed_id') % rate == comp))
        .collect()
    )
    feeds = both.filter(pl.col('feed_id') % rate == w)
    X, Hm, y, fd, it = H.world_frames(feeds, data_end, seed, w, meta['neg_keep'], hist_feeds=both)
    del both
    tmp = p.with_suffix('.tmp.npz')
    np.savez(tmp, X=X, H=Hm, y=y, feed=fd.astype(np.int64), item=it.astype(np.int64), meta=np.array(json.dumps(meta)))
    os.replace(tmp, p)
    return (
        w,
        f'{feeds.height:,} feeds -> {len(y):,} rows ({int(y.sum()):,} clicks), H readable later feed click {np.mean(Hm[:, H.H_ALL.index("hf_fc_6h")] + Hm[:, H.H_ALL.index("hf_fc_6h_1d")] + Hm[:, H.H_ALL.index("hf_fc_1_4d")] > 0):.2%}',
        time.time() - t0,
    )


def cmd_worlds(a):
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    data_end = int(pl.scan_parquet(files(Path(a.data), 'train')).select(pl.col('timestamp').max()).collect().item())
    ws = sorted(set(TRAIN_W) | set(VALID_W) | set(FULL_W)) if not a.only else [int(x) for x in a.only.split(',')]
    log(f'worlds {ws} of 1/{a.rate}, train data end {data_end}, {a.procs} processes')
    full_w = FULL_W if a.full is None else tuple(int(x) for x in a.full.split(',') if x)
    jobs = [(a.data, a.cache, w, a.rate, a.seed, a.neg_keep, data_end, a.max_files, full_w) for w in ws]
    with get_context('spawn').Pool(a.procs) as pool:
        for w, msg, sec in pool.imap_unordered(_world, jobs):
            log(f'   world {w}: {msg} ({sec:.0f}s)')


def load(cache: Path, ws):
    parts = []
    for w in ws:
        with np.load(cache / f'world_{w}.npz', allow_pickle=False) as z:
            parts.append((z['X'], z['H'], z['y'], z['feed']))
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def test_frames(data: Path, policy_end=None):
    vf = pl.scan_parquet(files(data, 'val')).select(READ_COLS + ['target']).collect()
    tf = pl.scan_parquet(files(data, 'test')).select(READ_COLS).collect()
    vr, tr = H.rows_with_user(vf), H.rows_with_user(tf)
    src = FM.make_source(pl.concat([vr.drop('user_id'), tr.drop('user_id').select(vr.drop('user_id').columns)]))
    both = pl.concat([vf.drop('target'), tf])
    return vf, tf, vr, tr, src, H.history_events(both), H.feed_times(both)


def auc1(a: np.ndarray, b: np.ndarray) -> float:
    x = np.nan_to_num(np.concatenate([a, b]).astype(np.float64), nan=-1e18)
    r = pl.Series(x).rank('average').to_numpy()
    s = (r[len(a) :].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b))
    return float(max(s, 1 - s))


def cmd_shift(a):
    cache, data = Path(a.cache), Path(a.data)
    _, Hw, _, _ = load(cache, [REPORT_W])
    vf, tf, vr, tr, src, ev, ft = test_frames(data)
    test_end = int(tr['timestamp'].max())
    t_ts = tr['timestamp'].to_numpy().astype(np.int64)
    X = FM.feature_frame(tr, src, np.full(tr.height, test_end, np.int64), np.full(tr.height, -(1 << 40), np.int64))
    Ht = H.h_frame(tr, ev, ft, np.full(tr.height, test_end, np.int64), np.full(tr.height, -(1 << 40), np.int64), X)
    pub = t_ts <= FM.PUBLIC_TS
    rng = np.random.default_rng(0)
    iw = rng.choice(len(Hw), min(len(Hw), 1_000_000), replace=False)
    rep, drop = {}, []
    for i, c in enumerate(H.H_ALL):
        ap, aq = auc1(Hw[iw, i], Ht[pub, i]), auc1(Hw[iw, i], Ht[~pub, i])
        rep[c] = {'public': round(ap, 4), 'private': round(aq, 4)}
        if max(ap, aq) > 0.65:
            drop.append(c)
        log(
            f'   {c:<16} AUC world 18 vs Public {ap:.3f} / Private {aq:.3f}{"  -> DROPPED (A4)" if max(ap, aq) > 0.65 else ""}'
        )
    (cache / 'a4_shift.json').write_text(json.dumps({'auc': rep, 'drop': drop}, indent=1))
    log(f'A4: dropped {drop}')


def fit_pair(Zt, yt, Zv, yv, names_b, names_a, out: Path, rounds=3000):
    import lightgbm as lgb

    out.mkdir(parents=True, exist_ok=True)
    ib, ia = [H.V2_NAMES.index(c) for c in names_b], [H.V2_NAMES.index(c) for c in names_a]
    cb = [lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)]
    dB = lgb.Dataset(
        Zt[:, ib], yt, feature_name=names_b, categorical_feature=[names_b.index('cat')], free_raw_data=False
    )
    B = lgb.train(
        FM.PARAMS,
        dB,
        rounds,
        valid_sets=[lgb.Dataset(Zv[:, ib], yv, reference=dB, categorical_feature=[names_b.index('cat')])],
        valid_names=['valid'],
        callbacks=cb,
    )
    mt, mv = B.predict(Zt[:, ib], raw_score=True), B.predict(Zv[:, ib], raw_score=True)
    dA = lgb.Dataset(
        Zt[:, ia],
        yt,
        feature_name=names_a,
        categorical_feature=[names_a.index('cat')],
        init_score=mt,
        free_raw_data=False,
    )
    A = lgb.train(
        FM.PARAMS,
        dA,
        rounds,
        valid_sets=[
            lgb.Dataset(Zv[:, ia], yv, reference=dA, categorical_feature=[names_a.index('cat')], init_score=mv)
        ],
        valid_names=['valid'],
        callbacks=cb,
    )
    B.save_model(str(out / 'fm_B.txt'), num_iteration=B.best_iteration)
    A.save_model(str(out / 'fm_A.txt'), num_iteration=A.best_iteration)
    info = {
        'features_B': names_b,
        'features_A': names_a,
        'B_rounds': B.best_iteration,
        'A_rounds': A.best_iteration,
        'valid_logloss_B': B.best_score['valid']['binary_logloss'],
        'valid_logloss_A': A.best_score['valid']['binary_logloss'],
        'gain_importance_A': dict(zip(names_a, A.feature_importance('gain').round(1).tolist())),
        'sha256': {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ('fm_B.txt', 'fm_A.txt')},
    }
    (out / 'fm.json').write_text(json.dumps(info, indent=1))
    return info


def cmd_fit(a):
    cache, out = Path(a.cache), Path(a.out)
    drop = (
        set(json.loads((cache / 'a4_shift.json').read_text())['drop']) if (cache / 'a4_shift.json').exists() else set()
    )
    if not (cache / 'a4_shift.json').exists():
        sys.exit('run the A4 shift check first (rule A4 decides the H columns)')
    Xt, Ht, yt, _ = load(cache, TRAIN_W)
    Xv, Hv, yv, _ = load(cache, VALID_W)
    Zt, Zv = H.v2_matrix(Xt, Ht), H.v2_matrix(Xv, Hv)
    del Xt, Ht, Xv, Hv
    log(f'fit: {len(yt):,} training rows ({int(yt.sum()):,} clicks), valid {len(yv):,}; A4 drops {sorted(drop)}')
    i1 = fit_pair(Zt, yt, Zv, yv, FM.PRESENT, FM.FEATURES_V1, out / 'v1c')
    log(
        f'fit v1c: B {i1["B_rounds"]} / A {i1["A_rounds"]} rounds, valid logloss {i1["valid_logloss_B"]:.5f} -> {i1["valid_logloss_A"]:.5f}'
    )
    hp = [c for c in H.H_PAST if c not in drop]
    ha = [c for c in H.H_ALL if c not in drop]
    i2 = fit_pair(Zt, yt, Zv, yv, FM.PRESENT + hp, FM.FEATURES_V1 + ha, out / 'v2')
    log(
        f'fit v2: B {i2["B_rounds"]} / A {i2["A_rounds"]} rounds, valid logloss {i2["valid_logloss_B"]:.5f} -> {i2["valid_logloss_A"]:.5f}'
    )
    top = sorted(i2['gain_importance_A'].items(), key=lambda kv: -kv[1])[:15]
    log('v2 A gain importance (top 15): ' + ', '.join(f'{k} {v:.0f}' for k, v in top))


def booster(path: Path):
    import lightgbm as lgb

    return lgb.Booster(model_file=str(path))


def cmd_report(a):
    from avito_ranker.metrics import per_feed_ndcg_fast

    cache, out = Path(a.cache), Path(a.out)
    B1, A1 = booster(out / 'v1c/fm_B.txt'), booster(out / 'v1c/fm_A.txt')
    A2 = booster(out / 'v2/fm_A.txt')
    orig = (booster(Path(a.v1) / 'fm_B.txt'), booster(Path(a.v1) / 'fm_A.txt')) if a.v1 else None
    gains, per_w = [], {}
    for w in R1_W:
        X, Hm, y, fd = load(cache, [w])
        Z = H.v2_matrix(X, Hm)
        b0 = B1.predict(H.inputs(Z, B1)[0], raw_score=True)
        adj1, adj2 = H.increment_v2(A1, Z), H.increment_v2(A2, Z)
        n0, n1, n2 = (per_feed_ndcg_fast(fd, y, s)[1] for s in (b0, b0 + adj1, b0 + adj2))
        rec = {'feeds': int(len(n0)), 'b0': float(n0.mean()), 'v1c': float(n1.mean()), 'v2': float(n2.mean())}
        if orig:
            rec['v1_original'] = float(per_feed_ndcg_fast(fd, y, b0 + FM.increment(orig[1], X))[1].mean())
        per_w[str(w)] = rec
        gains.append(n2 - n1)
        log(
            f'   world {w}: b0 {rec["b0"]:.5f}, + adj v1c {rec["v1c"]:.5f}, + adj v2 {rec["v2"]:.5f}'
            + (f', + adj v1 (original) {rec["v1_original"]:.5f}' if orig else '')
        )
    g = np.concatenate(gains)
    rng = np.random.default_rng(0)
    boots = np.array([g[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)])
    p = float((boots > 0).mean())
    res = {
        'worlds': per_w,
        'gain': float(g.mean()),
        'se': float(g.std() / np.sqrt(len(g))),
        'P': p,
        'R1': bool(g.mean() >= 3e-4 and p >= 0.95),
    }
    (out / 'r1_report.json').write_text(json.dumps(res, indent=1))
    log(
        f'R1: v2 - v1c on worlds {list(R1_W)}: {res["gain"]:+.5f} ± {res["se"]:.5f}, P {p:.3f} -> {"PASS" if res["R1"] else "FAIL"}'
    )


def cmd_score(a):
    data, out = Path(a.data), Path(a.out)
    vf, tf, vr, tr, src, ev, ft = test_frames(data)
    test_end = int(tr['timestamp'].max())
    hz = FM.test_horizons(tr.select('feed_id', 'timestamp').unique()['timestamp'].to_numpy(), test_end)
    models = {m: (booster(out / m / 'fm_B.txt'), booster(out / m / 'fm_A.txt')) for m in ('v2', 'v1c')}
    vfeeds = vr.select('feed_id', 'timestamp').unique().sort('feed_id')
    far = -(1 << 40)

    def write(tag, rows, fe, X, Hm):
        Z = H.v2_matrix(X, Hm)
        for m, (B, A) in models.items():
            d = out / m
            df = pl.DataFrame(
                {
                    'feed_id': rows['feed_id'],
                    'item_id': rows['item_id'],
                    'adj': H.increment_v2(A, Z),
                    'b': B.predict(H.inputs(Z, B)[0], raw_score=True),
                    'covered': np.isfinite(X[:, FM.FEATURES.index('next_lgap')]),
                    'n_fut': X[:, [FM.FEATURES.index(c) for c in FM.COUNTS]].sum(1),
                    'fut_obs_h': X[:, FM.FEATURES.index('fut_obs_h')],
                    'covered_h': Hm[:, H.H_ALL.index('hf_feeds_4d')] > 0,
                }
            )
            df.write_parquet(d / f'fm_{tag}.parquet')
            log(
                f'   {m} {tag}: later show readable {df["covered"].mean():.1%}, later history readable {df["covered_h"].mean():.1%}, adj sd {df["adj"].std():.3f}'
            )

    for pol in ('full', 'test', 'public', 'private'):
        if pol == 'full':
            h = np.full(vfeeds.height, test_end, np.int64) - vfeeds['timestamp'].to_numpy()
        else:
            rng = np.random.default_rng([12345, ('test', 'public', 'private').index(pol)])
            h = rng.choice(hz[pol], vfeeds.height, replace=True)
        e = pl.DataFrame({'feed_id': vfeeds['feed_id'], 'fut_end': vfeeds['timestamp'].to_numpy() + h})
        r = vr.with_row_index('_o').join(e, on='feed_id', how='left').sort('_o').drop('_o')
        fe = r['fut_end'].to_numpy()
        X = FM.feature_frame(r, src, fe, np.full(r.height, far, np.int64))
        write(f'val_{pol}', r, fe, X, H.h_frame(r, ev, ft, fe, np.full(r.height, far, np.int64), X))
    fe = np.full(tr.height, test_end, np.int64)
    X = FM.feature_frame(tr, src, fe, np.full(tr.height, far, np.int64))
    write('test', tr, fe, X, H.h_frame(tr, ev, ft, fe, np.full(tr.height, far, np.int64), X))


FOLD_TRAIN = {k: [w for w in range(24) if w % 3 != k] for k in range(3)}
FOLD_STOP = {k: [w for w in (24, 25, 26) if w % 3 != k] for k in range(3)}


def cmd_folds(a):
    cache, out = Path(a.cache), Path(a.out)
    drop = set(json.loads((Path(a.a4) / 'a4_shift.json').read_text())['drop'])
    hp = [c for c in H.H_PAST if c not in drop]
    ha = [c for c in H.H_ALL if c not in drop]
    for k in range(3):
        Xt, Ht, yt, _ = load(cache, FOLD_TRAIN[k])
        Xv, Hv, yv, _ = load(cache, FOLD_STOP[k])
        info = fit_pair(
            H.v2_matrix(Xt, Ht), yt, H.v2_matrix(Xv, Hv), yv, FM.PRESENT + hp, FM.FEATURES_V1 + ha, out / f'f{k}'
        )
        log(
            f'fold {k}: trained on worlds {FOLD_TRAIN[k]}, early stop {FOLD_STOP[k]}; B {info["B_rounds"]} / A {info["A_rounds"]} rounds, '
            f'valid logloss {info["valid_logloss_B"]:.5f} -> {info["valid_logloss_A"]:.5f}'
        )
        del Xt, Ht, Xv, Hv


def _fx_frame(rows, src, ev, ft, fe, ps, A):
    X = FM.feature_frame(rows, src, fe, ps)
    Hm = H.h_frame(rows, ev, ft, fe, ps, X)
    return FM.fx_unique_keys(
        pl.DataFrame(
            {
                'feed_id': rows['feed_id'],
                'item_id': rows['item_id'],
                'adj': H.increment_v2(A, H.v2_matrix(X, Hm)).astype(np.float32),
                'cov': np.isfinite(X[:, FM.FEATURES.index('next_lgap')]).astype(np.float32),
                'obs': X[:, FM.FEATURES.index('fut_obs_h')].astype(np.float32),
            }
        )
    )


def _fx_world2(args):
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    data, w, rate, model_dir, hz, seed, keys_path, data_end, out = args
    t0 = time.time()
    p = Path(out) / f'world_{w:02d}.parquet'
    if p.exists():
        return w, -1, 0.0
    comp = (w + COMPANION) % rate
    both = (
        pl.scan_parquet(files(Path(data), 'train'))
        .select(READ_COLS + ['target'])
        .filter((pl.col('feed_id') % rate == w) | (pl.col('feed_id') % rate == comp))
        .collect()
    )
    feeds = both.filter(pl.col('feed_id') % rate == w)
    rows = H.rows_with_user(feeds)
    src = FM.make_source(rows)
    rng = np.random.default_rng([seed, w, 991])
    fd = rows.select('feed_id', 'timestamp').unique().sort('feed_id')
    ft_ = fd['timestamp'].to_numpy().astype(np.int64)
    h = rng.choice(np.asarray(hz, np.int64), fd.height, replace=True)
    pp = rng.uniform(FM.FX_PAST[0], FM.FX_PAST[1], fd.height).astype(np.int64)
    hzf = pl.DataFrame({'feed_id': fd['feed_id'], 'fut_end': np.minimum(ft_ + h, data_end), 'past_start': ft_ - pp})
    r = rows.with_row_index('_r').join(hzf, on='feed_id', how='left').sort('_r').drop('_r')
    if keys_path:
        keys = pl.scan_parquet(keys_path).filter(pl.col('feed_id') % rate == w).collect()
        r = r.join(keys, on=['feed_id', 'item_id'], how='semi')
    _, A = FM.load_models(Path(model_dir))
    d = _fx_frame(
        r, src, H.history_events(both), H.feed_times(both), r['fut_end'].to_numpy(), r['past_start'].to_numpy(), A
    )
    tmp = p.with_suffix('.tmp.parquet')
    d.write_parquet(tmp)
    os.replace(tmp, p)
    return w, d.height, time.time() - t0


def cmd_fx_inputs(a):
    data, out, md = Path(a.data), Path(a.out), Path(a.models)
    for sp in ('train', 'val', 'test'):
        (out / sp).mkdir(parents=True, exist_ok=True)
    for k in range(3):
        if not (md / f'f{k}' / 'fm_A.txt').exists():
            sys.exit(f'no fold model {md / f"f{k}"}')
    vf, tf, vr, tr, src, ev, ft = test_frames(data)
    test_end = int(tr['timestamp'].max())
    hz = FM.test_horizons(tr.select('feed_id', 'timestamp').unique()['timestamp'].to_numpy(), test_end)
    data_end = int(pl.scan_parquet(files(data, 'train')).select(pl.col('timestamp').max()).collect().item())
    jobs = [
        (str(data), w, FM.RATE, str(md / f'f{w % 3}'), hz['test'], a.seed, a.keys, data_end, str(out / 'train'))
        for w in range(FM.RATE)
    ]
    t0 = time.time()
    with get_context('spawn').Pool(a.workers) as pool:
        for w, n, sec in pool.imap_unordered(_fx_world2, jobs):
            log(
                f'   fx2 train world {w}: {"kept from before" if n < 0 else f"{n:,} rows"} ({sec:.0f}s; {time.time() - t0:.0f}s)'
            )
    models = [FM.load_models(md / f'f{k}')[1] for k in range(3)]
    vfeeds = vr.select('feed_id', 'timestamp').unique().sort('feed_id')
    hv = np.random.default_rng([12345, 0]).choice(hz['test'], vfeeds.height, replace=True)
    vend = pl.DataFrame({'feed_id': vfeeds['feed_id'], 'fut_end': vfeeds['timestamp'].to_numpy() + hv})
    vr2 = vr.with_row_index('_r').join(vend, on='feed_id', how='left').sort('_r').drop('_r')
    tr2 = tr.with_columns(pl.lit(test_end, pl.Int64).alias('fut_end'))
    info = {'rate': FM.RATE, 'folds': 3, 'models': str(md), 'companion': COMPANION}
    for name, rows in (('val', vr2), ('test', tr2)):
        parts = []
        for k in range(3):
            r = rows.filter(pl.col('feed_id') % 3 == k)
            parts.append(
                _fx_frame(r, src, ev, ft, r['fut_end'].to_numpy(), np.full(r.height, -(1 << 40), np.int64), models[k])
            )
        d = pl.concat(parts)
        d.write_parquet(out / name / 'fm.parquet')
        info[name] = {'rows': d.height, 'covered': float(d['cov'].mean()), 'adj_sd': float(d['adj'].std())}
        log(f'   fx2 {name}: {d.height:,} rows, later show readable {d["cov"].mean():.1%}, adj sd {d["adj"].std():.3f}')
    t = (
        pl.scan_parquet(sorted((out / 'train').glob('world_*.parquet')))
        .select(pl.col('cov').mean(), pl.col('adj').std(), pl.len())
        .collect()
    )
    info['train'] = {'rows': int(t[0, 2]), 'covered': float(t[0, 0]), 'adj_sd': float(t[0, 1])}
    log(
        f'   fx2 train: {info["train"]["rows"]:,} rows, later show readable {info["train"]["covered"]:.1%}, adj sd {info["train"]["adj_sd"]:.3f}'
    )
    (out / 'fx.json').write_text(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('worlds', 'shift', 'fit', 'report', 'score', 'folds', 'fx-inputs'):
        s = sub.add_parser(name)
        if name in ('worlds', 'shift', 'score', 'fx-inputs'):
            s.add_argument('--data', required=True)
        if name in ('worlds', 'shift', 'fit', 'report', 'folds'):
            s.add_argument('--cache', required=True)
        if name in ('fit', 'report', 'score', 'folds', 'fx-inputs'):
            s.add_argument('--out', required=True)
        if name == 'folds':
            s.add_argument(
                '--a4', required=True, help='the cache folder holding a4_shift.json (rule A4 decides the H columns)'
            )
        if name == 'fx-inputs':
            s.add_argument('--models', required=True, help='folder with f0 / f1 / f2 fold models')
            s.add_argument('--keys', default=None, help="parquet (feed_id, item_id) of the student store's train rows")
            s.add_argument('--workers', type=int, default=3)
            s.add_argument('--seed', type=int, default=0)
        if name == 'worlds':
            s.add_argument('--procs', type=int, default=4)
            s.add_argument('--rate', type=int, default=FM.RATE)
            s.add_argument('--seed', type=int, default=0)
            s.add_argument('--neg-keep', dest='neg_keep', type=float, default=0.12)
            s.add_argument('--only', default='', help='comma-separated worlds only (default: the worlds of the rules)')
            s.add_argument(
                '--full', default=None, help="comma-separated worlds that keep every row (default 18,70-73; '' = none)"
            )
            s.add_argument('--max-files', dest='max_files', type=int, default=0, help='SMOKE: first N train files only')
        if name == 'report':
            s.add_argument(
                '--v1', default=None, help='directory of the original v1 models (fm_B.txt, fm_A.txt), for a sanity row'
            )
    a = ap.parse_args()
    t0 = time.time()
    {
        'worlds': cmd_worlds,
        'shift': cmd_shift,
        'fit': cmd_fit,
        'report': cmd_report,
        'score': cmd_score,
        'folds': cmd_folds,
        'fx-inputs': cmd_fx_inputs,
    }[a.cmd](a)
    log(f'{a.cmd} done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
