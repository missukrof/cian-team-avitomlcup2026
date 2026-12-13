from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker import future_model as FM

TRAIN_W, VALID_W, R1_W = tuple(range(48)), (48, 49), (70, 71, 72, 73)
NEG_KEEP = 0.12
K_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
V1_DIR = Path('artifacts/future_model')
RANK_OBJ = {'x48': 'rank_xendcg', 'l48': 'lambdarank', 'x48f': 'rank_xendcg', 'l48f': 'lambdarank'}


FULL_STOP = {'x48f', 'l48f'}
MIN_ROUNDS = 200


def log(m):
    print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)


def files(data: Path, split: str) -> list[Path]:
    return sorted((data / split / 'impressions').glob('*.parquet'))


def _world(args):
    data, cache, w, full, max_files = args
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    t0 = time.time()
    tr = files(Path(data), 'train')[: max_files or None]
    FM.build_worlds(tr, Path(cache), FM.RATE, (w,), (w,) if full else (), neg_keep=NEG_KEEP, seed=0, log=lambda m: None)
    return w, time.time() - t0


def cmd_worlds(a):
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    ws = [int(x) for x in a.only.split(',')] if a.only else sorted(set(TRAIN_W) | set(VALID_W) | set(R1_W))
    full = set(R1_W) if a.full is None else {int(x) for x in a.full.split(',') if x}
    log(f'worlds {ws} (full: {sorted(full & set(ws))}), negatives {NEG_KEEP}, {a.procs} processes')
    jobs = [(a.data, a.cache, w, w in full, a.max_files) for w in ws]
    with get_context('spawn').Pool(a.procs) as pool:
        for w, sec in pool.imap_unordered(_world, jobs):
            with np.load(Path(a.cache) / f'world_{w}.npz', allow_pickle=False) as z:
                log(f'   world {w}: {len(z["y"]):,} rows, {int(z["y"].sum()):,} clicks ({sec:.0f}s)')


def load(cache: Path, ws):
    X, y, fd = FM.load_worlds(cache, ws)
    o = np.argsort(fd, kind='stable')
    return X[o], y[o], fd[o]


def groups(fd: np.ndarray) -> np.ndarray:
    cut = np.r_[0, np.flatnonzero(fd[1:] != fd[:-1]) + 1, len(fd)]
    return np.diff(cut)


def with_click(fd: np.ndarray, y: np.ndarray) -> np.ndarray:
    """row mask of the feeds that hold at least one click (a ranking objective has no gradient elsewhere)"""
    u, inv = np.unique(fd, return_inverse=True)
    return (np.bincount(inv, weights=y, minlength=len(u)) > 0)[inv]


def fit_B(Xt, yt, Xv, yv, out: Path, rounds: int):
    import lightgbm as lgb

    ip = [FM.FEATURES.index(c) for c in FM.PRESENT]
    cp = [FM.PRESENT.index('cat')]
    cb = [lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)]
    dB = lgb.Dataset(Xt[:, ip], yt, feature_name=FM.PRESENT, categorical_feature=cp)
    B = lgb.train(
        FM.PARAMS,
        dB,
        rounds,
        valid_sets=[lgb.Dataset(Xv[:, ip], yv, reference=dB, categorical_feature=cp)],
        callbacks=cb,
    )
    out.mkdir(parents=True, exist_ok=True)
    B.save_model(str(out / 'fm_B.txt'), num_iteration=B.best_iteration)
    return B


def _stop_after_min(min_rounds: int, patience: int):
    """early stopping on the first valid metric (higher is better) that never stops before min_rounds"""
    import lightgbm as lgb

    st = {'best': -np.inf, 'it': 0, 'res': None}

    def _cb(env):
        name, metric, val, higher = env.evaluation_result_list[0][:4]
        it = env.iteration + 1
        if (val > st['best']) if higher else (-val > st['best']):
            st.update(best=val if higher else -val, it=it, res=env.evaluation_result_list)
        if it >= min_rounds and it - st['it'] >= patience:
            raise lgb.callback.EarlyStopException(st['it'], st['res'])

    _cb.order = 30
    _cb.state = st
    return _cb


def fit_A(arm, Xt, yt, ft, Xv, yv, fv, mt, mv, out: Path, rounds: int, seed: int = 0, name: str = 'fm_A.txt'):
    import lightgbm as lgb

    ia = [FM.FEATURES.index(c) for c in FM.FEATURES_V1]
    ca = [FM.FEATURES_V1.index('cat')]
    prm = {**FM.PARAMS, 'seed': seed}
    if arm in RANK_OBJ:
        kt, kv = with_click(ft, yt), with_click(fv, yv)
        Xt, yt, ft, mt = Xt[kt], yt[kt], ft[kt], mt[kt]
        Xv, yv, fv, mv = Xv[kv], yv[kv], fv[kv], mv[kv]
        prm.update({'objective': RANK_OBJ[arm], 'metric': 'ndcg', 'eval_at': [1000] if arm in FULL_STOP else [10]})
        dA = lgb.Dataset(
            Xt[:, ia], yt, group=groups(ft), feature_name=FM.FEATURES_V1, categorical_feature=ca, init_score=mt
        )
        dV = lgb.Dataset(Xv[:, ia], yv, group=groups(fv), reference=dA, categorical_feature=ca, init_score=mv)
    else:
        dA = lgb.Dataset(Xt[:, ia], yt, feature_name=FM.FEATURES_V1, categorical_feature=ca, init_score=mt)
        dV = lgb.Dataset(Xv[:, ia], yv, reference=dA, categorical_feature=ca, init_score=mv)
    cb = [lgb.early_stopping(300 if arm in FULL_STOP else 100, verbose=False), lgb.log_evaluation(100)]
    if arm in FULL_STOP:
        cb = [_stop_after_min(MIN_ROUNDS, 300), lgb.log_evaluation(100)]
    A = lgb.train(prm, dA, rounds, valid_sets=[dV], callbacks=cb)
    if arm in FULL_STOP and A.best_iteration <= 0:
        A.best_iteration = cb[0].state['it']
        A.best_score = {'valid_0': {cb[0].state['res'][0][1]: cb[0].state['res'][0][2]}}
    out.mkdir(parents=True, exist_ok=True)
    A.save_model(str(out / name), num_iteration=A.best_iteration)
    return A, {
        'objective': prm['objective'],
        'rows': int(len(yt)),
        'clicks': int(yt.sum()),
        'rounds': A.best_iteration,
        'valid': {k: float(v) for k, v in A.best_score['valid_0'].items()},
        'seed': seed,
        'gain_importance': dict(zip(FM.FEATURES_V1, A.feature_importance('gain').round(1).tolist())),
    }


def cmd_fit(a):
    cache, out = Path(a.cache), Path(a.out)
    tw, vw = ints(a.train_worlds, TRAIN_W), ints(a.valid_worlds, VALID_W)
    t0 = time.time()
    Xt, yt, ft = load(cache, tw)
    Xv, yv, fv = load(cache, vw)
    log(f'fit: {len(yt):,} training rows ({int(yt.sum()):,} clicks) in {len(tw)} worlds, valid {len(yv):,}')
    bdir = out / 'c48'
    if (bdir / 'fm_B.txt').exists():
        import lightgbm as lgb

        B = lgb.Booster(model_file=str(bdir / 'fm_B.txt'))
        log('fit: B48 loaded (shared by every arm)')
    else:
        B = fit_B(Xt, yt, Xv, yv, bdir, a.rounds)
        log(f'fit: B48 {B.current_iteration()} rounds ({time.time() - t0:.0f}s)')
    ip = [FM.FEATURES.index(c) for c in FM.PRESENT]
    mt, mv = B.predict(Xt[:, ip], raw_score=True), B.predict(Xv[:, ip], raw_score=True)
    for arm in a.arms.split(','):
        d = out / arm
        if (d / 'fm_A.txt').exists():
            log(f'fit {arm}: kept from before')
            continue
        d.mkdir(parents=True, exist_ok=True)
        if arm != 'c48':
            shutil.copyfile(bdir / 'fm_B.txt', d / 'fm_B.txt')
        _, info = fit_A(arm, Xt, yt, ft, Xv, yv, fv, mt, mv, d, a.rounds)
        info.update(
            train_worlds=list(tw),
            valid_worlds=list(vw),
            neg_keep=NEG_KEEP,
            sha256={n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in ('fm_B.txt', 'fm_A.txt')},
        )
        (d / 'fm.json').write_text(json.dumps(info, indent=1))
        log(
            f'fit {arm}: {info["objective"]}, {info["rows"]:,} rows, {info["rounds"]} rounds, valid {info["valid"]} ({time.time() - t0:.0f}s)'
        )


def cmd_bag(a):
    import lightgbm as lgb

    cache, out = Path(a.cache), Path(a.out)
    src = out / a.arm
    dst = out / f'{a.arm}_bag'
    tw, vw = ints(a.train_worlds, TRAIN_W), ints(a.valid_worlds, VALID_W)
    Xt, yt, ft = load(cache, tw)
    Xv, yv, fv = load(cache, vw)
    B = lgb.Booster(model_file=str(src / 'fm_B.txt'))
    ip = [FM.FEATURES.index(c) for c in FM.PRESENT]
    mt, mv = B.predict(Xt[:, ip], raw_score=True), B.predict(Xv[:, ip], raw_score=True)
    members = [src]
    for s in (1, 2):
        d = out / f'{a.arm}_s{s}'
        if not (d / 'fm_A.txt').exists():
            d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / 'fm_B.txt', d / 'fm_B.txt')
            _, info = fit_A(a.arm, Xt, yt, ft, Xv, yv, fv, mt, mv, d, a.rounds, seed=s)
            (d / 'fm.json').write_text(json.dumps(info, indent=1))
            log(f'bag {a.arm} seed {s}: {info["rounds"]} rounds, valid {info["valid"]}')
        members.append(d)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / 'members.json').write_text(json.dumps([str(m) for m in members]))
    log(f'bag: {dst} = mean increment of {[m.name for m in members]}')


def arm_models(out: Path, arm: str):
    if arm == 'v1r':
        return FM.load_models(V1_DIR)
    d = out / arm
    if (d / 'members.json').exists():
        ms = [FM.load_models(Path(m)) for m in json.loads((d / 'members.json').read_text())]
        return ms[0][0], FM.EnsembleA([m[1] for m in ms])
    return FM.load_models(d)


def present_arms(out: Path) -> list[str]:
    arms = ['v1r']
    for d in sorted(out.iterdir()) if out.exists() else []:
        if d.is_dir() and ((d / 'fm_A.txt').exists() or (d / 'members.json').exists()) and '_s' not in d.name:
            arms.append(d.name)
    return arms


def cmd_report(a):
    from avito_ranker.metrics import per_feed_ndcg_fast

    cache, out = Path(a.cache), Path(a.out)
    rw = ints(a.report_worlds, R1_W)
    arms = present_arms(out)
    B0, _ = FM.load_models(V1_DIR)
    mods = {arm: arm_models(out, arm)[1] for arm in arms}
    nd = {arm: {k: [] for k in K_GRID} for arm in arms}
    half = []
    for i, w in enumerate(rw):
        X, y, fd = FM.load_worlds(cache, [w])
        b0 = B0.predict(FM.model_inputs(X, B0)[0], raw_score=True)
        for arm in arms:
            adj = FM.increment(mods[arm], X)
            for k in K_GRID:
                nd[arm][k].append(per_feed_ndcg_fast(fd, y, b0 + k * adj)[1])
        half.append(np.full(len(np.unique(fd)), i < len(rw) / 2))
        log(f'   world {w}: ' + ', '.join(f'{arm} {np.mean(nd[arm][1.0][-1]):.5f}' for arm in arms))
    h = np.concatenate(half)
    cat = {arm: {k: np.concatenate(v) for k, v in nd[arm].items()} for arm in arms}
    res = {'worlds': list(rw), 'arms': {}}
    best = {}
    for arm in arms:
        out_arm = np.zeros(len(h))
        ks = []
        for fit_half in (True, False):
            src = h == fit_half if (h == fit_half).any() and (h != fit_half).any() else np.ones(len(h), bool)
            k = max(K_GRID, key=lambda kk: cat[arm][kk][src].mean())
            dst = h != fit_half if (h != fit_half).any() else np.ones(len(h), bool)
            out_arm[dst] = cat[arm][k][dst]
            ks.append(k)
        best[arm] = out_arm
        res['arms'][arm] = {'ndcg_k1': float(cat[arm][1.0].mean()), 'ndcg_crossfit_k': float(out_arm.mean()), 'k': ks}
    rng = np.random.default_rng(0)

    def pair(x, y_):
        g = best[x] - best[y_]
        boots = np.array([g[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)])
        return {'gain': float(g.mean()), 'se': float(g.std() / np.sqrt(len(g))), 'P': float((boots > 0).mean())}

    for arm in arms[1:]:
        res['arms'][arm]['vs_v1r'] = pair(arm, 'v1r')
        if arm != 'c48' and 'c48' in arms:
            res['arms'][arm]['vs_c48'] = pair(arm, 'c48')
    verdict = {}
    if 'c48' in arms:
        p = res['arms']['c48']['vs_v1r']
        verdict['R1-C c48'] = bool(p['gain'] >= 2e-4 and p['P'] >= 0.95)
    for arm in arms:
        if arm.startswith(('x48', 'l48')) and 'c48' in arms:
            p, q = res['arms'][arm]['vs_v1r'], res['arms'][arm]['vs_c48']
            verdict[f'R1-X {arm}'] = bool(p['gain'] >= 3e-4 and p['P'] >= 0.95 and q['gain'] >= 1e-4 and q['P'] >= 0.90)
    res['verdict'] = verdict
    (out / 'r1_report.json').write_text(json.dumps(res, indent=1))
    for arm, r in res['arms'].items():
        extra = ''.join(
            f', {n} {r[n]["gain"]:+.5f} ± {r[n]["se"]:.5f} (P {r[n]["P"]:.3f})' for n in ('vs_v1r', 'vs_c48') if n in r
        )
        log(f'R1 {arm}: NDCG k=1 {r["ndcg_k1"]:.5f}, cross-fitted k {r["k"]} {r["ndcg_crossfit_k"]:.5f}{extra}')
    log(f'R1 verdicts: {verdict}')


def cmd_score(a):
    data, out = Path(a.data), Path(a.out)
    arms = present_arms(out) if not a.arms else a.arms.split(',')
    models = {arm: arm_models(out, arm) for arm in arms}
    vr, tr = FM.read_split_rows(files(data, 'val')), FM.read_split_rows(files(data, 'test'))
    src = FM.make_source(pl.concat([vr, tr.select(vr.columns)]))
    test_end = int(tr['timestamp'].max())
    hz = FM.test_horizons(tr.select('feed_id', 'timestamp').unique()['timestamp'].to_numpy(), test_end)
    vfeeds = vr.select('feed_id', 'timestamp').unique().sort('feed_id')
    far = -(1 << 40)
    sub = '' if a.seed == 12345 else f'draw{a.seed}'

    def write(tag, rows, fe):
        X = FM.feature_frame(rows, src, fe, np.full(rows.height, far, np.int64))
        cov = np.isfinite(X[:, FM.FEATURES.index('next_lgap')])
        nfut = X[:, [FM.FEATURES.index(c) for c in FM.COUNTS]].sum(1)
        obs = X[:, FM.FEATURES.index('fut_obs_h')]
        for arm, (B, A) in models.items():
            d = out / arm / sub if arm != 'v1r' else out / 'v1r' / sub
            d.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                {
                    'feed_id': rows['feed_id'],
                    'item_id': rows['item_id'],
                    'adj': FM.increment(A, X),
                    'b': B.predict(FM.model_inputs(X, B)[0], raw_score=True),
                    'covered': cov,
                    'n_fut': nfut,
                    'fut_obs_h': obs,
                }
            ).write_parquet(d / f'fm_{tag}.parquet')
        log(f'   {tag}: {rows.height:,} rows, later show readable {cov.mean():.1%}')

    for pol in ('full', 'test', 'public', 'private'):
        if pol == 'full':
            h = np.full(vfeeds.height, test_end, np.int64) - vfeeds['timestamp'].to_numpy()
        else:
            rng = np.random.default_rng([a.seed, ('test', 'public', 'private').index(pol)])
            h = rng.choice(hz[pol], vfeeds.height, replace=True)
        e = pl.DataFrame({'feed_id': vfeeds['feed_id'], 'fut_end': vfeeds['timestamp'].to_numpy() + h})
        r = vr.join(e, on='feed_id', how='left')
        write(f'val_{pol}', r, r['fut_end'].to_numpy())
    if not sub:
        write('test', tr, np.full(tr.height, test_end, np.int64))
    if 'v1r' in models and not sub:
        for f in ('fm_val_full.parquet', 'fm_test.parquet'):
            x = pl.read_parquet(out / 'v1r' / f).sort('feed_id', 'item_id')['adj'].to_numpy()
            y = pl.read_parquet(V1_DIR / f).sort('feed_id', 'item_id')['adj'].to_numpy()
            diff = float(np.abs(x - y).max())
            log(f'   check v1r {f}: max |adj - stored| = {diff:.2e}')
            if diff > 1e-9:
                raise SystemExit(f"v1r does not reproduce the stored {f}: the scoring path differs from the key's")


def ints(s, default):
    return tuple(int(x) for x in s.split(',')) if s else tuple(default)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('worlds', 'fit', 'report', 'bag', 'score'):
        s = sub.add_parser(name)
        if name in ('worlds', 'score'):
            s.add_argument('--data', required=True)
        if name in ('worlds', 'fit', 'report', 'bag'):
            s.add_argument('--cache', required=True)
        if name != 'worlds':
            s.add_argument('--out', required=True)
        if name in ('fit', 'bag'):
            s.add_argument('--rounds', type=int, default=4000)
            s.add_argument('--train-worlds', dest='train_worlds', default='')
            s.add_argument('--valid-worlds', dest='valid_worlds', default='')
        if name == 'fit':
            s.add_argument('--arms', default='c48,x48,l48')
        if name == 'bag':
            s.add_argument('--arm', required=True)
        if name == 'report':
            s.add_argument('--report-worlds', dest='report_worlds', default='')
        if name == 'score':
            s.add_argument('--seed', type=int, default=12345)
            s.add_argument('--arms', default='')
        if name == 'worlds':
            s.add_argument('--procs', type=int, default=3)
            s.add_argument('--only', default='')
            s.add_argument('--full', default=None)
            s.add_argument('--max-files', dest='max_files', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    {'worlds': cmd_worlds, 'fit': cmd_fit, 'report': cmd_report, 'bag': cmd_bag, 'score': cmd_score}[a.cmd](a)
    log(f'{a.cmd} done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
