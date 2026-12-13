from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CTX = ['f1', 'f2', 'f3', 'f4', 'f5', 'cat', 'M', 'rand']
VAL_FILES = (('val_fresh', 'test'), ('val_k4', 'public'), ('val_k7', 'private'))


def _say(out: Path, t0: float):
    def say(*s):
        line = f'[{time.time() - t0:6.0f}s] ' + ' '.join(str(x) for x in s)
        print(line, flush=True)
        with open(out / 'log.txt', 'a') as fh:
            fh.write(line + '\n')

    return say


def frames(a):
    """phase 1 (torch): feature frames of the fit feeds, the hold-out, val and test -> DIR/frames/*.npy"""
    import torch
    from . import data as D
    from . import x2 as X2
    from .train import hold_feeds, load_rand_p

    out, dev, t0 = Path(a.out), torch.device(a.device), time.time()
    fr = out / 'frames'
    fr.mkdir(parents=True, exist_ok=True)
    say = _say(out, t0)
    say('frames: args', json.dumps(vars(a)))
    cov_i = len(CTX) + X2.FI['x2_covered']

    def frame(eng, sp, feeds, policy, rand_flag, epoch=0, rand=None, chunk=400, keep=None):
        Xs, ys, cs = [], [], []
        for i in range(0, len(feeds), chunk):
            f = feeds[i : i + chunk]
            b = sp.gather(torch.from_numpy(f).to(sp.device))
            cm = b['cm']
            x2 = (
                eng.batch(sp, b, policy=policy, epoch=epoch, random_order=None if rand is None else rand[f])[cm]
                .cpu()
                .numpy()
            )
            loc = np.repeat(np.arange(len(f)), sp.M_np[f])
            rf = np.ones(len(loc), np.float32) if rand_flag is None else rand_flag[f][loc].astype(np.float32)
            ctx = np.c_[
                b['f'][cm].cpu().numpy(),
                b['ccat'][cm].cpu().numpy().astype(np.float32),
                sp.M_np[f][loc].astype(np.float32),
                rf,
            ]
            y = b['tgt'][cm].cpu().numpy().astype(np.int8)
            X, code = np.concatenate([ctx, x2], 1).astype(np.float32), loc + i
            if keep is not None:
                m = keep(y)
                X, y, code = X[m], y[m], code[m]
            Xs.append(X)
            ys.append(y)
            cs.append(code)
        return np.concatenate(Xs), np.concatenate(ys), np.concatenate(cs)

    tags = a.tags.split(',') if a.tags else D.train_tags()
    tr, va, te = D.Split(a.store, tags, 0, dev), D.Split(a.store, ['val'], 0, dev), D.Split(a.store, ['test'], 0, dev)
    p_raw = load_rand_p(Path(a.assets), tr)
    assert p_raw is not None, 'assets/rand_p.npz is required (query type of the pool share, the hold-out)'
    p = p_raw.copy()
    p[tr.M_np < min(50, a.pool_min_m)] = 0.0
    hold = hold_feeds(tr, p, a.holdout)
    rand = p_raw > a.rand_p
    e_tr = X2.Engine.build([tr], device=dev, train=True, super_pool=0.08, probe=128)
    e_va = X2.Engine.build([va, te], device=dev, train=False, probe=160, bank=X2.horizon_bank(te.ts, te.user_id))
    e_te = X2.Engine.build([te], device=dev, train=False, probe=160)
    say(f'train {tr.nf} feeds, hold-out {len(hold)}, random-order query feeds {rand.mean():.4f}; index {e_tr.n} rows')
    rng = np.random.default_rng(a.seed)
    fit_pool = np.setdiff1d(np.arange(tr.nf), hold)
    feeds = np.sort(rng.choice(fit_pool, min(a.feeds, len(fit_pool)), replace=False))
    is_stop = rng.random(len(feeds)) < 0.1
    Xf, yf, cf = frame(
        e_tr, tr, feeds, 'train', rand, epoch=a.seed, rand=rand, keep=lambda y: (y > 0) | (rng.random(len(y)) < a.neg)
    )
    say(
        f'fit frame: {len(yf)} rows of {len(feeds)} feeds (clicked {int(yf.sum())}), covered {Xf[:, cov_i].mean():.4f}; {e_tr.stats()}'
    )
    np.save(fr / 'fit_X.npy', Xf)
    np.save(fr / 'fit_y.npy', yf)
    np.save(fr / 'fit_stop.npy', is_stop[cf])
    del Xf, yf, cf
    meta = dict(cols=CTX + X2.FEATURE_NAMES, n_ctx=len(CTX), n_obs=X2.N_OBS, cov=cov_i, neg=a.neg, parts={})
    rows = tr.rows_of(hold)
    lo, hi = X2.Calendar(tr.ts).island(tr.ts[hold])
    np.savez(
        out / 'hold_rows.npz',
        feed_id=np.repeat(tr.feed_id[hold], tr.M_np[hold]),
        item_id=tr.item[rows],
        target=tr.c_tgt[torch.from_numpy(rows).to(tr.c_tgt.device)].cpu().numpy().astype(np.int8),
        feed=tr.feed_id[hold],
        ts=tr.ts[hold],
        M=tr.M_np[hold],
        user_id=tr.user_id[hold],
        room_future=np.clip(hi - tr.ts[hold], 0, X2.H96),
        room_past=np.clip(tr.ts[hold] - lo, 0, X2.H96),
        hor_public=X2.policy_horizon(tr.feed_id[hold], 'public'),
        hor_private=X2.policy_horizon(tr.feed_id[hold], 'private'),
    )
    for pol in ('public', 'private'):
        X, _, _ = frame(e_tr, tr, hold, pol, rand, rand=rand)
        np.save(fr / f'hold_{pol}.npy', X)
        meta['parts'][f'hold_{pol}'] = dict(policy=pol, rows=len(X), covered=float(X[:, cov_i].mean()))
        say(f'hold-out, {pol}: {meta["parts"][f"hold_{pol}"]}')
    for part, sp, eng, pols in (('val', va, e_va, VAL_FILES), ('test', te, e_te, (('test', 'natural'),))):
        np.savez(out / f'rows_{part}.npz', feed_id=np.repeat(sp.feed_id, sp.M_np), item_id=sp.item)
        for name, pol in pols:
            X, _, _ = frame(eng, sp, np.arange(sp.nf), pol, None)
            np.save(fr / f'{name}.npy', X)
            meta['parts'][name] = dict(policy=pol, rows=len(X), covered=float(X[:, cov_i].mean()))
            say(f'{name} ({pol}): {meta["parts"][name]}')
    (fr / 'meta.json').write_text(json.dumps(meta, indent=1))
    say('frames DONE')


def fit(a):
    import lightgbm as lgb

    out, t0 = Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    fr = Path(a.frames) if a.frames else out / 'frames'
    say = _say(out, t0)
    meta = json.loads((fr / 'meta.json').read_text())
    cols, nc = meta['cols'], meta['n_ctx']
    drop = [c for c in a.drop_cols.split(',') if c]
    assert all(c in cols[nc + meta['n_obs'] :] for c in drop), (
        f'--drop-cols: only evidence columns can be dropped, got {drop}'
    )
    di = [cols.index(c) for c in drop]
    say(f'fit: frames {fr}, dropped columns {drop if drop else "none"}')
    for f in ('rows_val.npz', 'rows_test.npz', 'hold_rows.npz'):
        if not (out / f).exists() and (fr.parent / f).exists():
            (out / f).write_bytes((fr.parent / f).read_bytes())

    def load(name):
        X = np.load(fr / f'{name}.npy')
        X[:, di] = 0.0
        return X

    Xf, yf, stop = load('fit_X'), np.load(fr / 'fit_y.npy'), np.load(fr / 'fit_stop.npy')
    wf = np.where(yf > 0, 1.0, 1.0 / meta['neg']).astype(np.float32)
    par = dict(
        objective='binary',
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=a.min_leaf,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=10.0,
        num_threads=a.threads,
        seed=a.seed,
        verbose=-1,
    )
    ds = lgb.Dataset(Xf[~stop], yf[~stop], weight=wf[~stop], feature_name=cols, categorical_feature=['cat'])
    dv = lgb.Dataset(Xf[stop], yf[stop], weight=wf[stop], reference=ds)
    model = lgb.train(par, ds, a.rounds, valid_sets=[dv], callbacks=[lgb.early_stopping(50, verbose=False)])
    model.save_model(str(out / 'model.txt'))

    ev = nc + meta['n_obs']

    def off(X):
        Z = X.copy()
        Z[:, ev:] = 0.0
        return Z

    def ll(X):
        z = np.clip(model.predict(X), 1e-7, 1 - 1e-7)
        y, w = yf[stop], wf[stop]
        return float(-(w * (y * np.log(z) + (1 - y) * np.log(1 - z))).sum() / w.sum())

    gain = model.feature_importance('gain')
    imp = dict(sorted(zip(cols, (gain / max(gain.sum(), 1e-12)).round(4).tolist()), key=lambda kv: -kv[1])[:20])
    rep = dict(
        dropped=drop,
        rounds=int(model.best_iteration or a.rounds),
        fit_rows=int((~stop).sum()),
        stop_rows=int(stop.sum()),
        logloss=ll(Xf[stop]),
        logloss_x2_off=ll(off(Xf[stop])),
        top_gain=imp,
        parts=meta['parts'],
    )
    say(
        f'model: {rep["rounds"]} rounds; logloss on the stop feeds {rep["logloss"]:.5f}, with X2 off {rep["logloss_x2_off"]:.5f}; top gain {list(imp.items())[:8]}'
    )
    del Xf
    adj = lambda X: (model.predict(X, raw_score=True) - model.predict(off(X), raw_score=True)).astype(np.float32)
    dl = {}
    for name in meta['parts']:
        X = load(name)
        s = adj(X)
        assert np.isfinite(s).all() and (s[~X[:, ev:].any(1)] == 0).all(), (
            'the layer must be 0 where there is nothing to read'
        )
        if name.startswith('hold_'):
            np.save(out / f'hold_layer_{name[5:]}.npy', s)
            np.save(out / f'hold_cov_{name[5:]}.npy', X[:, meta['cov']].astype(np.uint8))
        else:
            np.save(out / f'layer_{name}.npy', s)
            dl[name] = s
        rep['parts'][name].update(nonzero=float((s != 0).mean()), sd=float(s.std()))
        say(f'{name}: {rep["parts"][name]}')
    (out / 'report.json').write_text(json.dumps(rep, indent=1))
    if a.delivery:
        import polars as pl

        for name, suf in (('val_fresh', 'val'), ('val_k4', 'val_k4'), ('val_k7', 'val_k7'), ('test', 'test')):
            k = np.load(out / f'rows_{"test" if name == "test" else "val"}.npz')
            d = pl.DataFrame(
                {'feed_id': k['feed_id'].astype(np.int64), 'item_id': k['item_id'].astype(np.int64), 'score': dl[name]}
            )
            dup = d.height - d.select(pl.struct('feed_id', 'item_id').n_unique()).item()
            assert dup == 0 or a.allow_dup_keys, f'{name}: {dup} duplicate (feed_id, item_id) keys'
            d.write_parquet(out / f'{a.delivery}_{suf}.parquet', compression='zstd')
        say(f'delivery files written: {a.delivery}_*.parquet')
    if not a.keep_frames and not a.frames:
        for f in fr.glob('*.npy'):
            f.unlink()
    say('DONE')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--assets', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tags', default='')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--feeds', type=int, default=300000)
    ap.add_argument('--neg', type=float, default=0.15)
    ap.add_argument('--rounds', type=int, default=600)
    ap.add_argument('--holdout', type=int, default=30000)
    ap.add_argument('--pool-min-m', type=int, default=50)
    ap.add_argument('--rand-p', type=float, default=0.5)
    ap.add_argument('--delivery', default='', help='also write DIR/<NAME>_{val,val_k4,val_k7,test}.parquet')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--min-leaf', type=int, default=200)
    ap.add_argument('--phase', default='all', choices=['all', 'frames', 'fit'])
    ap.add_argument('--keep-frames', action='store_true')
    ap.add_argument(
        '--frames',
        default='',
        help='fit phase: read the frames of another run (several column sets from one set of frames)',
    )
    ap.add_argument(
        '--drop-cols', default='', help='fit phase: evidence columns (comma separated) the model must not use'
    )
    ap.add_argument(
        '--allow-dup-keys',
        action='store_true',
        help='synthetic test data only: the real val / test have unique (feed, item) keys',
    )
    a = ap.parse_args()
    if a.phase == 'all':
        for ph in ('frames', 'fit'):
            r = subprocess.run([sys.executable, '-m', 'ln.x2_layer', *sys.argv[1:], '--phase', ph])
            if r.returncode:
                sys.exit(r.returncode)
    else:
        (frames if a.phase == 'frames' else fit)(a)


if __name__ == '__main__':
    main()
