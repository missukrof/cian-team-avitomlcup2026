from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import common as C

CHUNK = 16


def leaves_path(name: str) -> Path:
    return C.ART / f'leaves_{name}.npz'


class LeafModel:
    def __init__(self, feat, thr, left, right, n_leaves, names: list[str], meta: dict | None = None, value=None):
        self.feat, self.thr = np.asarray(feat, np.int32), np.asarray(thr, np.float64)
        self.left, self.right = np.asarray(left, np.int32), np.asarray(right, np.int32)
        self.n_leaves = np.asarray(n_leaves, np.int32)
        self.names, self.meta = list(names), dict(meta or {})
        self.n_trees, self.max_leaves, self.n_feat = len(self.n_leaves), int(self.n_leaves.max()), len(self.names)
        self.value = np.zeros((self.n_trees, self.max_leaves)) if value is None else np.asarray(value, np.float64)
        self.name, self.fit_tag, self.stats = (
            self.meta.get('name', ''),
            self.meta.get('fit'),
            self.meta.get('stats', 'off'),
        )
        assert (
            self.feat.shape == self.thr.shape == self.left.shape == self.right.shape and len(self.feat) == self.n_trees
        )
        h = hashlib.sha256()
        for arr in (self.feat, self.thr, self.left, self.right, self.n_leaves):
            h.update(np.ascontiguousarray(arr).tobytes())
        self.digest = h.hexdigest()[:12]
        self._compile()

    def _compile(self) -> None:
        T, NI = self.feat.shape
        W = NI + self.max_leaves
        self._w, self._ni = W, NI
        f = np.zeros(T * W, np.int64)
        thr = np.full(T * W, np.inf)
        child = np.repeat(np.arange(T * W, dtype=np.int64), 2)
        depth = np.zeros(T, np.int64)
        for t in range(T):
            n_int = int(self.n_leaves[t]) - 1
            if n_int == 0:
                child[2 * t * W : 2 * t * W + 2] = t * W + NI
                depth[t] = 1
                continue
            ok = (self.feat[t, :n_int] >= 0) & (self.feat[t, :n_int] < self.n_feat)
            assert ok.all(), f'tree {t}: split feature outside the {self.n_feat} features'
            dst = lambda c: t * W + np.where(c >= 0, c, NI + ~c)
            f[t * W : t * W + n_int] = self.feat[t, :n_int]
            thr[t * W : t * W + n_int] = self.thr[t, :n_int]
            child[2 * t * W : 2 * (t * W + n_int) : 2] = dst(self.left[t, :n_int].astype(np.int64))
            child[2 * t * W + 1 : 2 * (t * W + n_int) : 2] = dst(self.right[t, :n_int].astype(np.int64))
            d = np.zeros(n_int, np.int64)
            for _ in range(n_int):
                below = lambda c: np.where(c >= 0, d[np.maximum(c, 0)], 0)
                nd = 1 + np.maximum(below(self.left[t, :n_int]), below(self.right[t, :n_int]))
                if np.array_equal(nd, d):
                    break
                d = nd
            depth[t] = d[0]
        t32 = thr.astype(np.float32)
        up = t32.astype(np.float64) > thr
        t32[up] = np.nextafter(t32[up], np.float32(-np.inf))
        self._f, self._thr64, self._thr32, self._child, self._depth = f, thr, t32, child, depth
        self._order = np.argsort(depth, kind='stable')
        self._inner = np.tile(np.arange(W) < NI, T)

    def leaves(self, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, X.dtype if X.dtype in (np.float32, np.float64) else np.float64)
        assert X.ndim == 2 and X.shape[1] == self.n_feat, f'{X.shape} for {self.n_feat} features'
        thr = self._thr32 if X.dtype == np.float32 else self._thr64
        R, F = X.shape
        xf, row = X.ravel(), (np.arange(R, dtype=np.int64) * F)[:, None]
        out = np.empty((R, self.n_trees), np.int16)
        step = lambda node, rw: self._child.take(2 * node + (xf.take(rw + self._f.take(node)) > thr.take(node)))
        for k in range(0, self.n_trees, CHUNK):
            ts = self._order[k : k + CHUNK]
            D = int(self._depth[ts].max())
            node = np.broadcast_to(ts * self._w, (R, len(ts))).copy()
            for d in range(1, D + 1):
                node = step(node, row)
                if D >= 6 and d == (D + 1) // 2:
                    ii = np.flatnonzero(self._inner.take(node))
                    if len(ii) < 0.6 * node.size:
                        nd, rw = node.ravel()[ii], np.broadcast_to(row, node.shape).ravel()[ii]
                        for _ in range(D - d):
                            nd = step(nd, rw)
                        node.ravel()[ii] = nd
                        break
            out[:, ts] = node - ts * self._w - self._ni
        return out

    def ids(self, X: np.ndarray) -> np.ndarray:
        return 1 + np.arange(self.n_trees, dtype=np.int64) * self.max_leaves + self.leaves(X)

    def raw(self, X: np.ndarray) -> np.ndarray:
        return self.value[np.arange(self.n_trees), self.leaves(X)].sum(1)

    def save(self, path: Path) -> Path:
        tmp = Path(path).with_suffix('.tmp.npz')
        np.savez(
            tmp,
            feat=self.feat,
            thr=self.thr,
            left=self.left,
            right=self.right,
            n_leaves=self.n_leaves,
            value=self.value,
            names=np.array(self.names),
            meta=json.dumps(self.meta),
        )
        tmp.replace(path)
        return Path(path)

    @classmethod
    def load(cls, name: str | Path) -> 'LeafModel':
        """by name (<ART>/leaves_<name>.npz) or by path"""
        p = Path(name) if str(name).endswith('.npz') else leaves_path(str(name))
        if not p.exists():
            raise FileNotFoundError(
                f'{p} missing: fit the trees with `python -m avito_ranker_v2.leaves fit --name {Path(name).stem} ...`'
            )
        z = np.load(p)
        return cls(
            z['feat'],
            z['thr'],
            z['left'],
            z['right'],
            z['n_leaves'],
            [str(n) for n in z['names']],
            json.loads(str(z['meta'])),
            z['value'],
        )

    @classmethod
    def from_lightgbm(cls, booster, names: list[str], meta: dict) -> 'LeafModel':
        info = booster.dump_model()['tree_info']
        nl = [int(t['num_leaves']) for t in info]
        T, NI, NL = len(info), max(max(nl) - 1, 1), max(nl)
        feat, thr = np.zeros((T, NI), np.int32), np.zeros((T, NI))
        left, right, value = np.full((T, NI), -1, np.int32), np.full((T, NI), -1, np.int32), np.zeros((T, NL))
        for t, tree in enumerate(info):
            stack = [tree['tree_structure']]
            while stack:
                n = stack.pop()
                if 'split_index' not in n:
                    value[t, int(n.get('leaf_index', 0))] = n['leaf_value']
                    continue
                i = int(n['split_index'])
                if n['decision_type'] != '<=' or n.get('missing_type', 'None') != 'None':
                    raise ValueError(
                        f'tree {t} node {i}: split {n["decision_type"]!r} with missing type {n.get("missing_type")!r}; '
                        'only numerical splits fitted with use_missing=False are supported'
                    )
                feat[t, i], thr[t, i] = int(n['split_feature']), float(n['threshold'])
                for side, arr in (('left_child', left), ('right_child', right)):
                    c = n[side]
                    arr[t, i] = int(c['split_index']) if 'split_index' in c else ~int(c.get('leaf_index', 0))
                    stack.append(c)
        return cls(feat, thr, left, right, nl, names, meta, value)


NO_LGB = (
    'lightgbm is not installed in this interpreter. Only the FIT of the trees needs it (training and scoring read '
    'leaves_<name>.npz with numpy): run the fit with an interpreter that has lightgbm, torch, numpy and polars, e.g.\n'
    '  PYTHONPATH=. ../avito-ranker/.venv/bin/python -m avito_ranker_v2.leaves fit --train TAG --name NAME ...'
)


def feature_matrix(
    st, idx: np.ndarray, path: Path | None = None, budget: int = 12000
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from .model import N_SIM, leaf_features

    rows, off = int(st.M[idx].sum()), np.r_[0, np.cumsum(st.M[idx])]
    shape = (rows, st.n_leaf_x + N_SIM)
    X = (
        np.empty(shape, np.float32)
        if path is None
        else np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=shape)
    )
    y = np.empty(rows, np.int8)
    order = np.argsort(st.M[idx], kind='stable')
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * st.M[idx[order[j]]] <= budget:
            j += 1
        o = order[i:j]
        i = j
        nb = st.batch_np(idx[o], epoch=0)
        cv = nb['c_valid']
        dst = (off[o][:, None] + np.arange(cv.shape[1])[None])[cv]
        X[dst], y[dst] = leaf_features(nb, st.n_leaf_x), nb['tgt'][cv] > 0
    return X, y, np.repeat(st.feed_id[idx].astype(np.int64), st.M[idx])


def fit(
    tag: str,
    name: str,
    trees: int = 200,
    num_leaves: int = 31,
    feeds: int = 200_000,
    stats: bool = False,
    stats_win: bool = False,
    stats2: bool = False,
    lr: float = 0.1,
    min_leaf: int = 200,
    holdout: float = 0.1,
    seed: int = 0,
    lmax: int = 256,
    threads: int = 0,
    max_depth: int = 12,
    log=print,
) -> Path:
    import importlib.util
    import os
    import shutil
    import subprocess

    if importlib.util.find_spec('lightgbm') is None:
        raise ImportError(NO_LGB)
    from .feats import NAMES as XC_NAMES
    from .model import SIM_NAMES, Store, stats_mode, store_kwargs

    if (stats_win or stats2) and not stats:
        raise SystemExit('--stats_win / --stats2 need --stats')
    t0 = time.time()
    kw = store_kwargs({'stats': stats, 'stats_win': stats_win, 'stats2': stats2})
    st = Store(C.STORE / tag, lmax, seed=seed, **kw)
    if not st.is_train:
        raise SystemExit(f'{tag}: the trees are fitted on a train store (clicks with the training-time statistics)')
    names = XC_NAMES + (list(kw['stats'].names) if stats else []) + SIM_NAMES
    idx = np.flatnonzero(np.add.reduceat(st.tgt.astype(np.int64), st.c_off[:-1]) > 0)
    idx = np.random.default_rng(seed).permutation(idx)[:feeds]
    n_hold = int(round(len(idx) * holdout)) if len(idx) > 1 else 0
    out, job = C.art(f'leaves_{name}.npz'), C.art(f'leaves_{name}.fit')
    shutil.rmtree(job, ignore_errors=True)
    job.mkdir()
    try:
        X, y, fid = feature_matrix(st, idx, job / 'X.npy')
        n_fit = int(st.M[idx[: len(idx) - n_hold]].sum())
        log(
            f'leaves {name}: {len(idx)} feeds of {tag} ({len(idx) - n_hold} fit, {n_hold} held out), {len(X)} candidates x {X.shape[1]} '
            f'features, statistics {stats_mode(kw["stats"])} ({time.time() - t0:.0f}s)'
        )
        X.flush()
        del X
        np.save(job / 'y.npy', y)
        np.save(job / 'fid.npy', fid)
        params = dict(
            objective='binary',
            num_leaves=num_leaves,
            learning_rate=lr,
            min_data_in_leaf=min_leaf,
            feature_fraction=0.8,
            max_depth=max_depth,
            use_missing=False,
            zero_as_missing=False,
            seed=seed,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
            num_threads=threads,
        )
        meta = {
            'name': name,
            'fit': tag,
            'stats': stats_mode(kw['stats']),
            'trees': trees,
            'num_leaves': num_leaves,
            'max_depth': max_depth,
            'feeds': int(len(idx)),
            'rows': n_fit,
            'lr': lr,
            'min_leaf': min_leaf,
            'holdout': holdout,
            'seed': seed,
            'lmax': lmax,
            'created': time.strftime('%F %T'),
        }
        (job / 'job.json').write_text(
            json.dumps(
                {'params': params, 'trees': trees, 'names': names, 'meta': meta, 'n_fit': n_fit, 'out': str(out)}
            )
        )
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(
                [str(Path(__file__).resolve().parents[1])]
                + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else [])
            ),
        )
        child = subprocess.Popen(
            [sys.executable, '-m', 'avito_ranker_v2.leaves', 'trees', str(job)],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        tail = []
        for line in child.stdout:
            tail = (tail + [line.rstrip()])[-30:]
            log(line.rstrip())
        if child.wait() != 0:
            raise RuntimeError(f'the LightGBM process failed (exit code {child.returncode}):\n' + '\n'.join(tail))
    finally:
        shutil.rmtree(job, ignore_errors=True)
    flags = (
        f'--leaves {name}'
        + (' --stats' if stats else '')
        + (' --stats2' if stats2 else ' --stats_win' if stats_win else '')
    )
    log(
        f'train with `{flags}`; the feeds of {tag} get no leaves there (the trees have seen their clicks) ({time.time() - t0:.0f}s)'
    )
    return out


def fit_trees(job: Path, log=print) -> Path:
    try:
        import lightgbm as lgb
    except ImportError as e:
        raise ImportError(NO_LGB) from e
    t0 = time.time()
    j = json.loads((Path(job) / 'job.json').read_text())
    X, y, fid = (
        np.load(Path(job) / 'X.npy', mmap_mode='r'),
        np.load(Path(job) / 'y.npy'),
        np.load(Path(job) / 'fid.npy'),
    )
    n_fit, names = int(j['n_fit']), j['names']
    booster = lgb.train(
        j['params'], lgb.Dataset(X[:n_fit], label=y[:n_fit], feature_name=names), num_boost_round=j['trees']
    )
    lm = LeafModel.from_lightgbm(booster, names, {**j['meta'], 'lightgbm': lgb.__version__})
    chk = slice(n_fit, n_fit + 20000) if n_fit < len(X) else slice(0, 20000)
    Xc = np.ascontiguousarray(X[chk])
    want, got = booster.predict(Xc, pred_leaf=True).reshape(len(Xc), -1), lm.leaves(Xc)
    assert np.array_equal(got, want), (
        f'numpy walk differs from LightGBM on {(got != want).any(1).mean():.2%} of {len(Xc)} checked rows'
    )
    assert np.allclose(lm.raw(Xc), booster.predict(Xc, raw_score=True), atol=1e-6), (
        "leaf values differ from the booster's raw score"
    )

    def auc(a: int, b: int) -> float | None:
        b = min(b, a + 500_000)
        s = np.concatenate([lm.raw(np.ascontiguousarray(X[k : min(k + 100_000, b)])) for k in range(a, b, 100_000)])
        try:
            return round(C.feed_auc(fid[a:b], s, y[a:b]), 5)
        except TypeError:
            return None

    if n_fit < len(X):
        lm.meta['auc_holdout'] = auc(n_fit, len(X))
    lm.meta['auc_fit'] = auc(0, n_fit)
    lm.meta.update(n_trees=lm.n_trees, max_leaves=lm.max_leaves)
    gain = booster.feature_importance('gain')
    top = [f'{names[i]} {gain[i] / max(gain.sum(), 1e-12):.2f}' for i in np.argsort(-gain)[:8]]
    out = lm.save(Path(j['out']))
    log(
        f'leaves {lm.name}: {lm.n_trees} trees, <= {lm.max_leaves} leaves, depth <= {int(lm._depth.max())}; within-feed AUC of the '
        f"trees' score: held-out feeds {lm.meta.get('auc_holdout', 'n/a')}, fitted feeds {lm.meta['auc_fit']}; numpy walk = LightGBM "
        f'on {len(Xc)} rows; gain: {", ".join(top)} -> {out} ({time.time() - t0:.0f}s)'
    )
    return out


def main(argv=None) -> Path | dict:
    ap = argparse.ArgumentParser(
        prog='python -m avito_ranker_v2.leaves',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fit', help='fit the trees on one train store (needs lightgbm) -> artifacts/leaves_NAME.npz')
    f.add_argument('--train', required=True, help='train store tag: its feeds get no leaves in training')
    f.add_argument('--name', required=True, help='name of the leaf model (train --leaves NAME)')
    f.add_argument('--trees', type=int, default=200)
    f.add_argument('--num_leaves', type=int, default=31)
    f.add_argument(
        '--feeds',
        type=int,
        default=200_000,
        help='feeds sampled from the store (≈ 18 KB of RAM per feed with statistics)',
    )
    f.add_argument(
        '--stats', action='store_true', help="the item statistics among the features (as the model's --stats)"
    )
    f.add_argument(
        '--stats_win', action='store_true', help="... with the window-length column (as the model's --stats_win)"
    )
    f.add_argument('--stats2', action='store_true', help="... two-sided (as the model's --stats2)")
    f.add_argument('--lr', type=float, default=0.1, help='learning rate of the boosting')
    f.add_argument('--min_leaf', type=int, default=200, help='LightGBM min_data_in_leaf')
    f.add_argument(
        '--holdout', type=float, default=0.1, help='share of the sampled feeds kept out of the fit, for the printed AUC'
    )
    f.add_argument('--seed', type=int, default=0)
    f.add_argument(
        '--lmax', type=int, default=256, help="history length of the similarity features (the model's --lmax)"
    )
    f.add_argument('--threads', type=int, default=0, help='LightGBM threads (0 = all cores)')
    f.add_argument(
        '--max_depth',
        type=int,
        default=12,
        help='depth limit of the trees (-1 = none); the walk costs one pass per level',
    )
    i = sub.add_parser('info', help='settings of a fitted leaf model')
    i.add_argument('name')
    t = sub.add_parser('trees', help='(internal) the LightGBM half of `fit`, started by it in a process without torch')
    t.add_argument('job')
    a = ap.parse_args(argv)
    if a.cmd == 'info':
        lm = LeafModel.load(a.name)
        print(json.dumps({**lm.meta, 'features': lm.n_feat}, indent=1))
        return lm.meta
    if a.cmd == 'trees':
        return fit_trees(Path(a.job), log=lambda m: print(m, flush=True))
    return fit(
        a.train,
        a.name,
        a.trees,
        a.num_leaves,
        a.feeds,
        a.stats,
        a.stats_win,
        a.stats2,
        a.lr,
        a.min_leaf,
        a.holdout,
        a.seed,
        a.lmax,
        a.threads,
        a.max_depth,
        log=lambda m: print(m, flush=True),
    )


if __name__ == '__main__':
    from avito_ranker_v2.leaves import main as _main

    sys.exit(0 if _main() is not None else 1)
