from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.infer import paired_ndcg
from avito_ranker_v2.model import Store
from avito_ranker_v2.teacher import feed_log_softmax

XS_COLS = ('l_n50', 'l_n20', 'l_n5', 'l_n20t', 'l_n20f', 'l_n20o1', 'l_rn20', 'l_rn8', 'l20_mean', 'avail')
DESIGN = (
    'n20>0',
    'log1p n20',
    'n50>0',
    'log1p n50',
    'log1p n5',
    'log1p rn20',
    'log1p rn8',
    'log1p n20t',
    'log1p n20f',
    'log1p n20o1',
    'l20/n20',
)


def design_from_xs(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = np.asarray(xs, np.float64)
    if xs.shape[1] != len(XS_COLS):
        raise ValueError(f'the block has {xs.shape[1]} columns, {len(XS_COLS)} are expected: {XS_COLS}')
    n50, n20, n5, n20t, n20f, n20o1, rn20, rn8, lm, av = xs.T
    X = np.stack([(n20 > 0) * 1.0, n20, (n50 > 0) * 1.0, n50, n5, rn20, rn8, n20t, n20f, n20o1, lm], 1)
    return X * (av > 0)[:, None], av > 0


def fit_layer(
    offset: np.ndarray, X: np.ndarray, y: np.ndarray, c_off: np.ndarray, feeds: np.ndarray, l2: float = 1e-3
) -> np.ndarray:
    M = np.diff(c_off)
    rows = np.repeat(feeds, M)
    seg = torch.from_numpy(np.repeat(np.cumsum(feeds) - 1, M)[rows])
    o, Xt, yt = (torch.from_numpy(np.asarray(v, np.float64)[rows]) for v in (offset, X, y))
    if float(yt.sum()) <= 0:
        raise ValueError('no clicks on the fitting feeds')
    nf = int(feeds.sum())
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w],
        lr=1.0,
        max_iter=500,
        tolerance_grad=1e-10,
        tolerance_change=1e-14,
        history_size=20,
        line_search_fn='strong_wolfe',
    )

    def loss():
        s = o + Xt @ w
        m = torch.full((nf,), -1e30, dtype=torch.float64).scatter_reduce(0, seg, s, 'amax')
        lse = m + torch.log(torch.zeros(nf, dtype=torch.float64).index_add(0, seg, torch.exp(s - m[seg])))
        return -((s - lse[seg]) * yt).sum() / yt.sum() + l2 * (w * w).sum()

    def closure():
        opt.zero_grad()
        v = loss()
        v.backward()
        return v

    opt.step(closure)
    return w.detach().numpy()


def teacher_val(st: Store, members: list[tuple[str, float]], scores: Path, split: str = 'val') -> np.ndarray:
    acc, tot = np.zeros(len(st.item)), 0.0
    key = np.repeat(st.feed_id, st.M).astype(np.int64)
    for tag, wt in members:
        d = pl.read_parquet(scores / f'v2_{tag}_{split}.parquet')
        if d.height != len(key) or not (
            np.array_equal(d['feed_id'].to_numpy(), key) and np.array_equal(d['item_id'].to_numpy(), st.item)
        ):
            raise SystemExit(f"v2_{tag}: the rows are not the store's rows in the store's order")
        acc += wt * feed_log_softmax(d['score'].to_numpy(), st.c_off)
        tot += wt
    return feed_log_softmax(acc / tot, st.c_off)


def fit_main(a) -> dict:
    va = Store(C.STORE / 'val', 256)
    if va.xs is None:
        raise SystemExit(f'{C.STORE / "val"} has no xs.npy: point V2_STORE at the store view with the block')
    members = [(m.split(':')[0], float(m.split(':')[1]) if ':' in m else 1.0) for m in a.members]
    lp = teacher_val(va, members, Path(a.scores))
    X, av = design_from_xs(np.asarray(va.xs))
    day_b = va.day >= C.VAL_B_DAY
    fit_feeds = ~day_b if a.fit == 'A' else day_b if a.fit == 'B' else np.ones(va.n, bool)
    w = fit_layer(lp, X, va.tgt, va.c_off, fit_feeds, a.l2)
    new = lp + X @ w
    rep = {h: paired_ndcg(va, new, lp, m) for h, m in (('A', ~day_b), ('B', day_b))}
    held = 'B' if a.fit == 'A' else 'A' if a.fit == 'B' else None
    gate = held is not None and rep[held]['gain'] >= a.gate
    out = {
        'members': members,
        'fit': a.fit,
        'l2': a.l2,
        'columns': list(DESIGN),
        'w': [float(v) for v in w],
        'val': rep,
        'held_out_day': held,
        'gate': a.gate,
        'passed': bool(gate),
        'xs_cols': list(XS_COLS),
        'block_rows': float(av.mean()),
        'linked_rows': float((X[:, 0] > 0).mean()),
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    for h in 'AB':
        r = rep[h]
        print(
            f'val-{h}{" (fitted here)" if h == a.fit else ""}: teacher {r["base"]:.5f} -> with the layer {r["new"]:.5f} '
            f'({r["gain"]:+.5f} +- {r["se"]:.5f}, {r["changed"]:.0%} of the feeds change)'
        )
    print('weights: ' + ', '.join(f'{n} {v:+.3f}' for n, v in zip(DESIGN, w)))
    print(
        f'GATE (gain on the held-out day {held} >= {a.gate:+.4f}): '
        + ('PASSED' if gate else 'FAILED - the layer is not used')
    )
    return out


def apply_main(a) -> dict:
    layer = json.loads(Path(a.layer).read_text())
    if not layer.get('passed') and not a.force:
        raise SystemExit('the layer did not pass its gate on the held-out val day - not applied')
    if tuple(layer['xs_cols']) != XS_COLS:
        raise SystemExit('the layer was fitted on another block layout')
    w = np.asarray(layer['w'], np.float64)
    tags = a.train or sorted(
        (p.name for p in C.STORE.glob('train_*') if (p / 'cand.npz').exists()), key=lambda t: int(t.split('_')[1])
    )
    done = {}
    for t in tags:
        d = C.STORE / t
        src, dst = d / f'teacher_{a.src}.npy', d / f'teacher_{a.name}.npy'
        if dst.exists() and not a.force:
            print(f'{t}: teacher_{a.name}.npy exists - skipped', flush=True)
            continue
        fe = np.load(d / 'feeds.npz')
        c_off = fe['c_off']
        M = np.diff(c_off)
        lp = np.load(src)
        xs = np.load(d / 'xs.npy', mmap_mode='r')
        if not (len(lp) == len(xs) == int(c_off[-1])):
            raise SystemExit(f'{t}: {len(lp)} teacher rows, {len(xs)} block rows, {int(c_off[-1])} store rows')
        X, av = design_from_xs(np.asarray(xs))
        f_av = np.add.reduceat(av.astype(np.int64), c_off[:-1])
        if not ((f_av == 0) | (f_av == M)).all():
            raise SystemExit(f'{t}: a feed has the block on a part of its rows only')
        new = feed_log_softmax(lp.astype(np.float64) + X @ w, c_off).astype(np.float16)
        out = np.where(np.repeat(f_av > 0, M), new, lp).astype(np.float16)
        tmp = d / f'teacher_{a.name}.tmp.npy'
        np.save(tmp, out)
        tmp.rename(dst)
        meta = json.loads((d / f'teacher_{a.src}.json').read_text()) if (d / f'teacher_{a.src}.json').exists() else {}
        (d / f'teacher_{a.name}.json').write_text(
            json.dumps(
                {
                    **meta,
                    'base': a.src,
                    'layer': layer['w'],
                    'layer_columns': layer['columns'],
                    'layer_fit': layer['fit'],
                    'feeds_with_layer': int((f_av > 0).sum()),
                }
            )
        )
        moved = (
            float(np.abs(out.astype(np.float64) - lp.astype(np.float64))[np.repeat(f_av > 0, M)].mean())
            if (f_av > 0).any()
            else 0.0
        )
        done[t] = {'feeds': int(len(M)), 'feeds_with_layer': int((f_av > 0).sum()), 'mean_abs_change': moved}
        print(
            f'{t}: {int((f_av > 0).sum())} of {len(M)} feeds get the layer (mean |change| of a log-probability {moved:.4f})',
            flush=True,
        )
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog='python -m avito_ranker_v7.cv_teacher',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fit')
    f.add_argument('--members', nargs='+', required=True, help='TAG or TAG:weight of every member of the teacher')
    f.add_argument('--scores', required=True, help='folder with v2_<TAG>_val.parquet of the members')
    f.add_argument('--out', required=True)
    f.add_argument('--fit', default='A', choices=['A', 'B', 'AB'])
    f.add_argument('--l2', type=float, default=1e-3)
    f.add_argument('--gate', type=float, default=0.0005)
    p = sub.add_parser('apply')
    p.add_argument('--src', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--layer', required=True)
    p.add_argument('--train', action='append', default=None)
    p.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    return fit_main(a) if a.cmd == 'fit' else apply_main(a)


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
