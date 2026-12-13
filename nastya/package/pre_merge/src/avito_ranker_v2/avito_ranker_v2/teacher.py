from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from . import common as C
from .infer import load_model, pick_device, score_store
from .model import Store, store_kwargs


def feed_log_softmax(S: np.ndarray, c_off: np.ndarray) -> np.ndarray:
    M = np.diff(c_off)
    assert M.min() > 0, 'empty feed in the store'
    S = np.asarray(S, np.float64)
    starts = c_off[:-1]
    z = S - np.repeat(np.maximum.reduceat(S, starts), M)
    return z - np.repeat(np.log(np.add.reduceat(np.exp(z), starts)), M)


def train_tags() -> list[str]:
    """finished train stores, in file order"""
    tags = [p.name for p in C.STORE.glob('train_*') if (p / '.done').exists()]
    return sorted(tags, key=lambda t: int(t.split('_')[1]))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='avito-ranker-v2 teacher', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('name', help='teacher name -> teacher_<name>.npy in every train store')
    ap.add_argument('members', nargs='+', help='tags of trained v2 models (artifacts/model_<tag>.pt)')
    ap.add_argument(
        '--train', action='append', default=None, help='train store tag (repeat; default: every finished train store)'
    )
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--amp', default='off', choices=['off', 'bf16'])
    ap.add_argument('--device', default='auto')
    ap.add_argument('--force', action='store_true', help='rebuild files made from the same members')
    ap.add_argument(
        '--weights', default=None, help='comma-separated weights of the members for <name> (default: equal)'
    )
    ap.add_argument(
        '--also',
        action='append',
        default=None,
        metavar='NAME=w1,w2,...',
        help='one more teacher from the same scoring pass, with its own member weights (repeat)',
    )
    return ap


def parse_outputs(a) -> list[tuple[str, list[float] | None]]:
    def weights(txt: str, who: str) -> list[float]:
        try:
            w = [float(x) for x in txt.split(',')]
        except ValueError:
            raise SystemExit(f'{who}: weights must be numbers separated by commas, got {txt!r}')
        if len(w) != len(a.members) or min(w) < 0 or sum(w) <= 0:
            raise SystemExit(
                f'{who}: {len(a.members)} non-negative weights with a positive sum are needed, got {txt!r}'
            )
        return w

    outs = [(a.name, weights(a.weights, '--weights') if a.weights else None)]
    for item in a.also or []:
        name, sep, txt = item.partition('=')
        if not sep or not name:
            raise SystemExit(f'--also {item!r}: expected NAME=w1,w2,...')
        outs.append((name, weights(txt, f'--also {name}')))
    if len({n for n, _ in outs}) != len(outs):
        raise SystemExit('teacher names must be different')
    return outs


def mix(lps: list[np.ndarray], w: list[float] | None, c_off: np.ndarray) -> np.ndarray:
    if w is None:
        acc = lps[0]
        for lp in lps[1:]:
            acc = acc + lp
        return feed_log_softmax(acc / len(lps), c_off).astype(np.float16)
    acc = np.zeros_like(lps[0])
    for lp, wi in zip(lps, w):
        if wi:
            acc += wi * lp
    return feed_log_softmax(acc / sum(w), c_off).astype(np.float16)


def main(argv=None) -> dict:
    a = parser().parse_args(argv)
    dev = pick_device(a.device)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    outs = parse_outputs(a)
    models = [load_model(t, dev) for t in a.members]
    cache = {}
    tags = a.train or train_tags()
    if not tags:
        raise FileNotFoundError(f'no finished train stores in {C.STORE}')
    log(
        f'teacher {", ".join(n for n, _ in outs)}: members {a.members}, {len(tags)} train stores'
        + ''.join(f'\n          {n}: weights {w}' for n, w in outs if w is not None)
    )

    def ready(path, name, w) -> bool:
        dst, meta_path = path / f'teacher_{name}.npy', path / f'teacher_{name}.json'
        if not (dst.exists() and meta_path.exists()) or a.force:
            return False
        meta = json.loads(meta_path.read_text())
        return meta.get('members') == a.members and meta.get('weights') == w

    done = {}
    for tag in tags:
        path = C.STORE / tag
        todo = [(n, w) for n, w in outs if not ready(path, n, w)]
        for n, _ in outs:
            if (n, _) not in todo:
                log(f'{tag}: teacher_{n} ready, skipped')
        if not todo:
            done[tag] = 'skipped'
            continue
        stores, lps = {}, []
        for model, cfg in models:
            key = (
                int(cfg['lmax']),
                bool(cfg.get('stats')),
                bool(cfg.get('syn_col')),
                bool(cfg.get('stats_win') or cfg.get('stats2')),
                bool(cfg.get('stats2')),
                cfg.get('leaves'),
            )
            if key not in stores:
                stores[key] = Store(path, key[0], seed=0, **store_kwargs(cfg, cache))
            st = stores[key]
            lps.append(feed_log_softmax(score_store(model, st, dev, a.amp, a.workers), st.c_off))
        st = next(iter(stores.values()))
        cf = st.npos > 0
        for n, w in todo:
            dst, meta_path = path / f'teacher_{n}.npy', path / f'teacher_{n}.json'
            lp = mix(lps, w, st.c_off)
            tmp = dst.with_suffix('.tmp.npy')
            np.save(tmp, lp)
            tmp.replace(dst)
            meta = {'members': a.members, 'rows': int(len(lp)), 'feeds': int(st.n), 'created': time.strftime('%F %T')}
            if w is not None:
                meta['weights'] = w
            meta_path.write_text(json.dumps(meta))
            p = np.exp(lp.astype(np.float64))
            log(
                f'{tag}: {st.n} feeds, {len(lp)} rows -> {dst.name}; teacher mass on the clicks per clicked feed '
                f'{p[st.tgt > 0].sum() / max(int(cf.sum()), 1):.3f} (uniform {np.mean(st.npos[cf] / st.M[cf]):.3f})'
            )
            if n == a.name or tag not in done:
                done[tag] = meta
        del lps
    log('done')
    return done


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
