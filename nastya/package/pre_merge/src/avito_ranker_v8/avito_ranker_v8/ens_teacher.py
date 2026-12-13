from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.infer import pick_device
from avito_ranker_v2.model import store_kwargs
from avito_ranker_v2.teacher import feed_log_softmax
from avito_ranker_v7.train import score_store

from .e4 import E4Store
from .e5 import Contour, FusionRanker
from .train import load_model

VIEWS = ('e4', 'e5', 'e5c', 'e5j')


def train_stores() -> list[str]:
    return [f'train_{i}_{i + 32}' for i in range(0, 512, 32)]


def member_kw(cfg: dict) -> dict:
    """store keywords of a checkpoint's inputs (as train._export)"""
    kw = store_kwargs(cfg)
    kw['crosspop'] = bool(cfg.get('crosspop'))
    if cfg.get('future'):
        kw['future'] = True
    if cfg.get('offset'):
        kw['offset'] = cfg['offset']
    if cfg.get('pop_ages'):
        kw['pop_age'] = tuple(cfg['pop_ages'])
    return kw


def view_net(model, view: str):
    if view in ('e5c', 'e5j'):
        if not isinstance(model, FusionRanker):
            raise ValueError(f'view {view} needs an E5-family checkpoint')
        return Contour(model, 'collab' if view == 'e5c' else 'content')
    if view == 'e5' and not isinstance(model, FusionRanker):
        raise ValueError('view e5 needs an E5-family checkpoint')
    if view == 'e4' and isinstance(model, FusionRanker):
        raise ValueError('an E5-family checkpoint is scored through e5 / e5c / e5j')
    return model


def combine(logps: list[np.ndarray], weights: list[float], c_off: np.ndarray) -> np.ndarray:
    """weighted mean of per-feed log-probabilities, renormalised per feed -> float64 log-probabilities"""
    w = np.asarray(weights, np.float64) / np.sum(weights)
    mix = sum(wi * lp for wi, lp in zip(w, logps))
    return feed_log_softmax(mix, c_off)


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()[:16]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name')
    ap.add_argument('--member', action='append', required=True, help='TAG:VIEW, VIEW in e4 / e5 / e5c / e5j (repeat)')
    ap.add_argument('--weights', default=None, help='comma-separated, one per member (default equal)')
    ap.add_argument(
        '--train', action='append', default=None, help='train store names (default: the 16 stores of 32 files)'
    )
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--budget', type=int, default=48000)
    ap.add_argument('--amp', default='bf16', choices=['off', 'bf16'])
    ap.add_argument('--device', default='auto')
    ap.add_argument('--force', action='store_true')
    ap.add_argument(
        '--base',
        default=None,
        help='I595 incremental teacher: start from teacher_<BASE>.npy of every store (already a renormalised log-mean of its '
        'members) as ONE member of weight --base_weight; only the new --member nets are scored. With base_weight = the '
        'number of base members (equal weights) this is the full rebuild up to float16 storage (a per-feed constant drops '
        'out in the renormalisation)',
    )
    ap.add_argument('--base_weight', type=float, default=None)
    a = ap.parse_args(argv)
    members = []
    for m in a.member:
        tag, _, view = m.rpartition(':')
        if not tag or view not in VIEWS:
            ap.error(f'member {m!r}: TAG:VIEW with VIEW in {VIEWS}')
        members.append((tag, view))
    weights = [1.0] * len(members) if a.weights is None else [float(x) for x in a.weights.split(',')]
    if len(weights) != len(members) or min(weights) < 0 or sum(weights) <= 0:
        ap.error('--weights: one non-negative weight per member, positive sum')
    if (
        (a.base is None) != (a.base_weight is None)
        or (a.base_weight is not None and a.base_weight <= 0)
        or a.base == a.name
    ):
        ap.error('--base and --base_weight go together; --base_weight > 0; --base differs from the new name')
    dev = pick_device(a.device)
    t0 = time.time()
    log = lambda msg: print(f'[{time.time() - t0:7.0f}s] {msg}', flush=True)
    tags = sorted({t for t, _ in members})
    shas = {t: sha(C.ART / f'model_{t}.pt') for t in tags}
    meta_members = [{'tag': t, 'view': v, 'weight': w, 'ckpt_sha16': shas[t]} for (t, v), w in zip(members, weights)]
    if a.base:
        bj = C.STORE / (a.train or train_stores())[0] / f'teacher_{a.base}.json'
        base_members = json.loads(bj.read_text())['members'] if bj.exists() else None
        meta_members = [{'base': a.base, 'weight': a.base_weight, 'base_members': base_members}] + meta_members
    stores = a.train or train_stores()
    todo = []
    for name in stores:
        path = C.STORE / name
        js = path / f'teacher_{a.name}.json'
        if js.exists() and not a.force and json.loads(js.read_text()).get('members') == meta_members:
            log(f'{name}: teacher_{a.name} up to date - skipped')
            continue
        todo.append(name)
    if not todo:
        return

    nets = {t: load_model(t, dev) for t in tags}
    for t, (model, _) in nets.items():
        model.eval()
    for name in todo:
        logps, c_off, built = [None] * len(members), None, {}
        for i, (tag, view) in enumerate(members):
            model, cfg = nets[tag]
            kw = member_kw(cfg)
            key = json.dumps({'lmax': cfg['lmax'], **{k: v for k, v in kw.items()}}, sort_keys=True, default=str)
            if key not in built:
                built[key] = E4Store(C.STORE / name, cfg['lmax'], seed=0, **kw)
            st = built[key]
            if c_off is None:
                c_off = np.asarray(st.c_off, np.int64)
            elif not np.array_equal(c_off, st.c_off):
                raise RuntimeError(f'{name}: stores of different inputs disagree on the feed layout')
            with torch.no_grad():
                S = np.asarray(score_store(view_net(model, view), st, dev, a.amp, a.workers, a.budget), np.float64)
            if S.shape != (len(st.item),) or not np.isfinite(S).all():
                raise RuntimeError(f'{tag}:{view} on {name}: bad scores {S.shape}')
            logps[i] = feed_log_softmax(S, c_off)
            log(f'{tag}:{view} scored {name} ({len(S)} rows)')
        built.clear()
        if a.base:
            bp = C.STORE / name / f'teacher_{a.base}.npy'
            base_lp = np.load(bp).astype(np.float64)
            if base_lp.shape != (int(c_off[-1]),) or not np.isfinite(base_lp).all():
                raise RuntimeError(
                    f'{name}: teacher_{a.base}.npy does not match the store ({base_lp.shape}, rows {int(c_off[-1])})'
                )
            logps = [base_lp] + logps
            lp = combine(logps, [a.base_weight] + weights, c_off)
        else:
            lp = combine(logps, weights, c_off)
        out = C.STORE / name / f'teacher_{a.name}.npy'
        tmp = C.STORE / name / f'teacher_{a.name}.tmp.npy'
        np.save(tmp, lp.astype(np.float16))
        tmp.replace(out)

        kls = [float(np.mean(np.add.reduceat(np.exp(lp) * (lp - m), c_off[:-1]))) for m in logps]
        (C.STORE / name / f'teacher_{a.name}.json').write_text(
            json.dumps(
                {
                    'members': meta_members,
                    'rows': int(len(lp)),
                    'feeds': int(len(c_off) - 1),
                    'kl_mix_to_member': [round(k, 5) for k in kls],
                },
                indent=1,
            )
        )
        log(f'{name}: teacher_{a.name}.npy {len(lp)} rows; KL(mix || member) {[round(k, 4) for k in kls]}')
        if dev.type == 'cuda':
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
