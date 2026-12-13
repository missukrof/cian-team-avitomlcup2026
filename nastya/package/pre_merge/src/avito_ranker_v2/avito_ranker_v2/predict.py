from __future__ import annotations

import argparse
import json
import time

from . import common as C
from .infer import load_model, pick_device, write_outputs
from .model import Store, store_kwargs


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(
        prog='avito-ranker-v2 predict', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('tag')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--amp', default='off', choices=['off', 'bf16'])
    ap.add_argument('--splits', default='val,test')
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:6.0f}s] {m}', flush=True)
    dev = pick_device(a.device)
    model, cfg = load_model(a.tag, dev)
    log(f'model_{a.tag}.pt {cfg} on {dev}')
    kw = store_kwargs(cfg)
    stores = {s: Store(C.STORE / s, cfg['lmax'], **kw) for s in a.splits.split(',')}
    rep = write_outputs(model, a.tag, stores, dev, a.amp, log, a.workers)
    if rep:
        log(f'val NDCG {json.dumps(rep)}')
        C.art(f'predict_{a.tag}.json').write_text(json.dumps({'tag': a.tag, **cfg, **rep}, indent=1))
    return rep
