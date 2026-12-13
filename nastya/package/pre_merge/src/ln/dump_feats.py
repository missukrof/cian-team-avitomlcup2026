import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import data as D
from .train import Log, World, args_parser


@torch.no_grad()
def dump(w: World, part: str, regime: str) -> tuple[np.ndarray, list]:
    sp = w.split[part]
    X, names = None, None
    for f in D.epoch_plan(sp.M_np, np.arange(sp.nf), 0, 1024, 65536):
        b, t = w.prep(part, f, regime, train_mode=False)
        if X is None:
            names = list(t['names'])
            X = np.full((sp.nc, len(names)), np.nan, np.float32)
        X[b['ci'][b['cm']].cpu().numpy()] = t['X'][b['cm']].float().cpu().numpy()
    assert np.isfinite(X).all(), f'{part} {regime}: rows not covered or non-finite inputs'
    return X, names


def main():
    a = args_parser().parse_args(['score'] + sys.argv[1:])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out)
    w = World(a, log, need=['val', 'test'])
    for part, regimes in (('val', ('fresh', 'k4', 'k7')), ('test', ('fresh',))):
        sp = w.split[part]
        np.savez(out / f'rows_{part}.npz', feed_id=np.repeat(sp.feed_id, sp.M_np), item_id=sp.item)
        for r in regimes:
            X, names = dump(w, part, r)
            np.save(out / f'X_{part}_{r}.npy', X)
            log(f'{part} {r}: {X.shape} written')
    (out / 'names.json').write_text(json.dumps(names))


if __name__ == '__main__':
    main()
