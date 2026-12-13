from __future__ import annotations

import argparse

from avito_ranker_v2 import common as C
from avito_ranker_v2.infer import pick_device
from avito_ranker_v2.model import Store, store_kwargs

from .train import load_model, write_scores


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag')
    ap.add_argument('--amp', default='off')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args(argv)
    dev = pick_device(a.device)
    model, cfg = load_model(a.tag, dev)
    kw = store_kwargs(cfg)
    write_scores(
        model, a.tag, {s: Store(C.STORE / s, cfg['lmax'], **kw) for s in ('val', 'test')}, dev, a.amp, workers=a.workers
    )


if __name__ == '__main__':
    main()
