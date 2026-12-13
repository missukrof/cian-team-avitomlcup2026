from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker_v2 import common as C

from .e4 import E4Store
from .train import train_fold


def rows_of(st, feeds: np.ndarray) -> np.ndarray:
    feeds = np.sort(np.asarray(feeds))
    if not len(feeds):
        return np.zeros(0, np.int64)
    return np.concatenate([np.arange(st.c_off[f], st.c_off[f + 1]) for f in feeds])


def anchor_scores(st, oof_dir: Path, store: str, arm: str) -> np.ndarray:
    fold = train_fold(st)
    s = np.full(len(st.item), np.nan, np.float32)
    for h in (0, 1):
        rows = rows_of(st, np.flatnonzero(fold != h))
        d = pl.read_parquet(oof_dir / f'e4_{arm}_h{h}_s20_oof_{store}.parquet', columns=['item_id', 'score'])
        if d.height != len(rows) or not np.array_equal(
            d['item_id'].to_numpy(), np.asarray(st.item)[rows].astype(np.int64)
        ):
            raise ValueError(f'{store} h{h}: out-of-fold rows do not follow the store order of fold {1 - h}')
        s[rows] = d['score'].to_numpy()
    if not np.isfinite(s).all():
        raise ValueError(f'{store}: rows without an out-of-fold score')
    return s


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name')
    ap.add_argument('oof_dir', type=Path)
    ap.add_argument('--arm', default='stats_calibrated')
    ap.add_argument('--train', action='append', default=None)
    a = ap.parse_args(argv)
    for store in a.train or [f'train_{i}_{i + 32}' for i in range(0, 512, 32)]:
        st = E4Store(C.STORE / store, 32)
        s = anchor_scores(st, a.oof_dir, store, a.arm)
        out = C.STORE / store / f'anchor_{a.name}.npy'
        tmp = C.STORE / store / f'anchor_{a.name}.tmp.npy'
        np.save(tmp, s)
        tmp.replace(out)
        (C.STORE / store / f'anchor_{a.name}.json').write_text(
            json.dumps({'arm': a.arm, 'rows': int(len(s)), 'source': str(a.oof_dir)})
        )
        print(f'{store}: anchor_{a.name}.npy {len(s)} rows, score mean {s.mean():.3f} sd {s.std():.3f}', flush=True)


if __name__ == '__main__':
    main()
