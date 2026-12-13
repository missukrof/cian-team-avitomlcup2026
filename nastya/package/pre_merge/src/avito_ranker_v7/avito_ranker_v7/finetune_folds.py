from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import polars as pl
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.model import Store

from . import finetune as FT
from . import train as T


def parser() -> argparse.ArgumentParser:
    ap = FT.parser()
    ap.prog = 'python -m avito_ranker_v7.finetune_folds'
    ap.add_argument('--folds', required=True, help='parquet feed_id, fold')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--fold', help='a fold number or «all»')
    g.add_argument('--assemble', action='store_true')
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    folds = pl.read_parquet(a.folds).select(pl.col('feed_id').cast(pl.Int64), pl.col('fold').cast(pl.Int64))
    K = int(folds['fold'].max()) + 1
    if a.assemble:
        st = Store(C.STORE / 'val', 64)
        key = pl.DataFrame(
            {'feed_id': np.repeat(st.feed_id, st.M).astype(np.int64), 'item_id': st.item.astype(np.int64)}
        ).with_row_index('r')
        for suf in ('', '_s2', '_s5'):
            parts = pl.concat([pl.read_parquet(C.art(f'v7_{a.tag}_val_f{k}{suf}.parquet')) for k in range(K)])
            j = key.join(
                parts.select(pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), 'score'),
                on=['feed_id', 'item_id'],
                how='left',
            ).sort('r')
            assert parts.height == key.height and j['score'].null_count() == 0, (
                f'{suf}: rows scored {parts.height} of {key.height}'
            )
            j.select('feed_id', 'item_id', 'score').write_parquet(C.art(f'v7_{a.tag}_val{suf}.parquet'))
            log(f'assembled v7_{a.tag}_val{suf}.parquet ({j.height} rows)')
        return 0
    dev = FT.pick_device(a.device)
    src, cfg = FT.load_src(a.src, dev)
    recipe = FT.resolve_recipe(a, cfg, log)
    kw = FT.store_kwargs(cfg)
    va = Store(C.STORE / 'val', cfg['lmax'], **kw)
    fmap = dict(zip(folds['feed_id'].to_list(), folds['fold'].to_list()))
    fold_of = np.array([fmap.get(int(f), -1) for f in va.feed_id])
    assert (fold_of >= 0).all(), 'a val feed without a fold'
    log(
        f'model_{a.src}.pt (d {cfg["d"]}, n_x {cfg["n_x"]}); val feeds {va.n}, folds {K} ({np.bincount(fold_of).tolist()}); lr {a.lr}, epochs {a.epochs:g}, '
        f'ema {a.ema}, replay off [{recipe}]'
    )
    if a.fold == 'all':
        model, info = FT.finetune(src, [va], np.arange(va.n), None, [], [], a, dev, log)
        FT.save_model(
            model, cfg, C.art(f'model_{a.tag}_allval.pt'), {'src': a.src, 'mode': 'all-folds', 'fit': 'all val'}
        )
        te = Store(C.STORE / 'test', cfg['lmax'], **kw)
        fr = FT.frame(te, T.score_store(model, te, dev, a.amp, a.workers))
        fr.write_parquet(C.art(f'v7_{a.tag}_test.parquet'))
        log(
            f'all: {info["steps"]} steps, {info["sec_per_step"]} s/step; test -> v7_{a.tag}_test.parquet ({fr.height} rows)'
        )
        C.art(f'result_{a.tag}_all.json').write_text(json.dumps({**vars(a), **info}, indent=1, default=str))
        return 0
    k = int(a.fold)
    held = fold_of == k
    src_scores = T.score_store(src, va, dev, a.amp, a.workers)
    model, info = FT.finetune(src, [va], np.flatnonzero(~held), held, [], [], a, dev, log)
    rows = np.repeat(held, va.M)
    out = {**vars(a), **info, 'held_feeds': int(held.sum())}
    for suf, view, shift in (('', 'val', 0), ('_s2', 'val_c2', 2), ('_s5', 'val_c5', 5)):
        st = va if shift == 0 else Store(C.STORE / view, cfg['lmax'], **kw, eval_shift=shift)
        S = T.score_store(model, st, dev, a.amp, a.workers)
        FT.frame(st, S).filter(pl.Series(rows)).write_parquet(C.art(f'v7_{a.tag}_val_f{k}{suf}.parquet'))
        if shift == 0:
            pr = FT.paired_ndcg(va, S, src_scores, held)
            out.update(ndcg_source=pr['base'], ndcg_tuned=pr['new'], gain=pr['gain'], se=pr['se'])
            log(
                f'fold {k}: held-out feeds {int(held.sum())}: source {pr["base"]:.5f} -> fine-tuned {pr["new"]:.5f}, gain {pr["gain"]:+.5f} ± {pr["se"]:.5f}'
            )
    C.art(f'result_{a.tag}_f{k}.json').write_text(json.dumps(out, indent=1, default=str))
    log('done')
    return 0


if __name__ == '__main__':
    sys.exit(main())
