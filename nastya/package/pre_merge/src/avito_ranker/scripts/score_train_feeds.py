import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path.cwd()))
from avito_ranker.config import load_config
from avito_ranker.nn.extra import attach_extra
from avito_ranker.nn.feeds import FeedStore
from avito_ranker.nn.histories import HistoryStore
from avito_ranker.nn.pretrain import pick_device
from avito_ranker.nn.ranker import FeedBatcher, load_ranker_checkpoint, ndcg_of, ranker_from_hparams, score_store

cfg_path, ckpt, feeds_file, out_file = (Path(a) for a in sys.argv[1:5])
cfg = load_config(cfg_path)
from avito_ranker.cli import _nn_cfg
from avito_ranker.rescore import masked_columns_of

nn_cfg = _nn_cfg(cfg)
out = Path(nn_cfg['out_dir'])
hp, state = load_ranker_checkpoint(ckpt)
store = attach_extra(FeedStore.load(out / 'feeds_train.npz'), out, 'train', hp.get('extra', []), None)
if store.columns != list(hp['columns']):
    raise SystemExit(f"feeds_train columns differ from the checkpoint's ({ckpt.name})")
hist = HistoryStore.load(out / f'hist_train{hp.get("hist_suffix", "")}.npz') if hp.get('history') else None
dev = pick_device(nn_cfg['device'])
model = ranker_from_hparams(hp, state, hist.max_len if hist is not None else None).to(dev).eval()
if hp.get('cv_bias'):
    from avito_ranker.nn.attn_bias import attach_cv_bias

    attach_cv_bias(store, out, 'train', hp.get('hist_suffix', ''), hist.max_len)
want = pl.read_parquet(feeds_file)['feed_id'].cast(pl.Int64).to_numpy()
idx = np.flatnonzero(np.isin(store.feed_id.astype(np.int64), want))
if len(idx) < 0.9 * len(np.unique(want)):
    raise SystemExit(f'only {len(idx):,} of {len(np.unique(want)):,} listed feeds are in the train store')
masked = masked_columns_of(hp, store.columns, None, ckpt)
batcher = FeedBatcher(store, dev, hist, masked, release_host=False, cv_bias=bool(hp.get('cv_bias')))
scores = score_store(model, batcher, idx, (0.0,), batch_feeds=32)
nd, se = ndcg_of(store, idx, scores)
rows = np.concatenate([np.arange(store.offsets[g], store.offsets[g + 1]) for g in idx])
pl.DataFrame(
    {
        'feed_id': np.repeat(store.feed_id[idx], np.diff(store.offsets)[idx]),
        'item_id': store.item_id[rows],
        'target': store.target[rows].astype(np.int8),
        'score': scores[rows].astype(np.float32),
    }
).write_parquet(out_file)
print(f'dval {ckpt.name}: {len(idx):,} feeds, NDCG (neg40 lists) {nd:.5f} ± {se:.5f} -> {out_file}')
