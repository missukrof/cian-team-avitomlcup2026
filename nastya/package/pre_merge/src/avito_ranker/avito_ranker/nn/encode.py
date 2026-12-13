from __future__ import annotations

import numpy as np
import polars as pl
import torch

from .histories import HistoryStore
from .model import HistoryEncoder
from .pretrain import Batcher

NN_FEATURES = ['nn_cos']


@torch.no_grad()
def encode_candidates(store: HistoryStore, model: HistoryEncoder, batch_size: int = 512) -> pl.DataFrame:
    """(feed_id, item_id, nn_cos) for every candidate row of an encode store."""
    if store.cand_tok is None:
        raise ValueError('store was built without candidates')
    dev = next(model.parameters()).device
    model.eval()
    batcher = Batcher(store, dev)
    users = np.empty((len(store.feed_id), model.d), np.float32)
    for b in range(0, len(store.feed_id), batch_size):
        rows = np.arange(b, min(b + batch_size, len(store.feed_id)))
        t = batcher.tensors(rows)
        users[rows] = model.user_vectors(t['e'], t['etype'], t['source'], t['cat'], t['valid']).cpu().numpy()

    feed_row = np.searchsorted(store.feed_id, store.cand_feed)
    scores = np.zeros(len(store.cand_tok), np.float32)
    for b in range(0, len(store.cand_tok), 65536):
        sl = slice(b, b + 65536)
        e = batcher.embed(store.cand_tok[sl][:, None])[:, 0]
        v = model.item_tower(e)
        u = torch.from_numpy(users[feed_row[sl]]).to(dev)
        scores[sl] = (u * v).sum(-1).cpu().numpy()
    scores[store.cand_tok < 0] = 0.0
    return pl.DataFrame({'feed_id': store.cand_feed, 'item_id': store.cand_item, 'nn_cos': scores})


def attach_nn(frame: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """Join nn features to a feature table on (feed_id, item_id); missing pairs get 0."""
    s = scores.with_columns(
        pl.col('feed_id').cast(frame['feed_id'].dtype), pl.col('item_id').cast(frame['item_id'].dtype)
    )
    out = frame.join(s, on=['feed_id', 'item_id'], how='left')
    return out.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32) for c in NN_FEATURES])
