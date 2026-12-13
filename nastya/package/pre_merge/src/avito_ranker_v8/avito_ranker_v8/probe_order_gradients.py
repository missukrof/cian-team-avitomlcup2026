from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.infer import pick_device
from avito_ranker_v2.model import store_kwargs

from .e4 import E4, E4Store, click_vs_negatives, order_loss
from .train import load_model


def gradient_stats(click, order, params):
    g_click = torch.autograd.grad(click, params, retain_graph=True, allow_unused=True)
    g_order = torch.autograd.grad(order, params, allow_unused=True)
    return g_click, g_order


def compare(left, right):
    norm_left = sum(g.float().square().sum() for g in left if g is not None)
    norm_right = sum(g.float().square().sum() for g in right if g is not None)
    dot = sum((a.float() * b.float()).sum() for a, b in zip(left, right) if a is not None and b is not None)
    a, b = float(norm_left) ** 0.5, float(norm_right) ** 0.5
    return [a, b, b / a if a else None, float(dot) / (a * b) if a and b else None]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag')
    ap.add_argument('--store', default='train_0_32')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--batches', type=int, default=12)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--seed', type=int, default=17)
    a = ap.parse_args()
    if min(a.batches, a.batch_size) <= 0:
        ap.error('batches and batch size must be positive')
    dev = pick_device(a.device)
    model, cfg = load_model(a.tag, dev)
    if not isinstance(model, E4) or not cfg['aux']:
        ap.error('an E4 checkpoint with an order head is required')
    model.eval()
    st = E4Store(C.STORE / a.store, cfg['lmax'], **store_kwargs(cfg))
    indices = np.random.default_rng(a.seed).choice(st.n, a.batches * a.batch_size, replace=False)
    groups = {
        'decoder': list(model.decoder.parameters()),
        'click_mlp': [*model.h_norm.parameters(), *model.mlp.parameters()],
    }
    params = [p for group in groups.values() for p in group]
    values = {name: [] for name in groups}
    for idx in indices.reshape(a.batches, a.batch_size):
        b = st.batch(idx, dev)
        score, aux = model(b, return_aux=True)
        click = click_vs_negatives(score, b['tgt'], b['c_valid'])
        order = 5 * order_loss(aux, b['pos'], b['c_valid'], b['tgt'], 10, False)
        left, right = gradient_stats(click, order, params)
        start = 0
        for name, group in groups.items():
            stop = start + len(group)
            values[name].append(compare(left[start:stop], right[start:stop]))
            start = stop

    summary = {}
    names = ('click_norm', 'order_x5_norm', 'order_to_click', 'cosine')
    for group, vals in values.items():
        stats = {}
        for label, column in zip(names, zip(*vals)):
            valid = [x for x in column if x is not None]
            stats[label + '_median'] = float(np.median(valid)) if valid else None
        stats['negative_cosine_batches'] = sum(v[-1] is not None and v[-1] < 0 for v in vals)
        summary[group] = stats
    print(
        json.dumps(
            {
                'checkpoint': a.tag,
                'train_store': a.store,
                'batches': a.batches,
                'batch_size': a.batch_size,
                'fp32_no_dropout': True,
                'summary': summary,
                'per_batch': values,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == '__main__':
    main()
