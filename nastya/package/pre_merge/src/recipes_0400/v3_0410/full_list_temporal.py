from pathlib import Path
import json
import sys

import numpy as np
import polars as pl
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recipes_0400.common.constants import scored_feed_mask, moscow_day
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed, verify_submission_frame, break_ties_fp32
from recipes_0400.v3_0410.build_final7_record import R6, STORE, SUB_DIR, _load_split_v7, _make_segments, _build_X_v7

REGIMES = {'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}


class Split:
    def __init__(self, split):
        with np.load(STORE / split / 'feeds.npz') as d:
            self.fid, self.uid, self.ts = d['feed_id'], d['user_id'], d['ts']
            self.off = d['c_off']
            self.m, self.h = np.diff(self.off), np.diff(d['h_off'])
        self.code = np.repeat(np.arange(len(self.m)), self.m)
        self.seg = _make_segments(self.m, self.h, self.uid)
        self.keep = scored_feed_mask(self.fid, self.uid, self.ts)
        with np.load(STORE / split / 'cand.npz') as c:
            self.cat, self.f = c['cat'], c['f']
            self.keys = pl.DataFrame({'feed_id': self.fid[self.code], 'item_id': c['item']}).with_row_index('_r')
            if split == 'val':
                self.y = torch.tensor(c['tgt'], dtype=torch.float32)

    def features(self, suffix):
        code = self.code
        m, h = self.m[code], self.h[code]
        d = _load_split_v7(self.keys, code, m, self.seg[code], suffix)
        x, _ = _build_X_v7(d, code, m, h, self.uid[code] == 0, add_gbdt=True, add_hawkes=True)
        base = zfeed(code, d['final4'])
        group = code * (int(self.cat.max()) + 1) + self.cat
        counts = np.bincount(group)[group]
        cat_mean = np.bincount(group, weights=base)[group] / counts
        cat_best = np.full(group.max() + 1, -np.inf)
        np.maximum.at(cat_best, group, base)
        best = np.maximum.reduceat(base, self.off[:-1])[code]
        context = np.column_stack(
            [
                np.log(m / 78),
                np.log1p(h) / 5,
                counts / m,
                cat_mean,
                cat_best[group] - base,
                best - base,
                self.f,
                np.abs(d['f5t2']) > 0,
            ]
        )
        return torch.from_numpy(np.column_stack((base, x, context)).astype('float32'))


def fit(data, features, ids, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn.Sequential(nn.Linear(features[0].shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    nn.init.zeros_(model[-1].weight)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.15)
    idcg = torch.tensor(np.r_[0, np.cumsum(1 / np.log2(np.arange(data.m.max()) + 2))], dtype=torch.float32)

    for epoch in range(12):
        order = ids[np.argsort(data.m[ids] + rng.uniform(0, 24, len(ids)))]
        batches = np.array_split(order, int(np.ceil(len(order) / 128)))
        for i in rng.permutation(len(batches)):
            batch = batches[i]
            slot = np.arange(data.m[batch].max())
            valid = torch.from_numpy(slot < data.m[batch, None])
            idx = torch.from_numpy(np.minimum(data.off[batch, None] + slot, data.off[batch + 1, None] - 1))
            x = features[(i + epoch) % len(features)][idx]
            y = data.y[idx] * valid
            residual = model(x).squeeze(-1)
            scores = (x[..., 0] + residual).masked_fill(~valid, -1e9)
            gain = y / idcg[y.sum(dim=1).long()].clamp_min(1)[:, None]
            penalty = (residual.square() * valid).sum(dim=1) / valid.sum(dim=1)
            loss = (-(scores.log_softmax(dim=1) * gain).sum(dim=1) + 0.05 * penalty).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def predict(x, models):

    return torch.cat(
        [b[:, 0] + 0.65 * torch.stack([m(b)[:, 0] for m in models]).mean(0) for b in x.split(65536)]
    ).numpy()


def main():
    torch.set_num_threads(3)
    data = Split('val')
    day = moscow_day(data.ts)
    late = day >= day.min() + 2
    features = [data.features(s) for s in REGIMES.values()]
    scores = [np.empty(len(x), dtype=np.float32) for x in features]
    all_models = []
    for held in [late, ~late]:
        held_users = data.uid[held & (data.uid != 0)]
        ids = np.flatnonzero(data.keep & ~held & ~np.isin(data.uid, held_users))
        models = [fit(data, features[:2], ids, seed) for seed in (101, 202, 303)]
        for x, pred in zip(features, scores):
            rows = held[data.code]
            pred[rows] = predict(x[rows], models)
        all_models.extend(models)
    report = {}
    passed = True
    with np.load(SUB_DIR / 'final67_feed_metrics.npz') as ref:
        np.testing.assert_array_equal(data.fid, ref['feed_id'])
        for r, pred in zip(REGIMES, scores):
            value = ndcg_pessimistic_per_feed(data.code, data.y.numpy(), pred)
            for model in ('f6', 'f7'):
                diff = value - ref[model + '_' + r]
                se = diff[data.keep].std(ddof=1) / np.sqrt(data.keep.sum())
                row = dict(
                    ndcg=value[data.keep].mean(),
                    delta=diff[data.keep].mean(),
                    se=se,
                    forward=diff[late & data.keep].mean(),
                    reverse=diff[~late & data.keep].mean(),
                )
                report[r + '_vs_' + model] = row
                passed &= min(row['forward'], row['reverse']) > 0 and row['delta'] > 1.96 * se
    report['passed'] = bool(passed)
    print(json.dumps(report, indent=2))
    (SUB_DIR / 'full_list_temporal_audit.json').write_text(json.dumps(report, indent=2))
    if passed:
        test = Split('test')
        keys = test.keys.drop('_r')
        s = break_ties_fp32(
            keys['feed_id'].to_numpy(), keys['item_id'].to_numpy(), predict(test.features('test'), all_models)
        )
        sample = pl.read_parquet(R6 / 'sample_submission.parquet').drop('score')
        result = sample.join(keys.with_columns(pl.Series('score', s)), on=sample.columns, how='left', validate='1:1')
        verify_submission_frame(result, sample)
        result.write_parquet(SUB_DIR / 'full_list_temporal.parquet')


if __name__ == '__main__':
    main()
