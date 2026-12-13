from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed, verify_submission_frame, zfeed
from recipes_0400.r6_ensemble_submit.judge_0400 import make_six_user_halves
from recipes_0400.v2_0406.build_final6_trust_region import R6, STORE

REG = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7'}
W = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5)


def align(key: pl.DataFrame, path: Path) -> np.ndarray:
    d = pl.read_parquet(path).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64), pl.col('score').cast(pl.Float64)
    )
    j = key.join(d, on=['feed_id', 'item_id'], how='left').sort('_r')
    s = j['score'].to_numpy()
    if np.isnan(s).any() or j['score'].null_count():
        raise ValueError(f'{path}: {int(np.isnan(s).sum())} rows missing')
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ours', required=True)
    ap.add_argument('--ext', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    with np.load(STORE / 'val/feeds.npz') as f:
        fid, uid, ts, coff = f['feed_id'], f['user_id'], f['ts'], f['c_off']
    with np.load(STORE / 'val/cand.npz') as c:
        item, tgt = c['item'], c['tgt'].astype(np.float64)
    M = np.diff(coff)
    code = np.repeat(np.arange(len(fid)), M)
    key = pl.DataFrame(
        {'feed_id': np.repeat(fid, M).astype(np.int64), 'item_id': item.astype(np.int64)}
    ).with_row_index('_r')
    o = np.load(ROOT / f'submissions/{args.ours}_val.npz')
    assert np.array_equal(o['item_id'], item)
    ours = {r: zfeed(code, o[r].astype(np.float64)) for r in REG}
    ext = {}
    for r, suf in REG.items():
        p = Path(f'{args.ext}_{suf}.parquet')
        ext[r] = zfeed(code, align(key, p if p.exists() else Path(f'{args.ext}_val.parquet')))
    sc = scored_feed_mask(fid, uid, ts)
    tab = {r: np.stack([ndcg_pessimistic_per_feed(code, tgt, ours[r] + w * ext[r]) for w in W]) for r in REG}
    print('single ext:', {r: round(float(ndcg_pessimistic_per_feed(code, tgt, ext[r])[sc].mean()), 5) for r in REG})
    print(
        'all-val by w:',
        {
            w: (round(float(tab['pub_k4'][i, sc].mean()), 5), round(float(tab['priv_k7'][i, sc].mean()), 5))
            for i, w in enumerate(W)
        },
    )
    halves = make_six_user_halves(uid, fid)
    fits = [h & sc for h in halves] + [(~h) & sc for h in halves]
    helds = [(~h) & sc for h in halves] + [h & sc for h in halves]
    gain = {r: [] for r in REG}
    for f, h in zip(fits, helds):
        i = int(np.argmax(0.3 * tab['pub_k4'][:, f].mean(1) + 0.7 * tab['priv_k7'][:, f].mean(1)))
        for r in REG:
            gain[r].append(tab[r][i, h].mean() - tab[r][0, h].mean())
    print(
        'honest gain over ours:',
        {r: (round(float(np.mean(v)), 6), int((np.array(v) > 0).sum())) for r, v in gain.items()},
    )
    wi = int(np.argmax(0.3 * tab['pub_k4'][:, sc].mean(1) + 0.7 * tab['priv_k7'][:, sc].mean(1)))
    w = W[wi]
    print('chosen w:', w)
    with np.load(STORE / 'test/feeds.npz') as f:
        tfid, tcoff = f['feed_id'], f['c_off']
    with np.load(STORE / 'test/cand.npz') as c:
        titem = c['item']
    tM = np.diff(tcoff)
    tcode = np.repeat(np.arange(len(tfid)), tM)
    tkey = pl.DataFrame(
        {'feed_id': np.repeat(tfid, tM).astype(np.int64), 'item_id': titem.astype(np.int64)}
    ).with_row_index('_r')
    s = zfeed(tcode, align(tkey, ROOT / f'submissions/{args.ours}.parquet')) + w * zfeed(
        tcode, align(tkey, Path(f'{args.ext}_test.parquet'))
    )
    clean = break_ties_fp32(np.repeat(tfid, tM), titem, s)
    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    sub = sample.join(
        pl.DataFrame({'feed_id': np.repeat(tfid, tM), 'item_id': titem, 'score': clean}),
        on=['feed_id', 'item_id'],
        how='left',
    )
    assert sub['score'].null_count() == 0
    sub.write_parquet(ROOT / f'submissions/{args.out}.parquet')
    print('saved', args.out, verify_submission_frame(sub, sample))


if __name__ == '__main__':
    main()
