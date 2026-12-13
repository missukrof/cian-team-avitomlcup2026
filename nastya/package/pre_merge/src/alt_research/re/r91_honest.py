from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed
from recipes_0400.r6_ensemble_submit.judge_0400 import make_six_user_halves
from recipes_0400.v2_0406.build_final6_trust_region import STORE, _make_segments
from recipes_0400.v3_0410.build_final7_record import _load_split_v7

REG = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7'}
GAMMAS = (0.25, 0.35, 0.5, 0.6, 0.7, 0.85)


def load_val():
    with np.load(STORE / 'val/feeds.npz') as f:
        fid, uid, ts, coff, hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        item, tgt = c['item'], c['tgt'].astype(np.float64)
    M = np.diff(coff).astype(np.int64)
    H = np.diff(hoff).astype(np.int64)
    code = np.repeat(np.arange(len(fid), dtype=np.int64), M)
    seg_f = _make_segments(M, H, uid)
    seg_row = np.repeat(seg_f, M)
    key = pl.DataFrame({'feed_id': np.repeat(fid, M), 'item_id': item}).with_row_index('_r')
    bz = {r: zfeed(code, _load_split_v7(key, code, np.repeat(M, M), seg_row, suf)['final4']) for r, suf in REG.items()}
    sc = scored_feed_mask(fid, uid, ts)
    halves = make_six_user_halves(uid, fid)
    six = [h & sc for h in halves] + [(~h) & sc for h in halves]
    held = [(~h) & sc for h in halves] + [h & sc for h in halves]
    return code, tgt, bz, (seg_row != 3).astype(np.float64), six, held


def per_feed_tables(code, tgt, bz, noncold, delta):
    """NDCG per feed for every gamma and regime: dict[r] -> (len(GAMMAS), n_feeds)."""
    return {
        r: np.stack([ndcg_pessimistic_per_feed(code, tgt, bz[r] + g * noncold * delta[r]) for g in GAMMAS]) for r in REG
    }


def honest(tab, fit, held):
    out = {r: [] for r in REG}
    for f, h in zip(fit, held):
        obj = 0.3 * tab['pub_k4'][:, f].mean(1) + 0.7 * tab['priv_k7'][:, f].mean(1)
        gi = int(np.argmax(obj))
        for r in REG:
            out[r].append(tab[r][gi, h].mean())
    return {r: np.array(v) for r, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='forms1')
    ap.add_argument('--specs', required=True)
    ap.add_argument(
        '--seg3', type=float, default=0.0, help='multiplier of the delta on anon/H0 feeds (0 = final7 rule)'
    )
    args = ap.parse_args()
    code, tgt, bz, noncold, fit, held = load_val()
    noncold = noncold + args.seg3 * (1.0 - noncold)
    cache = {}

    def npz(tag):
        if tag not in cache:
            cache[tag] = np.load(ROOT / f're/r90_oof_{tag}.npz')
        return cache[tag]

    z = npz(args.tag)
    names = sorted({k.split('__')[0] for k in z.files})

    def one(part, r):
        tag, var = part.split('/') if '/' in part else (args.tag, part)
        return npz(tag)[f'{var}__{r}'].astype(np.float64)

    def delta(spec):
        parts = spec.split('+')
        return {r: np.mean([one(p, r) for p in parts], 0) for r in REG}

    tE = per_feed_tables(code, tgt, bz, noncold, delta('E'))
    hE = honest(tE, fit, held)
    print(f'variants available: {names}')
    print(f'E honest: ' + ' '.join(f'{r} {hE[r].mean():.6f}' for r in REG), flush=True)
    for spec in args.specs.split(','):
        t = per_feed_tables(code, tgt, bz, noncold, delta(spec))
        h = honest(t, fit, held)
        row = ' '.join(f'{r} {(h[r] - hE[r]).mean():+.6f} ({int((h[r] - hE[r] > 0).sum())}/6)' for r in REG)
        print(f'{spec:>24s} vs E: {row}', flush=True)


if __name__ == '__main__':
    main()
