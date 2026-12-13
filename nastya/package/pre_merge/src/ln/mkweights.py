from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import data as D


def feeds_of(store: Path, tags: list[str]) -> dict:
    uid, fid, ts, M, H = [], [], [], [], []
    for t in tags:
        with np.load(store / t / 'feeds.npz') as f:
            uid.append(f['user_id'].astype(np.int64))
            fid.append(f['feed_id'].astype(np.int64))
            ts.append(f['ts'].astype(np.int64))
            M.append(np.diff(f['c_off']))
            H.append(np.diff(f['h_off']))
    return dict(
        user_id=np.concatenate(uid),
        feed_id=np.concatenate(fid),
        ts=np.concatenate(ts),
        M=np.concatenate(M),
        H=np.concatenate(H),
    )


def feed_ndcg(score: np.ndarray, tgt: np.ndarray, M: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    off = np.r_[0, np.cumsum(M)]
    out = np.full(len(M), np.nan)
    cs = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(int(M.max())) + 2.0))]
    for a in range(0, len(M), chunk):
        b = min(a + chunk, len(M))
        lo, hi = off[a], off[b]
        s, y, m = score[lo:hi].astype(np.float64), tgt[lo:hi], M[a:b]
        code = np.repeat(np.arange(b - a), m)
        P = np.flatnonzero(y > 0)
        if not len(P):
            continue
        n_p = m[code[P]]
        rows = np.repeat(off[a + code[P]] - lo, n_p) + (
            np.arange(int(n_p.sum())) - np.repeat(np.r_[0, np.cumsum(n_p)[:-1]], n_p)
        )
        pp = np.repeat(P, n_p)
        tie = (s[rows] == s[pp]) & (rows != pp)
        ahead = (s[rows] > s[pp]) | (tie & ((y[rows] <= 0) | (rows < pp)))
        place = np.bincount(np.repeat(np.arange(len(P)), n_p), ahead, minlength=len(P))
        dcg = np.bincount(code[P], 1.0 / np.log2(place + 2.0), minlength=b - a)
        k = np.bincount(code[P], minlength=b - a)
        out[a:b] = np.where(k > 0, dcg / np.maximum(cs[k], 1e-12), np.nan)
    return out


def kish(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w**2).sum() / len(w))


def boost(a) -> None:
    store, tags = Path(a.store), (a.tags.split(',') if a.tags else D.train_tags())
    fe = feeds_of(store, tags)
    tgt = np.concatenate([np.load(store / t / 'cand.npz')['tgt'] for t in tags])
    ref = np.load(a.ref)
    assert len(ref) == len(tgt) == int(fe['M'].sum()), 'reference, targets and stores do not have the same rows'
    assert np.isfinite(ref).all(), 'the reference holds non-finite scores'
    nd = feed_ndcg(ref, tgt, fe['M'])
    has = np.isfinite(nd)
    lo, hi = map(float, a.clip.split(':'))
    w = np.ones(len(nd))
    raw = (1.0 - nd[has]).clip(0.0, 1.0) ** a.gamma
    w[has] = np.clip(raw / raw.mean(), lo, hi)
    w[has] /= w[has].mean()
    o = np.argsort(fe['feed_id'])
    np.savez(a.out, feed_id=fe['feed_id'][o], w=w[o].astype(np.float32))
    print(
        f'boost weights: reference NDCG on train feeds with a click {nd[has].mean():.5f} ({int(has.sum())} feeds); '
        f'weights min {w[has].min():.3f} max {w[has].max():.3f}, effective share {kish(w[has]):.3f} -> {a.out}'
    )


def rake(a) -> None:
    store, tags = Path(a.store), (a.tags.split(',') if a.tags else D.train_tags())
    tr, te = feeds_of(store, tags), feeds_of(store, ['test'])
    sc = D.scored_mask(te['user_id'], te['ts'])
    cats = lambda f, m=slice(None): {
        'M': np.digitize(f['M'][m], (21, 41, 81, 121)),
        'H': np.digitize(f['H'][m], (1, 21, 101)),
        'anon': (f['user_id'][m] == 0).astype(int),
    }
    cv, ct = cats(tr), cats(te, sc)
    w = np.ones(len(tr['M']))
    for _ in range(50):
        for k in cv:
            n = int(max(cv[k].max(), ct[k].max())) + 1
            pt = np.bincount(ct[k], minlength=n) / len(ct[k])
            pv = np.bincount(cv[k], weights=w, minlength=n) / w.sum()
            w = w * np.where(pv[cv[k]] > 0, pt[cv[k]] / np.maximum(pv[cv[k]], 1e-12), 1.0)
    lo, hi = map(float, a.clip.split(':'))
    w = np.clip(w / w.mean(), lo, hi)
    w /= w.mean()
    for k in cv:
        n = int(max(cv[k].max(), ct[k].max())) + 1
        print(
            f'  {k:4s} test '
            + ' '.join(f'{x:.3f}' for x in np.bincount(ct[k], minlength=n) / len(ct[k]))
            + ' | train '
            + ' '.join(f'{x:.3f}' for x in np.bincount(cv[k], minlength=n) / len(cv[k]))
            + ' | weighted '
            + ' '.join(f'{x:.3f}' for x in np.bincount(cv[k], weights=w, minlength=n) / w.sum())
        )
    o = np.argsort(tr['feed_id'])
    np.savez(a.out, feed_id=tr['feed_id'][o], w=w[o].astype(np.float32))
    print(
        f'rake weights: {len(w)} train feeds, min {w.min():.3f} max {w.max():.3f}, effective share {kish(w):.3f} -> {a.out}'
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['boost', 'rake'])
    ap.add_argument('--store', required=True)
    ap.add_argument('--tags', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ref', default='')
    ap.add_argument('--gamma', type=float, default=1.0)
    ap.add_argument('--clip', default='')
    a = ap.parse_args()
    a.clip = a.clip or ('0.25:4' if a.mode == 'boost' else '0.05:20')
    {'boost': boost, 'rake': rake}[a.mode](a)


if __name__ == '__main__':
    main()
