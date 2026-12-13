import os
from pathlib import Path

import numpy as np

CACHE = Path(os.environ.get('HOME', '.')) / 'anonlink_cache'


def load(tag):
    z = np.load(CACHE / f'{tag}.npz')
    d = {k: z[k] for k in z.files}
    d['code'] = np.repeat(np.arange(len(d['M']), dtype=np.int64), d['M'])
    d['hcode'] = np.repeat(np.arange(len(d['H']), dtype=np.int64), d['H'])
    d['idx'] = np.arange(len(d['item'])) - np.repeat(d['coff'][:-1], d['M'])
    return d


def rank_in_group(code, x):
    """average rank (0-based) of x within groups, ties averaged."""
    o = np.lexsort((x, code))
    xs, cs = x[o], code[o]
    n = len(x)
    newgrp = np.r_[True, cs[1:] != cs[:-1]]
    newval = newgrp | np.r_[True, xs[1:] != xs[:-1]]
    run_id = np.cumsum(newval) - 1
    run_start = np.flatnonzero(newval)
    run_len = np.diff(np.r_[run_start, n])
    grp_start = np.maximum.accumulate(np.where(newgrp, np.arange(n), 0))
    pos = np.arange(n) - grp_start
    first_pos = pos[run_start]
    avg = first_pos + (run_len - 1) / 2.0
    r = np.empty(n)
    r[o] = avg[run_id]
    return r


def auc_within(code, y, x):
    """pair-weighted within-feed AUC of score x for binary y; also mean per-feed AUC."""
    y = (y > 0).astype(np.int64)
    r = rank_in_group(code, x.astype(np.float64))
    ng = code.max() + 1
    npos = np.bincount(code, weights=y, minlength=ng)
    n = np.bincount(code, minlength=ng)
    nneg = n - npos
    srank = np.bincount(code, weights=r * y, minlength=ng)
    u = srank - npos * (npos - 1) / 2.0
    ok = (npos > 0) & (nneg > 0)
    pairs = npos * nneg
    pw = u[ok].sum() / pairs[ok].sum()
    pf = np.mean(u[ok] / pairs[ok])
    return pw, pf


def ndcg_feed(code, y, s, rng=None):
    """per-feed NDCG (binary gain, full list); ties broken randomly."""
    y = (y > 0).astype(np.float64)
    if rng is None:
        rng = np.random.default_rng(0)
    tie = rng.random(len(s)) * 1e-9
    o = np.lexsort((-(s + tie * 0), -s - tie, code))
    o = np.lexsort((-(s.astype(np.float64)) - tie, code))
    cs = code[o]
    start = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1]
    cnt = np.diff(np.r_[start, len(cs)])
    pos = np.arange(len(cs)) - np.repeat(start, cnt)
    disc = 1.0 / np.log2(pos + 2.0)
    ng = code.max() + 1
    dcg = np.bincount(cs, weights=y[o] * disc, minlength=ng)
    npos = np.bincount(code, weights=y, minlength=ng).astype(np.int64)
    cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2, 4000)))]
    idcg = cum[npos]
    out = np.where(npos > 0, dcg / np.maximum(idcg, 1e-12), 1.0)
    return out


def report(name, code, y, x, fmask=None):
    pw, pf = auc_within(code, y, x)
    nd = ndcg_feed(code, y, x)
    if fmask is not None:
        nd = nd[fmask]
    print(f'{name:>40s}  AUCpair {pw:.4f}  AUCfeed {pf:.4f}  NDCG {nd.mean():.4f}', flush=True)
    return pw, nd.mean()
