from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C
from .model import Store
from .stats import DAY0, NAMES as STAT_NAMES, StatsTable, train_delta

SRC_FEED, TYP_CLICK = 1, 1
JMAX = 16
K_PER_FEED = 4
MIN_PREFIX = 4
EXTRA_DELTA = 2
MATCH_Q = 0.99
FEATS = ['max16', 'max4', 'last', 'mean64', 'centroid', 'cat_hist64', 'share']
STAT_FEATS = ['n2_pf', 'ctrx2_pf', 'u2_pf']
CTX = ['logM', 'logprefix', 'j']


def syn_tag(tag: str) -> str:
    return f'syn_{tag}'


def _hash(*cols, seed: int = 0) -> np.ndarray:
    """deterministic uniform [0, 1) per row from integer columns"""
    h = np.uint64(((seed + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
    for c in cols:
        h = (h ^ (np.asarray(c).astype(np.uint64) + np.uint64(0x632BE59BD9B4E019))) * np.uint64(0xBF58476D1CE4E5B9)
        h = h ^ (h >> np.uint64(31))
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def feats_masked(cat: np.ndarray, cv: np.ndarray) -> np.ndarray:
    V = cv[:, :, None] & cv[:, None, :]
    SC = V & (cat[:, :, None] == cat[:, None, :])
    n = np.maximum(cv.sum(1, keepdims=True), 1).astype(np.float64)
    mc = np.maximum(SC.sum(2), 1).astype(np.float64)
    ncat = np.round((cv / mc).sum(1, keepdims=True))
    B, M = cv.shape
    X = np.zeros((B, M, 30))
    for k in range(5):
        X[..., 5 + 4 * k] = 0.5
        X[..., 6 + 4 * k] = 0.5
    cf3_rank = np.broadcast_to((ncat + 1) / 2, (B, M))
    X[..., 25] = mc / n
    X[..., 26] = np.log(n) / np.log(300)
    X[..., 27] = ncat / n
    X[..., 28] = (np.round(cf3_rank * 2) / 2 - 1) / np.maximum(ncat, 1)
    X[..., 29] = np.round(cf3_rank * 2) / 2 == 1
    X[~cv] = 0.0
    return X.astype(np.float16).astype(np.float32)


def raw_history_items(tag: str, parent: Store) -> np.ndarray:
    paths = C.impression_files('train')
    parts = tag.split('_')
    if len(parts) == 3:
        paths = paths[int(parts[1]) : int(parts[2])]
    items, src, typ, fid = [], [], [], []
    for p in paths:
        d = pl.read_parquet(p, columns=['feed_id', 'history__item_id', 'history__event_source', 'history__event_type'])
        fid.append(d['feed_id'].to_numpy())
        h = d.select(
            pl.col('history__item_id').explode(),
            pl.col('history__event_source').explode(),
            pl.col('history__event_type').explode(),
        ).drop_nulls('history__item_id')
        items.append(h['history__item_id'].to_numpy())
        src.append(h['history__event_source'].to_numpy())
        typ.append(h['history__event_type'].to_numpy())
    fid, items = np.concatenate(fid), np.concatenate(items)
    assert np.array_equal(fid, parent.feed_id), f'{tag}: feeds of the parquet files differ from the store'
    assert (
        len(items) == len(parent.h_src)
        and np.array_equal(np.concatenate(src), parent.h_src)
        and np.array_equal(np.concatenate(typ), parent.h_typ)
    ), f'{tag}: histories of the parquet files differ from the store'
    return items.astype(np.int64)


def select_samples(
    parent: Store,
    hist_item: np.ndarray,
    jmax: int = JMAX,
    k: int = K_PER_FEED,
    min_prefix: int = MIN_PREFIX,
    seed: int = 0,
) -> dict:
    rawL = np.diff(parent.h_off)
    f_of = np.repeat(np.arange(parent.n, dtype=np.int64), rawL)
    j_of = np.arange(len(f_of), dtype=np.int64) - parent.h_off[f_of]
    key = (f_of << np.int64(32)) | hist_item
    order = np.lexsort((j_of, key))
    ks, js = key[order], j_of[order]
    grp = np.cumsum(np.r_[True, ks[1:] != ks[:-1]]) - 1
    oldest = js[np.r_[ks[1:] != ks[:-1], True]] if len(ks) else np.zeros(0, np.int64)
    is_new = np.empty(len(j_of), bool)
    is_new[order] = js == oldest[grp]
    ok = (
        (j_of < jmax)
        & (parent.h_src == SRC_FEED)
        & (parent.h_typ == TYP_CLICK)
        & (parent.h_eidx >= 0)
        & (hist_item > 0)
        & is_new
        & (rawL[f_of] - j_of - 1 >= min_prefix)
    )
    ev = np.flatnonzero(ok)
    pri = _hash(parent.feed_id[f_of[ev]], j_of[ev], seed=seed)
    o = np.lexsort((pri, f_of[ev]))
    ev = ev[o]
    fe = f_of[ev]
    first = np.r_[True, fe[1:] != fe[:-1]]
    rank = np.arange(len(ev)) - np.maximum.accumulate(np.where(first, np.arange(len(ev)), 0))
    ev = ev[rank < k]
    f, j = f_of[ev], j_of[ev]

    rows = np.flatnonzero((parent.tgt > 0) & (parent.c_eidx >= 0))
    rf = np.searchsorted(parent.c_off, rows, side='right') - 1
    o = np.lexsort((_hash(parent.feed_id[rf], rows - parent.c_off[rf], seed=seed + 1), rf))
    rows, rf = rows[o], rf[o]
    firstc = np.r_[True, rf[1:] != rf[:-1]]
    ctrl = np.full(parent.n, -1, np.int64)
    ctrl[rf[firstc]] = rows[firstc]
    hrow = parent.h_off[f] + j
    return dict(
        src=f.astype(np.int32),
        j=j.astype(np.int16),
        item=hist_item[hrow].astype(np.int32),
        eidx=parent.h_eidx[hrow].astype(np.int32),
        cat=parent.h_cat[hrow],
        ctrl_row=ctrl[f],
        n_eligible=int(ok.sum()),
    )


def assemble(
    parent: Store, f: np.ndarray, j: np.ndarray, p_eidx: np.ndarray, p_cat: np.ndarray, p_item: np.ndarray, lmax: int
) -> dict:
    Mf = parent.M[f]
    Mmax = int(Mf.max())
    r = np.arange(Mmax)
    full = np.where(r[None] < Mf[:, None], parent.c_off[f][:, None] + r[None], 0)
    neg = (r[None] < Mf[:, None]) & (parent.tgt[full] == 0)
    order = np.argsort(~neg, axis=1, kind='stable')
    ci = np.take_along_axis(full, order, 1)
    Mn = neg.sum(1)
    Ms = Mn + 1
    W = int(Ms.max())
    ci = np.pad(ci, ((0, 0), (0, max(0, W - Mmax))))[:, :W]
    cv = np.arange(W)[None] < Ms[:, None]
    is_pos = np.arange(W)[None] == Mn[:, None]
    take = cv & ~is_pos
    c_eidx = np.where(take, parent.c_eidx[ci], 0)
    c_eidx[is_pos] = p_eidx
    c_cat = np.where(take, parent.c_cat[ci], 0).astype(np.int64)
    c_cat[is_pos] = p_cat
    item = np.where(take, parent.item[ci], 0).astype(np.int64)
    item[is_pos] = p_item
    c_eidx = np.where(cv, c_eidx, -1)

    rawL = np.diff(parent.h_off)[f]
    L = np.clip(rawL - j.astype(np.int64) - 1, 0, lmax)
    Lm = max(int(L.max()), 1)
    k = np.arange(Lm)
    hv = k[None] < L[:, None]
    hi = np.where(hv, parent.h_off[f][:, None] + j.astype(np.int64)[:, None] + 1 + k[None], 0)
    return dict(cv=cv, ipos=Mn, c_eidx=c_eidx, c_cat=c_cat, item=item, hv=hv, hi=hi, ci=ci, neg=take)


class SynView:
    def __init__(
        self,
        parent: Store,
        path: Path,
        lmax: int = 256,
        extra_delta: int = EXTRA_DELTA,
        nostats: bool = False,
        kd: bool = False,
        set_name: str = 'syn',
    ):
        z = np.load(Path(path) / f'{set_name}.npz')
        self.parent, self.lmax, self.extra_delta, self.nostats = parent, lmax, extra_delta, nostats
        if kd and parent.kd is None:
            raise ValueError('SynView(kd=True) needs the parent Store with teacher=<name>')
        self.kd = kd
        self.src, self.j, self.p_item = z['src'].astype(np.int64), z['j'].astype(np.int64), z['item'].astype(np.int64)
        self.p_eidx, self.p_cat = z['eidx'].astype(np.int64), z['cat']
        if parent.xs is not None:
            raise NotImplementedError('extra columns xs.npy have no values for the inserted positive')
        self.n = len(self.src)
        self.M = (parent.M[self.src] - parent.npos[self.src] + 1).astype(np.int64)
        self.feed_id, self.day = parent.feed_id[self.src], parent.day[self.src]
        self.n_x = parent.n_x

    def delta(self, idx: np.ndarray, epoch: int = 0) -> np.ndarray:
        if self.nostats:
            return np.zeros(len(idx), np.int64)
        if self.parent.two:
            return train_delta(self.feed_id[idx], self.day[idx], epoch, self.parent.seed, two=True) + self.extra_delta
        d = train_delta(self.feed_id[idx], self.day[idx], epoch, self.parent.seed)
        d = np.where(d > 0, d + self.extra_delta, 0)
        return np.where(self.day[idx].astype(np.int64) - d >= DAY0, d, 0)

    def batch_np(self, idx: np.ndarray, epoch: int = 0) -> dict:
        p = self.parent
        a = assemble(p, self.src[idx], self.j[idx], self.p_eidx[idx], self.p_cat[idx], self.p_item[idx], self.lmax)
        cv, hv, hi, ce = a['cv'], a['hv'], a['hi'], a['c_eidx']
        he = np.where(hv, p.h_eidx[hi], -1)
        parts = [feats_masked(a['c_cat'], cv)]
        if p.stats is not None:
            parts.append(p.stats.features(a['item'], self.day[idx], self.delta(idx, epoch), cv))
        parts.append(np.where(cv, 1.0, 0.0).astype(np.float32)[..., None])
        B, W = cv.shape
        tgt = np.zeros((B, W), np.float32)
        tgt[np.arange(B), a['ipos']] = 1.0
        out = dict(
            c_valid=cv,
            h_valid=hv & (he >= 0),
            h_any=hv,
            c_emb=p.emb[np.maximum(ce, 0)],
            c_has=ce >= 0,
            h_emb=p.emb[np.maximum(he, 0)],
            c_cat=a['c_cat'],
            h_cat=p.h_cat[hi].astype(np.int64),
            h_typ=p.h_typ[hi].astype(np.int64),
            h_src=p.h_src[hi].astype(np.int64),
            xc=np.concatenate(parts, -1).astype(np.float32),
            u=np.zeros((B, p.uemb.shape[1]), p.uemb.dtype),
            pos=np.zeros((B, W), np.int64),
            tgt=tgt,
            is_syn=np.ones(1, np.int8),
        )
        if self.kd:
            out['kd'] = np.where(a['neg'], p.kd[a['ci']].astype(np.float32), 0.0).astype(np.float32)
            out['kd_valid'] = a['neg']
        if p.leaves is not None:
            out['leaf'] = np.zeros((B, W, p.leaves.n_trees), np.int64)
        return out


def _unit(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def _pct_at(v: np.ndarray, ok: np.ndarray, ipos: np.ndarray) -> np.ndarray:
    B = len(v)
    vp = v[np.arange(B), ipos][:, None]
    oth = ok.copy()
    oth[np.arange(B), ipos] = False
    n = oth.sum(1)
    less = ((v < vp) & oth).sum(1)
    eq = ((v == vp) & oth).sum(1)
    return np.where(n > 0, (less + 0.5 * eq) / np.maximum(n, 1), 0.5)


def positive_features(
    parent: Store, a: dict, stats: StatsTable | None, day: np.ndarray, delta: np.ndarray
) -> np.ndarray:
    cv, hv, hi, ipos = a['cv'], a['hv'], a['hi'], a['ipos']
    ce = a['c_eidx']
    has = cv & (ce >= 0)
    he_idx = np.where(hv, parent.h_eidx[hi], -1)
    hok = hv & (he_idx >= 0)
    E = _unit(parent.emb[np.maximum(ce, 0)]) * has[..., None]
    H = _unit(parent.emb[np.maximum(he_idx, 0)]) * hok[..., None]
    S = np.einsum('bmd,bld->bml', E, H)
    cnt = np.cumsum(hok, 1)
    out = []
    for w in (16, 4):
        Wm = hok & (cnt <= w)
        out.append(np.where(Wm[:, None, :], S, -2.0).max(-1))
    W1 = hok & (cnt == 1)
    out.append(np.where(W1[:, None, :], S, -2.0).max(-1))
    W64 = hok & (cnt <= 64)
    m = _unit((H * W64[..., None]).sum(1))
    out.append(np.einsum('bmd,bd->bm', E, m))
    cen = _unit(E.sum(1))
    out.append(np.einsum('bmd,bd->bm', E, cen))
    hc = parent.h_cat[hi].astype(np.int64)
    out.append(((a['c_cat'][:, :, None] == hc[:, None, :]) & W64[:, None, :]).any(-1).astype(np.float32))
    SC = cv[:, :, None] & cv[:, None, :] & (a['c_cat'][:, :, None] == a['c_cat'][:, None, :])
    out.append(SC.sum(2) / np.maximum(cv.sum(1, keepdims=True), 1))
    cols = [_pct_at(v, has, ipos) for v in out]
    if stats is not None:
        sf = stats.features(a['item'], day, delta, cv)
        B = len(cv)
        for nm in STAT_FEATS:
            cols.append(sf[np.arange(B), ipos, STAT_NAMES.index(nm)])
    rawL = hv.sum(1)
    cols += [np.log(cv.sum(1)) / np.log(300), np.log1p(rawL) / np.log(257), a['j'] / JMAX]
    return np.stack(cols, 1).astype(np.float32)


def sample_features(
    parent: Store, s: dict, stats: StatsTable | None, seed: int, lmax: int = 256, budget: int = 40000, log=print
) -> tuple[np.ndarray, np.ndarray]:
    n = len(s['src'])
    F = len(FEATS) + (len(STAT_FEATS) if stats is not None else 0) + len(CTX)
    fs, fc = np.full((n, F), np.nan, np.float32), np.full((n, F), np.nan, np.float32)
    f, j = s['src'].astype(np.int64), s['j'].astype(np.int64)
    day = parent.day[f]
    d_real = train_delta(parent.feed_id[f], day, 0, seed)
    d_syn = np.where(d_real > 0, d_real + EXTRA_DELTA, 0)
    d_syn = np.where(day.astype(np.int64) - d_syn >= DAY0, d_syn, 0)
    order = np.argsort(parent.M[f], kind='stable')
    i, t0 = 0, time.time()
    while i < n:
        e = i
        while e < n and (e - i + 1) * parent.M[f[order[e]]] <= budget:
            e += 1
        b = order[i : max(e, i + 1)]
        i = max(e, i + 1)
        a = assemble(parent, f[b], j[b], s['eidx'][b], s['cat'][b], s['item'][b], lmax)
        a['j'] = j[b]
        fs[b] = positive_features(parent, a, stats, day[b], d_syn[b])
        cb = b[s['ctrl_row'][b] >= 0]
        if len(cb):
            r = s['ctrl_row'][cb]
            a = assemble(parent, f[cb], j[cb], parent.c_eidx[r], parent.c_cat[r], parent.item[r].astype(np.int64), lmax)
            a['j'] = j[cb]
            fc[cb] = positive_features(parent, a, stats, day[cb], d_real[cb])
    log(f'  features of {n} samples ({time.time() - t0:.0f}s)')
    return fs, fc


def _phi(x: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = (x - mu) / sd
    iu = np.triu_indices(z.shape[1], 1)
    return np.concatenate([z, z * z - 1, z[:, iu[0]] * z[:, iu[1]]], 1)


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 60) -> np.ndarray:
    """L2 logistic regression by Newton steps (float64, with intercept), balanced classes"""
    X1 = np.c_[np.ones(len(X)), X].astype(np.float64)
    wcls = np.where(y == 1, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))
    beta = np.zeros(X1.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X1 @ beta, -30, 30)))
        g = X1.T @ (wcls * (p - y)) / len(y) + l2 * np.r_[0, beta[1:]]
        Hm = (X1 * (wcls * p * (1 - p))[:, None]).T @ X1 / len(y) + l2 * np.diag(np.r_[0, np.ones(len(beta) - 1)])
        step = np.linalg.solve(Hm, g)
        beta -= step
        if np.abs(step).max() < 1e-7:
            break
    return beta


def _auc(s: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    w = np.ones(len(s)) if w is None else w
    o = np.argsort(s, kind='stable')
    s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    wp, wn = np.bincount(inv, w * (y == 1)), np.bincount(inv, w * (y == 0))
    cn = np.cumsum(wn) - wn
    return float((wp * (cn + 0.5 * wn)).sum() / max(wp.sum() * wn.sum(), 1e-12))


def _mlp_auc(Xa, ya, wa, Xb, yb, wb, seed: int = 0) -> float:
    """independent check: a small MLP trained on half A (weighted), weighted AUC on half B"""
    import torch

    torch.manual_seed(seed)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    ta = torch.tensor((Xa - mu) / sd, dtype=torch.float32)
    tb = torch.tensor((Xb - mu) / sd, dtype=torch.float32)
    ya_t, wa_t = torch.tensor(ya, dtype=torch.float32), torch.tensor(wa / wa.mean(), dtype=torch.float32)
    net = torch.nn.Sequential(
        torch.nn.Linear(Xa.shape[1], 64),
        torch.nn.GELU(),
        torch.nn.Linear(64, 64),
        torch.nn.GELU(),
        torch.nn.Linear(64, 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(6):
        perm = torch.randperm(len(ta), generator=g)
        for k in range(0, len(ta), 4096):
            i = perm[k : k + 4096]
            loss = (
                torch.nn.functional.binary_cross_entropy_with_logits(net(ta[i]).squeeze(-1), ya_t[i], reduction='none')
                * wa_t[i]
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        s = net(tb).squeeze(-1).numpy()
    return _auc(s, yb, wb)


def fit_match(
    fs: np.ndarray,
    fc: np.ndarray,
    names: list[str],
    fid: np.ndarray,
    q: float = MATCH_Q,
    max_fit: int = 300_000,
    log=print,
) -> dict:
    m = ~np.isnan(fc).any(1) & ~np.isnan(fs).any(1)
    if m.sum() > max_fit:
        m &= _hash(fid, seed=23) < max_fit / m.sum()
    xs, xc, h = fs[m], fc[m], _hash(fid[m], seed=17) < 0.5
    mu, sd = xs.mean(0), xs.std(0) + 1e-6
    X = np.r_[xs, xc]
    y = np.r_[np.zeros(len(xs)), np.ones(len(xc))]
    half = np.r_[h, h]

    beta_a = _fit_logistic(_phi(X[half], mu, sd), y[half])
    sc_b = np.c_[np.ones((~half).sum()), _phi(X[~half], mu, sd)] @ beta_a
    auc_before = _auc(sc_b, y[~half])
    beta = _fit_logistic(_phi(X, mu, sd), y)
    w = np.exp(np.clip(np.c_[np.ones(len(xs)), _phi(xs, mu, sd)] @ beta, -20, 20))
    c = float(np.quantile(w, q))
    acc = np.minimum(1.0, w / c)

    ws = np.r_[acc, np.ones(len(xc))]
    a_mlp_before = _mlp_auc(X[half], y[half], np.ones(half.sum()), X[~half], y[~half], np.ones((~half).sum()))
    a_mlp_after = _mlp_auc(X[half], y[half], ws[half], X[~half], y[~half], ws[~half])
    gaps = {}
    for k, nm in enumerate(names):
        gaps[nm] = {
            'control': round(float(xc[:, k].mean()), 4),
            'synthetic': round(float(xs[:, k].mean() - xc[:, k].mean()), 4),
            'accepted': round(float((xs[:, k] * acc).sum() / acc.sum() - xc[:, k].mean()), 4),
        }
    ess = float(acc.sum() ** 2 / (acc**2).sum() / len(acc))
    rep = {
        'names': names,
        'mu': mu.tolist(),
        'sd': sd.tolist(),
        'beta': beta.tolist(),
        'c': c,
        'q': q,
        'n_samples': int(len(xs)),
        'acceptance': round(float(acc.mean()), 4),
        'ess': round(ess, 4),
        'auc_logistic_heldout_before': round(auc_before, 4),
        'auc_mlp_heldout_before': round(a_mlp_before, 4),
        'auc_mlp_heldout_after': round(a_mlp_after, 4),
        'gaps_mean_percentile': gaps,
    }
    log(
        f'match: {len(xs)} samples with a control; separability synthetic vs control (held-out feeds): logistic {auc_before:.4f}, '
        f'MLP before {a_mlp_before:.4f} -> after acceptance {a_mlp_after:.4f} (gate <= 0.60); acceptance {acc.mean():.3f}, ESS {ess:.3f}'
    )
    log(f'  {"feature":12s} {"control":>8s} {"synth−ctl":>10s} {"accepted−ctl":>13s}')
    for nm, g in gaps.items():
        log(f'  {nm:12s} {g["control"]:8.4f} {g["synthetic"]:+10.4f} {g["accepted"]:+13.4f}')
    return rep


def accept_prob(feats: np.ndarray, match: dict) -> np.ndarray:
    mu, sd, beta = (np.asarray(match[k]) for k in ('mu', 'sd', 'beta'))
    w = np.exp(np.clip(np.c_[np.ones(len(feats)), _phi(feats, mu, sd)] @ beta, -20, 20))
    return np.minimum(1.0, w / match['c'])


def build_samples(
    tag: str,
    stats: StatsTable | None,
    k: int = K_PER_FEED,
    jmax: int = JMAX,
    seed: int = 0,
    force: bool = False,
    log=print,
) -> Path:
    out = C.STORE / syn_tag(tag)
    sp = out / 'samples.npz'
    cfg = {
        'parent': tag,
        'k': k,
        'jmax': jmax,
        'min_prefix': MIN_PREFIX,
        'seed': seed,
        'stats': stats is not None,
        'extra_delta': EXTRA_DELTA,
        'parent_done': (C.STORE / tag / '.done').read_text(),
    }
    if (
        sp.exists()
        and not force
        and (out / 'samples.json').exists()
        and json.loads((out / 'samples.json').read_text()) == cfg
    ):
        log(f'{syn_tag(tag)}: samples ready, skipped')
        return out
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    (out / '.done').unlink(missing_ok=True)
    parent = Store(C.STORE / tag, 256)
    s = select_samples(parent, raw_history_items(tag, parent), jmax, k, MIN_PREFIX, seed)
    log(
        f'{syn_tag(tag)}: {parent.n} feeds, eligible fresh feed clicks {s["n_eligible"]} ({s["n_eligible"] / parent.n:.2f} per feed), '
        f'samples {len(s["src"])}, with a control {(s["ctrl_row"] >= 0).mean():.3f} ({time.time() - t0:.0f}s)'
    )
    fs, fc = sample_features(parent, s, stats, seed, log=log)
    tmp = out / 'samples.tmp.npz'
    np.savez(
        tmp,
        src=s['src'],
        j=s['j'],
        item=s['item'],
        eidx=s['eidx'],
        cat=s['cat'],
        ctrl_row=s['ctrl_row'],
        fs=fs,
        fc=fc,
        feed_id=parent.feed_id[s['src']],
    )
    tmp.replace(sp)
    (out / 'samples.json').write_text(json.dumps(cfg))
    return out


def feature_names(stats: bool) -> list[str]:
    return FEATS + (STAT_FEATS if stats else []) + CTX


def apply_match(
    tag: str, match: dict | None, seed: int = 0, log=print, name: str = 'syn', accept_all: bool = False
) -> dict:
    out = C.STORE / syn_tag(tag)
    z = np.load(out / 'samples.npz')
    n = len(z['src'])
    if match is None:
        p = np.ones(n)
    else:
        assert len(match['names']) == z['fs'].shape[1], 'match model built for other features (stats on / off)'
        p = accept_prob(z['fs'], match)
    keep = np.ones(n, bool) if accept_all else _hash(z['feed_id'], z['j'], seed=seed + 2) < p
    tmp = out / f'{name}.tmp.npz'
    np.savez(
        tmp,
        src=z['src'][keep],
        j=z['j'][keep],
        item=z['item'][keep],
        eidx=z['eidx'][keep],
        cat=z['cat'][keep],
        accept=p[keep].astype(np.float32),
    )
    tmp.replace(out / f'{name}.npz')
    meta = {
        'parent': tag,
        'samples': n,
        'accepted': int(keep.sum()),
        'match': match_id(match),
        'seed': seed,
        'accept_all': accept_all,
        'created': time.strftime('%F %T'),
    }
    if name == 'syn':
        (out / 'meta.json').write_text(json.dumps(meta))
        (out / '.done').write_text(meta['created'])
    else:
        (out / f'meta_{name}.json').write_text(json.dumps(meta))
    log(f'{syn_tag(tag)}: {"accepted" if name == "syn" else name} {keep.sum()} of {n} ({keep.mean():.3f})')
    return meta


def build_set(tags: list[str], name: str, log=print) -> dict:
    assert name != 'syn' and name.isidentifier(), f"set name {name!r}: not 'syn', letters / digits / _"
    mp = C.STORE / 'syn_match.json'
    match = json.loads(mp.read_text()) if mp.exists() else None
    metas = {}
    for t in tags:
        if not (C.STORE / syn_tag(t) / '.done').exists():
            raise FileNotFoundError(f'{syn_tag(t)} not finished: `avito-ranker-v2 build-synth --train {t}` first')
        metas[t] = apply_match(t, match, name=name, accept_all=True, log=log)
    return metas


def match_id(match: dict | None) -> str:
    return 'none' if match is None else hashlib.sha256(json.dumps(match['beta']).encode()).hexdigest()[:12]


def _samples_job(args):
    """spawned process: paths passed explicitly"""
    from . import common as CC

    tag, use_stats, k, jmax, seed, force, data, store = args
    CC.DATA, CC.STORE = Path(data), Path(store)
    stats = StatsTable() if use_stats else None
    build_samples(tag, stats, k, jmax, seed, force, log=lambda m: print(m, flush=True))
    return tag


def build_synth(
    tags: list[str],
    stats: bool = True,
    k: int = K_PER_FEED,
    jmax: int = JMAX,
    fit_stores: int = 4,
    no_match: bool = False,
    seed: int = 0,
    jobs: int = 1,
    force: bool = False,
    log=print,
) -> dict:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    args = [(t, stats, k, jmax, seed, force, str(C.DATA), str(C.STORE)) for t in tags]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context('spawn')) as ex:
            list(ex.map(_samples_job, args))
    else:
        st = StatsTable() if stats else None
        for t in tags:
            build_samples(t, st, k, jmax, seed, force, log=log)
    log(f'samples ready for {len(tags)} stores ({time.time() - t0:.0f}s)')
    names = feature_names(stats)
    match = None
    if not no_match:
        zs = [np.load(C.STORE / syn_tag(t) / 'samples.npz') for t in tags[:fit_stores]]
        match = fit_match(
            np.concatenate([z['fs'] for z in zs]),
            np.concatenate([z['fc'] for z in zs]),
            names,
            np.concatenate([z['feed_id'] for z in zs]),
            log=log,
        )
        match['fit_stores'] = tags[:fit_stores]
        (C.STORE / 'syn_match.json').write_text(json.dumps(match, indent=1))
    metas = {t: apply_match(t, match, seed, log) for t in tags}
    tot = sum(m['samples'] for m in metas.values())
    acc = sum(m['accepted'] for m in metas.values())
    log(f'synthetic feeds: {acc} accepted of {tot} samples ({time.time() - t0:.0f}s)')
    return {'match': match, 'stores': metas}
