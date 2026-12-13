from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ln import data as LN_D
from ln import x2 as LN_X2

from recipes_0400.common.constants import GAP_DAYS, moscow_day, user_group_key

HIST_EXT_NAMES = [
    'n_hist_fut_all',
    'n_hist_fut_t1',
    'n_hist_fut_deep',
    'min_hist_fut_gap',
    'n_hist_past',
    'has_hist_fut',
]
N_HIST_EXT = len(HIST_EXT_NAMES)
N_X2_EXT_FEATURES = LN_X2.N_FEATURES + N_HIST_EXT
N_OBS_COLS = LN_X2.N_OBS


def _island_bounds(ts: np.ndarray, is_train: bool) -> tuple[np.ndarray, np.ndarray]:
    """Island start/end timestamps; in train never crosses the Sep 15-16 (days 20711-20712) gap."""
    ts = np.asarray(ts, dtype=np.int64)
    if not is_train:
        return np.full_like(ts, int(ts.min())), np.full_like(ts, int(ts.max()))
    days = moscow_day(ts)

    gap_lo = GAP_DAYS[0]
    m1 = days < gap_lo
    lo = np.empty_like(ts)
    hi = np.empty_like(ts)
    if m1.any():
        lo[m1] = int(ts[m1].min())
        hi[m1] = int(ts[m1].max())
    if (~m1).any():
        lo[~m1] = int(ts[~m1].min())
        hi[~m1] = int(ts[~m1].max())
    return lo, hi


def _build_hist_mention_index(splits: list[LN_D.Split]) -> dict:
    """Build CSR index item_id -> sorted (ts, person_key, typ) of history events across given splits."""
    items_all, ts_all, pk_all, typ_all = [], [], [], []
    for sp in splits:
        assert sp.h_item is not None, 'Split must be loaded with with_hitem=True'
        h_it = sp.h_item.cpu().numpy().astype(np.int64)
        h_tp = sp.h_typ.cpu().numpy().astype(np.int8)
        H = sp.H_np
        pk = user_group_key(sp.user_id, sp.feed_id)
        f_ts = np.repeat(sp.ts.astype(np.int64), H)
        f_pk = np.repeat(pk, H)
        ok = h_it > 0
        items_all.append(h_it[ok])
        ts_all.append(f_ts[ok])
        pk_all.append(f_pk[ok])
        typ_all.append(h_tp[ok])
    if not items_all:
        return {
            'uniq': np.zeros(0, np.int64),
            'off': np.zeros(1, np.int64),
            'ts': np.zeros(0, np.int64),
            'pk': np.zeros(0, np.int64),
            'typ': np.zeros(0, np.int8),
        }
    it = np.concatenate(items_all)
    ts = np.concatenate(ts_all)
    pk = np.concatenate(pk_all)
    tp = np.concatenate(typ_all)
    order = np.argsort(it, kind='mergesort')
    it, ts, pk, tp = it[order], ts[order], pk[order], tp[order]
    uniq, first_idx = np.unique(it, return_index=True)
    off = np.r_[first_idx, len(it)]
    return {'uniq': uniq, 'off': off, 'ts': ts, 'pk': pk, 'typ': tp}


def compute_hist_ext_features(
    sp: LN_D.Split,
    feeds: np.ndarray,
    hist_index: dict,
    *,
    is_train: bool,
    policy: str = 'natural',
    epoch: int = 0,
    thin_prob: float = 1.0,
    horizon_sec: int = 96 * 3600,
    max_probe: int = 64,
    chunk_rows: int = 250_000,
) -> np.ndarray:
    feeds = np.asarray(feeds, dtype=np.int64)
    M = sp.M_np[feeds]
    total_rows = int(M.sum())
    out = np.zeros((total_rows, N_HIST_EXT), dtype=np.float32)
    uniq = hist_index['uniq']
    if total_rows == 0 or len(uniq) == 0:
        return out

    rows = sp.rows_of(feeds)
    c_items = sp.item[rows]
    f_ts = sp.ts[feeds]
    f_pk = user_group_key(sp.user_id[feeds], sp.feed_id[feeds])
    lo_isl, hi_isl = _island_bounds(f_ts, is_train=is_train)

    rng = np.random.default_rng(1337 + int(epoch) * 101 + (1 if policy == 'private' else 0))
    if policy == 'public':
        fut_h = rng.integers(int(60.5 * 3600), 96 * 3600 + 1, size=len(feeds))
    elif policy == 'private':
        fut_h = rng.integers(0, int(60.5 * 3600) + 1, size=len(feeds))
    else:
        fut_h = np.full(len(feeds), horizon_sec, dtype=np.int64)

    r_ts = np.repeat(f_ts, M)
    r_pk = np.repeat(f_pk, M)
    r_tmin = np.repeat(np.maximum(lo_isl, f_ts - horizon_sec), M)
    r_tmax = np.repeat(np.minimum(hi_isl, f_ts + fut_h), M)

    h_off = hist_index['off']
    h_ts = hist_index['ts']
    h_pk = hist_index['pk']
    h_typ = hist_index['typ']

    for a in range(0, total_rows, chunk_rows):
        b = min(a + chunk_rows, total_rows)
        ci = c_items[a:b]
        idx = np.searchsorted(uniq, ci)
        found = (idx < len(uniq)) & (uniq[np.minimum(idx, len(uniq) - 1)] == ci)
        f_pos = np.flatnonzero(found)
        if len(f_pos) == 0:
            continue
        ui = idx[f_pos]
        s0 = h_off[ui]
        cnt = np.minimum(h_off[ui + 1] - s0, max_probe)
        tot_ev = int(cnt.sum())
        if tot_ev == 0:
            continue

        ev_pos = np.repeat(s0, cnt) + (
            np.arange(tot_ev, dtype=np.int64) - np.repeat(np.r_[0, np.cumsum(cnt)[:-1]], cnt)
        )
        row_local = np.repeat(f_pos, cnt)
        ets = h_ts[ev_pos]
        epk = h_pk[ev_pos]
        etp = h_typ[ev_pos]

        keep = epk != r_pk[a + row_local]
        if thin_prob < 1.0:
            keep &= rng.random(tot_ev) < thin_prob
        if not keep.any():
            continue
        row_local, ets, etp = row_local[keep], ets[keep], etp[keep]
        t_cur = r_ts[a + row_local]
        fut = (ets > t_cur) & (ets <= r_tmax[a + row_local])
        past = (ets < t_cur) & (ets >= r_tmin[a + row_local])

        n_chunk = b - a
        if fut.any():
            rl_f = row_local[fut]
            dt_f = (ets[fut] - t_cur[fut]).astype(np.float64)
            tp_f = etp[fut]
            n_fut = np.bincount(rl_f, minlength=n_chunk).astype(np.float32)
            n_t1 = np.bincount(rl_f[tp_f == 1], minlength=n_chunk).astype(np.float32)
            n_dp = np.bincount(rl_f[tp_f >= 2], minlength=n_chunk).astype(np.float32)
            min_dt = np.full(n_chunk, np.inf, dtype=np.float64)
            np.minimum.at(min_dt, rl_f, dt_f)
            has_f = n_fut > 0
            out[a:b, 0] = np.log1p(n_fut)
            out[a:b, 1] = np.log1p(n_t1)
            out[a:b, 2] = np.log1p(n_dp)
            out[a:b, 3] = np.where(has_f, np.exp(-min_dt / 21600.0), 0.0).astype(np.float32)
            out[a:b, 5] = has_f.astype(np.float32)
        if past.any():
            n_past = np.bincount(row_local[past], minlength=n_chunk).astype(np.float32)
            out[a:b, 4] = np.log1p(n_past)
    return out


def build_x2_extended_for_store(
    store: Path,
    train_tags: list[str],
    dom_table: Path,
    out_name: str = 'x2ext',
    *,
    draws: int = 5,
    hold_name: str = 'e11',
    device: str = 'cpu',
    super_pool: float = 0.08,
    mult: tuple[float, float] = (0.6, 1.6),
) -> dict:
    t0 = time.time()
    dev = torch.device(device)
    tr = LN_D.Split(store, train_tags, 0, dev, with_items=True, with_hitem=True)
    va = LN_D.Split(store, ['val'], 0, dev, with_items=True, with_hitem=True)
    te = LN_D.Split(store, ['test'], 0, dev, with_items=True, with_hitem=True)

    tab = pl.read_parquet(dom_table, columns=['feed_id', 'p']).select(
        pl.col('feed_id').cast(pl.Int64), pl.col('p').cast(pl.Float64)
    )
    j = (
        pl.DataFrame({'feed_id': tr.feed_id.astype(np.int64)})
        .with_row_index('r')
        .join(tab, on='feed_id', how='left')
        .sort('r')
    )
    rand = j['p'].fill_null(0.0).to_numpy() > 0.5

    eff_sp = 1.0 if tr.nf < 2000 else float(super_pool)
    e_tr = LN_X2.Engine.build([tr], device=dev, train=True, super_pool=eff_sp, probe=64, mult=mult)
    bank = LN_X2.horizon_bank(te.ts, te.user_id)
    e_va = LN_X2.Engine.build([va], device=dev, train=False, probe=96, bank=bank)

    e_te = LN_X2.Engine.build([va, te], device=dev, train=False, probe=96)

    hidx_tr = _build_hist_mention_index([tr])
    hidx_va = _build_hist_mention_index([va])
    hidx_te = _build_hist_mention_index([va, te])

    thin_tr = 1.0 if tr.nf < 5000 else min(1.0, (va.nf + te.nf) / max(tr.nf, 1))

    def _x2_batch(
        eng: LN_X2.Engine, sp: LN_D.Split, feeds: np.ndarray, policy: str, rflag=None, ep: int = 0
    ) -> np.ndarray:
        chunks = []
        for i in range(0, len(feeds), 256):
            f = feeds[i : i + 256]
            b = sp.gather(torch.from_numpy(f).to(sp.device))
            x = eng.batch(sp, b, policy=policy, epoch=ep, random_order=None if rflag is None else rflag[f])
            chunks.append(x[b['cm'].to(x.device)].float().cpu().numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, LN_X2.N_FEATURES), np.float32)

    sizes = []
    for t in train_tags:
        with np.load(store / t / 'feeds.npz') as f:
            sizes.append((len(f['feed_id']), int(f['c_off'][-1])))
    f0 = np.r_[0, np.cumsum([s[0] for s in sizes])]
    r0 = np.r_[0, np.cumsum([s[1] for s in sizes])]

    meta = {'name': out_name, 'n_features': N_X2_EXT_FEATURES, 'n_obs': N_OBS_COLS, 'draws': draws, 'files': {}}

    def _save(path: Path, nrows: int, row_idx: np.ndarray, arr: np.ndarray, key: str):
        out = np.zeros((nrows, N_X2_EXT_FEATURES), dtype=np.float16)
        if len(row_idx):
            out[row_idx] = arr.astype(np.float16)
        np.save(path, out)
        cov = float((np.abs(arr[:, N_OBS_COLS:]).sum(1) > 0).mean()) if len(arr) else 0.0
        meta['files'][key] = {'rows': int(nrows), 'computed': int(len(row_idx)), 'covered': round(cov, 5)}

    def _safe_rows_of(sp_obj: LN_D.Split, feeds_arr: np.ndarray) -> np.ndarray:
        return sp_obj.rows_of(feeds_arr) if len(feeds_arr) else np.zeros(0, np.int64)

    for k, t in enumerate(train_tags):
        hold = np.load(store / t / f'hold_{hold_name}.npy')
        g = np.arange(f0[k], f0[k + 1])
        hf = g[hold]
        fit = g[~hold]
        rows_h = _safe_rows_of(tr, hf) - r0[k]
        rows_fit = _safe_rows_of(tr, fit) - r0[k]

        for ep in range(draws):
            out_ep = store / t / f'xcand_{out_name}_e{ep}.npy'
            if out_ep.exists() and out_ep.stat().st_size > 0:
                continue
            x41 = _x2_batch(e_tr, tr, fit, 'train', rflag=rand, ep=ep)
            x6 = compute_hist_ext_features(
                tr, fit, hidx_tr, is_train=True, policy='natural', epoch=ep, thin_prob=thin_tr
            )
            _save(out_ep, sizes[k][1], rows_fit, np.concatenate([x41, x6], axis=1), f'{t}/e{ep}')

        out_hold = store / t / f'xcand_{out_name}.npy'
        if not (out_hold.exists() and out_hold.stat().st_size > 0):
            x41_h = _x2_batch(e_tr, tr, hf, 'natural', rflag=rand)
            x6_h = compute_hist_ext_features(tr, hf, hidx_tr, is_train=True, policy='natural', thin_prob=thin_tr)
            _save(out_hold, sizes[k][1], rows_h, np.concatenate([x41_h, x6_h], axis=1), f'{t}/hold')
        print(f'[x2ext] shard {k + 1}/{len(train_tags)} ({t}) ready elapsed={time.time() - t0:.0f}s', flush=True)

    allv = np.arange(va.nf)
    vrows = va.rows_of(allv)
    for pol, suf in (('test', ''), ('public', '_k4'), ('private', '_k7')):
        x41 = _x2_batch(e_va, va, allv, pol)
        x6 = compute_hist_ext_features(va, allv, hidx_va, is_train=False, policy=pol)
        _save(
            store / 'val' / f'xcand_{out_name}{suf}.npy',
            va.nc,
            vrows,
            np.concatenate([x41, x6], axis=1),
            f'val{suf}/{pol}',
        )

    allt = np.arange(te.nf)
    trows = te.rows_of(allt)
    x41_t = _x2_batch(e_te, te, allt, 'natural')
    x6_t = compute_hist_ext_features(te, allt, hidx_te, is_train=False, policy='natural')
    _save(store / 'test' / f'xcand_{out_name}.npy', te.nc, trows, np.concatenate([x41_t, x6_t], axis=1), 'test/natural')

    meta['elapsed_sec'] = round(time.time() - t0, 2)
    (store / f'x2cand_{out_name}.json').write_text(json.dumps(meta, indent=2))
    return meta
