from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import zfeed
from recipes_0400.v2_0406.build_final6_trust_region import STORE, _audit_6h, _load_col, _make_segments
from recipes_0400.v3_0410.build_final7_record import _build_X_v7, _load_split_v7

torch.set_num_threads(8)
REG = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
TRAIN_REGS = ('pub_k4', 'priv_k7', 'x2off_k7')
K_PAD = 64


def extra_path(stem: str, suf: str) -> Path:
    for s in (suf, 'val_k7' if suf == 'val_k7_x2off' else suf, 'val'):
        p = ROOT / f'{stem}_{s}.parquet'
        if p.exists():
            return p
    raise FileNotFoundError(stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='82,182,282')
    ap.add_argument('--extra', action='append', default=[])
    ap.add_argument('--configs', default='')
    ap.add_argument('--rep', action='store_true')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(','))
    extras = dict(e.split('=', 1) for e in args.extra)
    t0 = time.time()

    with np.load(STORE / 'val/feeds.npz') as f:
        fid, uid, ts, coff, hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / 'val/cand.npz') as c:
        item, tgt = c['item'], c['tgt'].astype(np.float64)
    M = np.diff(coff).astype(np.int64)
    H = np.diff(hoff).astype(np.int64)
    code = np.repeat(np.arange(len(fid), dtype=np.int64), M)
    M_row, H_row = np.repeat(M, M), np.repeat(H, M)
    u0_row = np.repeat((uid == 0).astype(np.float32), M)
    seg_f = _make_segments(M, H, uid)
    seg_row = np.repeat(seg_f, M)
    sc = scored_feed_mask(fid, uid, ts)
    key = pl.DataFrame({'feed_id': np.repeat(fid, M), 'item_id': item}).with_row_index('_r')

    V = {r: _load_split_v7(key, code, M_row, seg_row, suf) for r, suf in REG.items()}
    bases = {r: V[r]['final4'] for r in REG}
    bz = {r: zfeed(code, bases[r]) for r in REG}
    XE, XG, EX = {}, {}, {}
    for r, suf in REG.items():
        XE[r], _ = _build_X_v7(V[r], code, M_row, H_row, u0_row, add_xdec83=True, add_gbdt=True, include_e5_ns=True)
        XG[r], _ = _build_X_v7(V[r], code, M_row, H_row, u0_row, add_xdec83=True, add_gbdt=False, include_e5_ns=True)
        zf4 = zfeed(code, bases[r])
        EX[r] = {}
        for name, stem in extras.items():
            z = zfeed(code, np.nan_to_num(_load_col(extra_path(stem, suf), key)))
            EX[r][name] = np.column_stack([z, z - zf4]).astype(np.float32)
    del V
    configs = {'E': (XE, []), 'E-gbdt': (XG, [])}
    for name in extras:
        configs[f'E+{name}'] = (XE, [name])
        if args.rep:
            configs[f'E-gbdt+{name}'] = (XG, [name])
    if len(extras) > 1:
        configs['E+all'] = (XE, list(extras))
    if args.configs:
        configs = {k: v for k, v in configs.items() if k in args.configs.split(',')}
    print(f'loaded {time.time() - t0:.0f}s configs={list(configs)}', flush=True)

    nf = len(fid)
    u_hash = (np.abs(uid.astype(np.int64)) * np.int64(2654435761) + fid.astype(np.int64) * (uid == 0)) % 5
    has_clk = np.add.reduceat((tgt > 0.5).astype(np.int32), coff[:-1]) > 0
    noncold = (seg_row != 3).astype(np.float64)
    top_idx = []
    for r in TRAIN_REGS:
        b = bz[r]
        rows = []
        for i in range(nf):
            a, e = int(coff[i]), int(coff[i + 1])
            rows.append(np.arange(a, e) if (e - a) <= K_PAD else (a + np.argpartition(b[a:e], -K_PAD)[-K_PAD:]))
        top_idx.append(rows)

    oof = {}
    for cname, (Xd, extra_names) in configs.items():
        Xr = {r: np.concatenate([Xd[r]] + [EX[r][n] for n in extra_names], axis=1) for r in REG}
        d_in = Xr['fresh'].shape[1]
        packs = []
        for r, rows in zip(TRAIN_REGS, top_idx):
            Xp = np.zeros((nf, K_PAD, d_in), dtype=np.float32)
            bp = np.full((nf, K_PAD), -1e4, dtype=np.float32)
            yp = np.zeros((nf, K_PAD), dtype=np.float32)
            mp = np.zeros((nf, K_PAD), dtype=np.float32)
            for i, idx in enumerate(rows):
                L = len(idx)
                Xp[i, :L], bp[i, :L], yp[i, :L], mp[i, :L] = Xr[r][idx], bz[r][idx], (tgt[idx] > 0.5), 1.0
            packs.append([torch.from_numpy(t) for t in (Xp, bp, yp, mp)])
        oof[cname] = {r: np.zeros(len(code)) for r in REG}
        for fk in range(5):
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk & (seg_f != 3))
            vm = (u_hash == fk)[code]
            for sd in seeds:
                torch.manual_seed(sd + fk)
                w = torch.nn.Linear(d_in, 1, bias=False)
                torch.nn.init.zeros_(w.weight)
                opt = torch.optim.AdamW(w.parameters(), lr=3e-3, weight_decay=1.2)
                for ep in range(25):
                    perm = np.random.default_rng(sd + fk * 100 + ep).permutation(tr_idx)
                    for bi in range(0, len(perm), 256):
                        fi = perm[bi : bi + 256]
                        loss = 0.0
                        for Xp, bp, yp, mp in packs:
                            xb, bb, yb, mb = Xp[fi], bp[fi], yp[fi], mp[fi]
                            s = bb + w(xb.reshape(-1, d_in)).reshape(len(fi), K_PAD)
                            logp = F.log_softmax(s.masked_fill(mb < 0.5, -1e9), dim=-1)
                            ys = yb.sum(-1, keepdim=True).clamp(min=1.0)
                            valid = (yb.sum(-1) > 0).float()
                            loss = loss + (-(yb / ys * logp).sum(-1) * valid).sum() / valid.sum().clamp(min=1.0)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                with torch.no_grad():
                    for r in REG:
                        oof[cname][r][vm] += w(torch.from_numpy(Xr[r][vm])).squeeze(-1).numpy() / len(seeds)
        print(f'  {cname} trained {time.time() - t0:.0f}s', flush=True)

    args6 = (code, tgt, sc, uid, fid, ts, seg_f, coff)
    res = {}
    for gamma in (0.35, 0.5, 0.7):
        cand = {k: {r: bz[r] + gamma * noncold * oof[k][r] for r in REG} for k in oof}
        for k in oof:
            ref = 'E' if k != 'E' else None
            for rname, base in (('final4', bases), ('E', cand.get('E'))):
                if base is None or (rname == 'E' and k == 'E'):
                    continue
                rep = _audit_6h(k, cand[k], base, *args6)
                g = rep['regimes']
                row = {r: (round(g[r]['delta'], 6), g[r]['halves_won'], g[r]['days_won']) for r in REG}
                res[f'{k}_g{gamma}_vs_{rname}'] = row
                print(f'[g={gamma}] {k} vs {rname}: {row}', flush=True)
    out = ROOT / f're/r86_report_{args.tag or "_".join(extras) or "calib"}.json'
    out.write_text(json.dumps(res, indent=1))
    print(f'done {time.time() - t0:.0f}s -> {out.name}', flush=True)


if __name__ == '__main__':
    main()
