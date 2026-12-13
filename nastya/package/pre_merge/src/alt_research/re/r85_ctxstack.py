from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import zfeed
from recipes_0400.v2_0406.build_final6_trust_region import STORE, _audit_6h, _make_segments
from recipes_0400.v3_0410.build_final7_record import _build_X_v7, _load_split_v7

torch.set_num_threads(8)
REG = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
CTX_FILE = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7'}
TRAIN_REGS = ('pub_k4', 'priv_k7', 'x2off_k7')
K_PAD = 64


class Net(nn.Module):
    def __init__(self, d_x: int, d_c: int, kind: str):
        super().__init__()
        self.kind, self.d_x = kind, d_x
        self.w = nn.Linear(d_x, 1, bias=False)
        nn.init.zeros_(self.w.weight)
        if kind in ('Bm', 'B'):
            self.v = nn.Linear(d_c, 1, bias=False)
            nn.init.zeros_(self.v.weight)
        if kind == 'B':
            self.U = nn.Parameter(torch.zeros(d_c, d_x))

    def delta(self, xc: torch.Tensor) -> torch.Tensor:
        x, c = xc[:, : self.d_x], xc[:, self.d_x :]
        d = self.w(x).squeeze(-1)
        if self.kind in ('Bm', 'B'):
            d = d + self.v(c).squeeze(-1)
        if self.kind == 'B':
            d = d + ((c @ self.U) * x).sum(-1)
        return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='82,182,282')
    ap.add_argument('--kinds', default='A,Bm,B')
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(','))
    kinds = args.kinds.split(',')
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
    X, C = {}, {}
    for r in REG:
        X[r], names = _build_X_v7(
            V[r], code, M_row, H_row, u0_row, add_xdec83=True, add_gbdt=True, add_hawkes=False, include_e5_ns=True
        )
        C[r] = np.load(ROOT / f're/r85_ctx_{CTX_FILE[r]}.npy').astype(np.float32)
        assert len(C[r]) == len(code)
    del V
    d_x, d_c = X['fresh'].shape[1], C['fresh'].shape[1]
    print(f'loaded {time.time() - t0:.0f}s; d_x={d_x} d_c={d_c}', flush=True)

    nf = len(fid)
    u_hash = (np.abs(uid.astype(np.int64)) * np.int64(2654435761) + fid.astype(np.int64) * (uid == 0)) % 5
    has_clk = np.add.reduceat((tgt > 0.5).astype(np.int32), coff[:-1]) > 0
    noncold = (seg_row != 3).astype(np.float64)

    def pack(r):
        XC = np.concatenate([X[r], C[r]], axis=1)
        Xp = np.zeros((nf, K_PAD, d_x + d_c), dtype=np.float32)
        bp = np.full((nf, K_PAD), -1e4, dtype=np.float32)
        yp = np.zeros((nf, K_PAD), dtype=np.float32)
        mp = np.zeros((nf, K_PAD), dtype=np.float32)
        b = bz[r]
        for i in range(nf):
            a, e = int(coff[i]), int(coff[i + 1])
            idx = np.arange(a, e) if (e - a) <= K_PAD else (a + np.argpartition(b[a:e], -K_PAD)[-K_PAD:])
            L = len(idx)
            Xp[i, :L], bp[i, :L], yp[i, :L], mp[i, :L] = XC[idx], b[idx], (tgt[idx] > 0.5), 1.0
        return [torch.from_numpy(t) for t in (Xp, bp, yp, mp)]

    packs = [pack(r) for r in TRAIN_REGS]
    XCfull = {r: np.concatenate([X[r], C[r]], axis=1) for r in REG}
    print(f'packed {time.time() - t0:.0f}s', flush=True)

    oof = {k: {r: np.zeros(len(code)) for r in REG} for k in kinds}
    for k in kinds:
        for fk in range(5):
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk & (seg_f != 3))
            vm = (u_hash == fk)[code]
            for sd in seeds:
                torch.manual_seed(sd + fk)
                net = Net(d_x, d_c, k)
                opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1.2)
                for ep in range(25):
                    perm = np.random.default_rng(sd + fk * 100 + ep).permutation(tr_idx)
                    for bi in range(0, len(perm), 256):
                        fi = perm[bi : bi + 256]
                        loss = 0.0
                        for Xp, bp, yp, mp in packs:
                            xb, bb, yb, mb = Xp[fi], bp[fi], yp[fi], mp[fi]
                            s = bb + net.delta(xb.reshape(-1, d_x + d_c)).reshape(len(fi), K_PAD)
                            logp = F.log_softmax(s.masked_fill(mb < 0.5, -1e9), dim=-1)
                            ys = yb.sum(-1, keepdim=True).clamp(min=1.0)
                            valid = (yb.sum(-1) > 0).float()
                            loss = loss + (-(yb / ys * logp).sum(-1) * valid).sum() / valid.sum().clamp(min=1.0)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                net.eval()
                with torch.no_grad():
                    for r in REG:
                        oof[k][r][vm] += net.delta(torch.from_numpy(XCfull[r][vm])).numpy() / len(seeds)
            print(f'  {k} fold {fk} {time.time() - t0:.0f}s', flush=True)

    res = {}
    args6 = (code, tgt, sc, uid, fid, ts, seg_f, coff)

    def short(rep):
        g = rep['regimes']
        return {r: (round(g[r]['delta'], 6), g[r]['halves_won'], g[r]['days_won']) for r in REG}

    for gamma in (0.35, 0.5, 0.7):
        cand = {k: {r: bz[r] + gamma * noncold * oof[k][r] for r in REG} for k in kinds}
        for k in kinds:
            rep = _audit_6h(f'{k}_g{gamma}', cand[k], bases, *args6)
            res[f'{k}_g{gamma}_vs_final4'] = short(rep)
            print(f'[g={gamma}] {k} vs final4: {short(rep)}', flush=True)
        for k in kinds:
            if k != 'A' and 'A' in kinds:
                rep = _audit_6h(f'{k}_vs_A_g{gamma}', cand[k], cand['A'], *args6)
                res[f'{k}_g{gamma}_vs_A'] = short(rep)
                print(f'[g={gamma}] {k} vs A: {short(rep)}  segs k7 {rep["regimes"]["priv_k7"]["segs"]}', flush=True)
    np.savez_compressed(
        ROOT / 're/r85_oof.npz', **{f'{k}_{r}': oof[k][r].astype(np.float32) for k in kinds for r in REG}
    )
    (ROOT / 're/r85_report.json').write_text(json.dumps(res, indent=1))
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
