from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 're'))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import ndcg_pessimistic_per_feed, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import STORE, _make_segments
from recipes_0400.v3_0410.build_final7_record import _build_X_v7, _load_split_v7

torch.set_num_threads(8)
REG = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
ANCHOR = {'z_final4', 'v_mean_minus_f4', 'xdec83_minus_f4', 'gbdt_minus_f4'}
FUT = {'b96_fm', 'f5t2_raw', 'f5t2_pos', 'f5t2_neg'}
SEEDS = (82, 182, 282)


def main():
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
    X, bz = {}, {}
    for r, suf in REG.items():
        V = _load_split_v7(key, code, M_row, seg_row, suf)
        X[r], names = _build_X_v7(V, code, M_row, H_row, u0_row, add_xdec83=True, add_gbdt=True, include_e5_ns=True)
        bz[r] = zfeed(code, V['final4'])
        del V
    print(f'loaded {time.time() - t0:.0f}s columns {names}', flush=True)
    nf = len(fid)
    u_hash = (np.abs(uid.astype(np.int64)) * np.int64(2654435761) + fid.astype(np.int64) * (uid == 0)) % 5
    has_clk = np.add.reduceat((tgt > 0.5).astype(np.int32), coff[:-1]) > 0
    member_cols = [j for j, n in enumerate(names) if n not in ANCHOR and not n.startswith('seg_') and n != 'v_std']
    nd = lambda s: ndcg_pessimistic_per_feed(code, tgt, s)[sc].mean()
    E = np.load(ROOT / 're/r90_oof_forms1.npz')
    noncold = (seg_row != 3).astype(np.float64)
    ref = {r: (nd(bz[r]), nd(bz[r] + 0.35 * noncold * E[f'E__{r}'].astype(np.float64))) for r in REG}
    print(
        'final4 / final7-style E(g=0.35): ' + ' '.join(f'{r} {a:.5f}/{b:.5f}' for r, (a, b) in ref.items()), flush=True
    )

    zcols = [j for j in member_cols if names[j] not in FUT and not names[j].startswith('f5t2')]
    print(
        'equal-weight mean of net members: '
        + ' '.join(f'{r} {nd(X[r][:, zcols].mean(1).astype(np.float64)):.5f}' for r in REG),
        flush=True,
    )
    K = 64
    VARS = {
        'P_wd1.2': (False, 1.2),
        'P_wd0.1': (False, 0.1),
        'P_nofut_wd1.2': (True, 1.2),
        'P_nofut_wd0.1': (True, 0.1),
    }
    for vname, (nofut, wd) in VARS.items():
        cols = [j for j in member_cols if not (nofut and names[j] in FUT)]
        d_in = len(cols)
        packs = []
        for r in ('pub_k4', 'priv_k7', 'x2off_k7'):
            Xr = X[r][:, cols]
            sel_score = X[r][:, zcols].mean(1)
            Xp = np.zeros((nf, K, d_in), np.float32)
            yp = np.zeros((nf, K), np.float32)
            mp = np.zeros((nf, K), np.float32)
            for i in range(nf):
                a, e = int(coff[i]), int(coff[i + 1])
                idx = np.arange(a, e) if (e - a) <= K else (a + np.argpartition(sel_score[a:e], -K)[-K:])
                L = len(idx)
                Xp[i, :L], yp[i, :L], mp[i, :L] = Xr[idx], (tgt[idx] > 0.5), 1.0
            packs.append([torch.from_numpy(t) for t in (Xp, yp, mp)])
        oof = {r: np.zeros(len(code)) for r in REG}
        wsum = np.zeros(d_in)
        for fk in range(5):
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk)
            vm = (u_hash == fk)[code]
            for sd in SEEDS:
                torch.manual_seed(sd + fk)
                w = torch.nn.Linear(d_in, 1, bias=False)
                torch.nn.init.constant_(w.weight, 1.0 / d_in)
                opt = torch.optim.AdamW(w.parameters(), lr=3e-3, weight_decay=wd)
                for ep in range(25):
                    perm = np.random.default_rng(sd + fk * 100 + ep).permutation(tr_idx)
                    for bi in range(0, len(perm), 256):
                        fi = perm[bi : bi + 256]
                        loss = 0.0
                        for Xp, yp, mp in packs:
                            xb, yb, mb = Xp[fi], yp[fi], mp[fi]
                            s = w(xb.reshape(-1, d_in)).reshape(len(fi), K)
                            logp = F.log_softmax(s.masked_fill(mb < 0.5, -1e9), dim=-1)
                            ys = yb.sum(-1, keepdim=True).clamp(min=1.0)
                            valid = (yb.sum(-1) > 0).float()
                            loss = loss + (-(yb / ys * logp).sum(-1) * valid).sum() / valid.sum().clamp(min=1.0)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                with torch.no_grad():
                    wsum += w.weight.numpy().ravel() / (5 * len(SEEDS))
                    for r in REG:
                        oof[r][vm] += w(torch.from_numpy(X[r][vm][:, cols])).squeeze(-1).numpy() / len(SEEDS)
        res = {r: nd(oof[r]) for r in REG}
        print(
            f'{vname:>15s}: '
            + ' '.join(
                f'{r} {res[r]:.5f} (vs final4 {res[r] - ref[r][0]:+.5f}, vs E {res[r] - ref[r][1]:+.5f})' for r in REG
            )
            + f' | {time.time() - t0:.0f}s',
            flush=True,
        )
        top = sorted(zip(wsum, [names[j] for j in cols]), key=lambda t: -abs(t[0]))
        print('      mean weights:', [(n, round(float(v), 3)) for v, n in top], flush=True)
        np.savez_compressed(ROOT / f're/r95_oof_{vname}.npz', **{r: oof[r].astype(np.float32) for r in REG})
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
