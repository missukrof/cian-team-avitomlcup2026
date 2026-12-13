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
sys.path.insert(0, str(ROOT / 're'))

from recipes_0400.common.constants import scored_feed_mask
from recipes_0400.common.metrics import zfeed
from recipes_0400.v2_0406.build_final6_trust_region import STORE, _audit_6h, _load_col, _make_segments
from recipes_0400.v3_0410.build_final7_record import _build_X_v7, _load_split_v7
from r86_member_value import extra_path

torch.set_num_threads(8)
REG = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}


def rank_pct(code, x):
    o = np.lexsort((x, code))
    r = np.empty(len(x))
    starts = np.r_[0, np.flatnonzero(np.diff(code[o])) + 1]
    cnt = np.diff(np.r_[starts, len(x)])
    pos = np.arange(len(x)) - np.repeat(starts, cnt)
    r[o] = pos / np.maximum(np.repeat(cnt, cnt) - 1, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default='K128,RANK,FRESH,WD08,WD20,SEG')
    ap.add_argument('--seeds', default='82,182,282')
    ap.add_argument('--extra', action='append', default=[])
    ap.add_argument('--tag', default='')
    ap.add_argument(
        '--drop',
        type=float,
        default=0.0,
        help='random subspace: zero this share of input columns (not z_final4 / seg flags)',
    )
    ap.add_argument('--subseed', type=int, default=0)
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
    X, XR = {}, {}
    for r, suf in REG.items():
        X[r], names = _build_X_v7(V[r], code, M_row, H_row, u0_row, add_xdec83=True, add_gbdt=True, include_e5_ns=True)
        zf4 = zfeed(code, bases[r])
        for name, stem in extras.items():
            z = zfeed(code, np.nan_to_num(_load_col(extra_path(stem, suf), key)))
            X[r] = np.concatenate([X[r], np.column_stack([z, z - zf4]).astype(np.float32)], 1)
    del V
    if args.drop > 0:
        d_all = X['fresh'].shape[1]
        keep_always = set(range(22, 29))
        cand_cols = [j for j in range(d_all) if j not in keep_always]
        rng = np.random.default_rng(1000 + args.subseed)
        drop = rng.choice(cand_cols, int(round(args.drop * len(cand_cols))), replace=False)
        for r in REG:
            X[r][:, drop] = 0.0
        print(f'subspace {args.subseed}: dropped {sorted(drop.tolist())}', flush=True)
    nm = 23
    for r in REG:
        XR[r] = np.concatenate(
            [X[r], np.column_stack([rank_pct(code, X[r][:, j]) for j in range(nm)]).astype(np.float32)], 1
        )
    print(f'loaded {time.time() - t0:.0f}s d={X["fresh"].shape[1]}', flush=True)

    nf = len(fid)
    u_hash = (np.abs(uid.astype(np.int64)) * np.int64(2654435761) + fid.astype(np.int64) * (uid == 0)) % 5
    has_clk = np.add.reduceat((tgt > 0.5).astype(np.int32), coff[:-1]) > 0
    noncold = (seg_row != 3).astype(np.float64)
    seg_t = torch.from_numpy(seg_f.astype(np.int64))

    base_cfg = dict(kpad=64, rank=False, regs=('pub_k4', 'priv_k7', 'x2off_k7'), wd=1.2, seg=False)
    VAR = {
        'E': {},
        'K128': dict(kpad=128),
        'RANK': dict(rank=True),
        'FRESH': dict(regs=('fresh', 'pub_k4', 'priv_k7', 'x2off_k7')),
        'WD08': dict(wd=0.8),
        'WD20': dict(wd=2.0),
        'SEG': dict(seg=True),
        'R4': dict(regs=('pub_k4',)),
        'R7': dict(regs=('priv_k7',)),
    }
    run = ['E'] + [v for v in args.variants.split(',') if v and v != 'E']
    oof = {}
    for vname in run:
        cfg = {**base_cfg, **VAR[vname]}
        Xs = XR if cfg['rank'] else X
        d_in = Xs['fresh'].shape[1]
        K = cfg['kpad']
        packs = []
        for r in cfg['regs']:
            Xp = np.zeros((nf, K, d_in), np.float32)
            bp = np.full((nf, K), -1e4, np.float32)
            yp = np.zeros((nf, K), np.float32)
            mp = np.zeros((nf, K), np.float32)
            for i in range(nf):
                a, e = int(coff[i]), int(coff[i + 1])
                idx = np.arange(a, e) if (e - a) <= K else (a + np.argpartition(bz[r][a:e], -K)[-K:])
                L = len(idx)
                Xp[i, :L], bp[i, :L], yp[i, :L], mp[i, :L] = Xs[r][idx], bz[r][idx], (tgt[idx] > 0.5), 1.0
            packs.append([torch.from_numpy(t) for t in (Xp, bp, yp, mp)])
        oof[vname] = {r: np.zeros(len(code)) for r in REG}
        for fk in range(5):
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk & (seg_f != 3))
            vm = (u_hash == fk)[code]
            for sd in seeds:
                torch.manual_seed(sd + fk)
                w = torch.nn.Linear(d_in, 1, bias=False)
                torch.nn.init.zeros_(w.weight)
                params = list(w.parameters())
                if cfg['seg']:
                    ws = torch.nn.Linear(d_in, 4, bias=False)
                    torch.nn.init.zeros_(ws.weight)
                    params += list(ws.parameters())
                opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=cfg['wd'])

                def delta(xb, sb):
                    d = w(xb).squeeze(-1)
                    if cfg['seg']:
                        d = d + 0.5 * ws(xb).gather(1, sb.unsqueeze(-1)).squeeze(-1)
                    return d

                for ep in range(25):
                    perm = np.random.default_rng(sd + fk * 100 + ep).permutation(tr_idx)
                    for bi in range(0, len(perm), 256):
                        fi = perm[bi : bi + 256]
                        sb = seg_t[fi].unsqueeze(1).expand(-1, K).reshape(-1)
                        loss = 0.0
                        for Xp, bp, yp, mp in packs:
                            xb, bb, yb, mb = Xp[fi], bp[fi], yp[fi], mp[fi]
                            s = bb + delta(xb.reshape(-1, d_in), sb).reshape(len(fi), K)
                            logp = F.log_softmax(s.masked_fill(mb < 0.5, -1e9), dim=-1)
                            ys = yb.sum(-1, keepdim=True).clamp(min=1.0)
                            valid = (yb.sum(-1) > 0).float()
                            loss = loss + (-(yb / ys * logp).sum(-1) * valid).sum() / valid.sum().clamp(min=1.0)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                with torch.no_grad():
                    sr = torch.from_numpy(seg_row[vm].astype(np.int64))
                    for r in REG:
                        oof[vname][r][vm] += delta(torch.from_numpy(Xs[r][vm]), sr).numpy() / len(seeds)
        print(f'  {vname} trained {time.time() - t0:.0f}s', flush=True)

    args6 = (code, tgt, sc, uid, fid, ts, seg_f, coff)
    res = {}
    for gamma in (0.35, 0.5, 0.7):
        cand = {k: {r: bz[r] + gamma * noncold * oof[k][r] for r in REG} for k in oof}
        for k in oof:
            for rname, base in (('final4', bases), ('E', cand['E'])):
                if rname == 'E' and k == 'E':
                    continue
                g = _audit_6h(k, cand[k], base, *args6)['regimes']
                row = {r: (round(g[r]['delta'], 6), g[r]['halves_won'], g[r]['days_won']) for r in REG}
                res[f'{k}_g{gamma}_vs_{rname}'] = row
                print(f'[g={gamma}] {k} vs {rname}: {row}', flush=True)
    np.savez_compressed(
        ROOT / f're/r90_oof_{args.tag or "forms"}.npz',
        **{f'{k}__{r}': oof[k][r].astype(np.float32) for k in oof for r in REG},
    )
    (ROOT / f're/r90_report_{args.tag or "forms"}.json').write_text(json.dumps(res, indent=1))
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
