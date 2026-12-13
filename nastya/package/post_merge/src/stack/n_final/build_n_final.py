import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

BEST = Path(__file__).resolve().parents[4] / 'pre_merge/best-solution'
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
sys.path.insert(0, str(BEST / 'src'))
_ART = Path(
    os.environ.get('NASTYA_ART')
    or Path(os.environ.get('ARTIFACTS_ROOT') or Path(__file__).resolve().parents[7]) / 'nastya/package'
)
BEST_DATA = _ART / 'pre_merge/best-solution'
import stacker.final6_components as tp
from stacker.common.constants import scored_feed_mask
from stacker.common.metrics import ndcg_pessimistic_per_feed, zfeed

tp.ROOT = tp.R6 = BEST_DATA / 'inputs/scores'
STORE = BEST_DATA / 'inputs/store'
GAMMA, WD, USE_SEG, INC_E5 = 0.35, 0.5, True, True
REG = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7'}


def load_split(split):
    with np.load(STORE / f'{split}/feeds.npz') as f:
        fid, uid, ts, coff, hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / f'{split}/cand.npz') as c:
        item = c['item']
        tgt = c['tgt'].astype(np.float64) if 'tgt' in c.files else None
    M, H = np.diff(coff).astype(np.int64), np.diff(hoff).astype(np.int64)
    d = dict(
        fid=fid,
        uid=uid,
        ts=ts,
        coff=coff,
        M=M,
        H=H,
        item=item,
        tgt=tgt,
        code=np.repeat(np.arange(len(fid), dtype=np.int64), M),
    )
    d['M_row'], d['H_row'] = np.repeat(M, M), np.repeat(H, M)
    d['u0_row'] = np.repeat((uid == 0).astype(np.float32), M)
    d['seg_f'] = tp._make_segments(M, H, uid)
    d['seg_row'] = np.repeat(d['seg_f'], M)
    d['key'] = pl.DataFrame({'feed_id': np.repeat(fid, M), 'item_id': item}).with_row_index('_r')
    return d


def folds_final(fid, uid):
    key = np.where(uid.astype(np.int64) > 0, uid.astype(np.int64), fid.astype(np.int64))
    assert np.abs(key).max() < (1 << 63) // 2654435761, 'int64 overflow'
    return (np.abs(key * np.int64(2654435761)) % 1000003) % 5


def main():
    t0 = time.time()
    va, te = load_split('val'), load_split('test')
    V = {r: tp._load_split(va['key'], va['code'], va['M_row'], va['seg_row'], s) for r, s in REG.items()}
    T = tp._load_split(te['key'], te['code'], te['M_row'], te['seg_row'], 'test')
    bz = {r: zfeed(va['code'], V[r]['final4']) for r in REG}
    Xv = {
        r: tp._build_clean_X(V[r], va['code'], va['M_row'], va['H_row'], va['u0_row'], include_e5_ns=INC_E5)[0]
        for r in REG
    }
    Xt, names = tp._build_clean_X(T, te['code'], te['M_row'], te['H_row'], te['u0_row'], include_e5_ns=INC_E5)
    fold = folds_final(va['fid'], va['uid'])
    print('fold sizes (feeds):', np.bincount(fold, minlength=5).tolist(), flush=True)

    va_coff, va_tgt, va_seg_f, va_seg_row, va_code = va['coff'], va['tgt'], va['seg_f'], va['seg_row'], va['code']
    has_clk = np.add.reduceat((va_tgt > 0.5).astype(np.int32), va_coff[:-1]) > 0
    seg_t = torch.from_numpy(va_seg_f.astype(np.int64))
    nf, K_PAD, d_in = len(va['fid']), 64, len(names)

    def _pack(reg):
        b_, X = bz[reg], Xv[reg]
        Xp = np.zeros((nf, K_PAD, d_in), dtype=np.float32)
        bp = np.full((nf, K_PAD), -1e4, dtype=np.float32)
        yp = np.zeros((nf, K_PAD), dtype=np.float32)
        mp = np.zeros((nf, K_PAD), dtype=np.float32)
        for i in range(nf):
            a, b = int(va_coff[i]), int(va_coff[i + 1])
            idx = np.arange(a, b) if (b - a) <= K_PAD else (a + np.argpartition(b_[a:b], -K_PAD)[-K_PAD:])
            L = len(idx)
            Xp[i, :L], bp[i, :L], yp[i, :L], mp[i, :L] = X[idx], b_[idx], (va_tgt[idx] > 0.5).astype(np.float32), 1.0
        return torch.from_numpy(Xp), torch.from_numpy(bp), torch.from_numpy(yp), torch.from_numpy(mp)

    packs = [_pack('pub_k4'), _pack('priv_k7')]
    oof = {r: np.zeros(len(va_code), dtype=np.float64) for r in REG}
    models = []
    for fk in range(5):
        torch.manual_seed(82 + fk)
        tr_idx = np.flatnonzero((fold != fk) & has_clk & (va_seg_f != 3))
        va_mask_r = (fold == fk)[va_code]
        model = tp.ResidualGateNet(d_in, use_seg=USE_SEG)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=WD)
        for ep in range(25):
            perm = np.random.default_rng(82 + fk * 100 + ep).permutation(tr_idx)
            for bi in range(0, len(perm), 256):
                fi = perm[bi : bi + 256]
                loss_tot = 0.0
                for Xp, bp, yp, mp in packs:
                    xb, bb, yb, mb = Xp[fi], bp[fi], yp[fi], mp[fi]
                    sb = seg_t[fi].unsqueeze(1).expand(-1, K_PAD)
                    scores = model(xb.reshape(-1, d_in), bb.reshape(-1), sb.reshape(-1)).reshape(len(fi), K_PAD)
                    sm = scores.masked_fill(mb < 0.5, -1e9)
                    logp = F.log_softmax(sm, dim=-1)
                    ys = yb.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    valid = (yb.sum(dim=-1) > 0).float()
                    loss_tot = loss_tot + (-(yb / ys * logp).sum(dim=-1) * valid).sum() / valid.sum().clamp(min=1.0)
                opt.zero_grad()
                loss_tot.backward()
                opt.step()
        model.eval()
        models.append(model)
        with torch.no_grad():
            sr = torch.from_numpy(va_seg_row[va_mask_r].astype(np.int64))
            for r in REG:
                oof[r][va_mask_r] = model.delta(torch.from_numpy(Xv[r][va_mask_r]), sr).numpy().astype(np.float64)
        print(f'  fold {fk} done ({time.time() - t0:.0f}s)', flush=True)

    noncold_v = (va_seg_row != 3).astype(np.float64)
    noncold_t = (te['seg_row'] != 3).astype(np.float64)
    with torch.no_grad():
        delta_t = np.mean(
            [
                m.delta(torch.from_numpy(Xt), torch.from_numpy(te['seg_row'].astype(np.int64)))
                .numpy()
                .astype(np.float64)
                for m in models
            ],
            axis=0,
        )
    bz_t = zfeed(te['code'], T['final4'])
    final_t = bz_t + GAMMA * noncold_t * delta_t
    final_v = {r: bz[r] + GAMMA * noncold_v * oof[r] for r in REG}

    sc = scored_feed_mask(va['fid'], va['uid'], va['ts'])
    nd = {r: float(ndcg_pessimistic_per_feed(va_code, va_tgt, final_v[r])[sc].mean()) for r in REG}
    print('NDCG val scored feeds:', {k: round(v, 6) for k, v in nd.items()}, flush=True)

    np.savez(
        OUT / '_work_final.npz',
        final_v=final_v['fresh'],
        final4_v=V['fresh']['final4'],
        delta_v=oof['fresh'],
        final_t=final_t,
        final4_t=T['final4'],
        delta_t=delta_t,
        fold=fold,
        w_glob=np.stack([m.w_glob.weight.detach().numpy()[0] for m in models]),
        w_seg=np.stack([m.w_seg.weight.detach().numpy() for m in models]),
    )
    json.dump({'ndcg_val_scored': nd, 'features': names}, open(OUT / '_work_final.json', 'w'), indent=1)
    print(f'done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
