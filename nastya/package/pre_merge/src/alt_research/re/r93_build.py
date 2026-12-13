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
from recipes_0400.common.metrics import break_ties_fp32, verify_submission_frame, zfeed
from recipes_0400.v2_0406.build_final6_trust_region import R6, STORE, _audit_6h, _load_col, _make_segments
from recipes_0400.v3_0410.build_final7_record import _build_X_v7, _load_split_v7
from r86_member_value import extra_path

torch.set_num_threads(8)
REG = {'fresh': 'val', 'pub_k4': 'val_k4', 'priv_k7': 'val_k7', 'x2off_k7': 'val_k7_x2off'}
TREGS = ('pub_k4', 'priv_k7', 'x2off_k7')
K = 64


def frame(part):
    with np.load(STORE / f'{part}/feeds.npz') as f:
        fid, uid, ts, coff, hoff = f['feed_id'], f['user_id'], f['ts'], f['c_off'], f['h_off']
    with np.load(STORE / f'{part}/cand.npz') as c:
        item = c['item']
        tgt = c['tgt'].astype(np.float64) if 'tgt' in c.files else None
    M = np.diff(coff).astype(np.int64)
    H = np.diff(hoff).astype(np.int64)
    code = np.repeat(np.arange(len(fid), dtype=np.int64), M)
    seg_f = _make_segments(M, H, uid)
    key = pl.DataFrame({'feed_id': np.repeat(fid, M), 'item_id': item}).with_row_index('_r')
    return dict(
        fid=fid,
        uid=uid,
        ts=ts,
        coff=coff,
        M=M,
        H=H,
        code=code,
        item=item,
        tgt=tgt,
        seg_f=seg_f,
        seg_row=np.repeat(seg_f, M),
        M_row=np.repeat(M, M),
        H_row=np.repeat(H, M),
        u0_row=np.repeat((uid == 0).astype(np.float32), M),
        key=key,
    )


def features(P, suf, extras, paired=False):
    d = _load_split_v7(P['key'], P['code'], P['M_row'], P['seg_row'], suf)
    X, names = _build_X_v7(
        d, P['code'], P['M_row'], P['H_row'], P['u0_row'], add_xdec83=True, add_gbdt=True, include_e5_ns=True
    )
    zf4 = zfeed(P['code'], d['final4'])
    cols = [X]
    for name, stem in extras.items():
        p = ROOT / f'{stem}_test.parquet' if suf == 'test' else extra_path(stem, suf)
        z = zfeed(P['code'], np.nan_to_num(_load_col(p, P['key'])))
        cols.append(np.column_stack([z, z - zf4]).astype(np.float32))
    if paired:
        cut = 'test' if suf == 'test' else 'val_k7'
        diffs = []
        for tag in ('joint_v2_s84', 'xdec_v2_s83', 'joint_v2_s82'):
            directory = R6 / f'run_{tag}' / 'out'
            diff = np.zeros(len(zf4))
            if suf != 'val_k7_x2off':
                on = zfeed(P['code'], _load_col(directory / f'{tag}_{cut}.parquet', P['key']))
                off = zfeed(P['code'], _load_col(directory / f'{tag}_{cut}_x2off.parquet', P['key']))
                diff = np.clip(on - off, -2, 2)
            diffs.append(diff)
        mean = np.mean(diffs, axis=0)
        cols.append(np.column_stack([*diffs, np.abs(mean), mean * zf4]).astype(np.float32))
    return np.concatenate(cols, 1), d['final4']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--extra', action='append', default=[])
    ap.add_argument('--gamma', type=float, default=0.5)
    ap.add_argument('--paired', action='store_true', help='Include age-matched X2 ON/OFF contrasts')
    ap.add_argument('--seeds', default='82,182,282,382,482')
    ap.add_argument('--bag', action='store_true', help='average the stacker without extras and the one with extras')
    ap.add_argument('--early-only', action='store_true')
    args = ap.parse_args()
    if args.early_only and args.gamma < 0:
        ap.error('early-only requires frozen gamma')
    extras = dict(e.split('=', 1) for e in args.extra)
    seeds = tuple(int(s) for s in args.seeds.split(','))
    t0 = time.time()
    V = frame('val')
    T = None if args.early_only else frame('test')
    uid, fid, coff, tgt = V['uid'], V['fid'], V['coff'], V['tgt']
    nf = len(fid)
    u_hash = (np.abs(uid.astype(np.int64)) * np.int64(2654435761) + fid.astype(np.int64) * (uid == 0)) % 5
    has_clk = np.add.reduceat((tgt > 0.5).astype(np.int32), coff[:-1]) > 0

    if args.early_only:
        from recipes_0400.v3_0410.forecast_final67 import moscow_day

        day = moscow_day(V['ts'])
        early = day < day.min() + 2
        tgt = np.where(early[V['code']], tgt, 0)
        has_clk &= early

    def fit(ex):
        X, base = {}, {}
        for r, suf in REG.items():
            X[r], base[r] = features(V, suf, ex, args.paired)
        bz = {r: zfeed(V['code'], base[r]) for r in REG}
        d_in = X['fresh'].shape[1]
        packs = []
        for r in TREGS:
            Xp = np.zeros((nf, K, d_in), np.float32)
            bp = np.full((nf, K), -1e4, np.float32)
            yp = np.zeros((nf, K), np.float32)
            mp = np.zeros((nf, K), np.float32)
            for i in range(nf):
                a, e = int(coff[i]), int(coff[i + 1])
                idx = np.arange(a, e) if (e - a) <= K else (a + np.argpartition(bz[r][a:e], -K)[-K:])
                L = len(idx)
                Xp[i, :L], bp[i, :L], yp[i, :L], mp[i, :L] = X[r][idx], bz[r][idx], (tgt[idx] > 0.5), 1.0
            packs.append([torch.from_numpy(t) for t in (Xp, bp, yp, mp)])
        oof = {r: np.zeros(len(V['code'])) for r in REG}
        models = []
        for fk in range(5):
            tr_idx = np.flatnonzero((u_hash != fk) & has_clk & (V['seg_f'] != 3))
            vm = (u_hash == fk)[V['code']]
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
                            s_ = bb + w(xb.reshape(-1, d_in)).reshape(len(fi), K)
                            logp = F.log_softmax(s_.masked_fill(mb < 0.5, -1e9), dim=-1)
                            ys = yb.sum(-1, keepdim=True).clamp(min=1.0)
                            valid = (yb.sum(-1) > 0).float()
                            loss = loss + (-(yb / ys * logp).sum(-1) * valid).sum() / valid.sum().clamp(min=1.0)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                models.append(w)
                with torch.no_grad():
                    for r in REG:
                        oof[r][vm] += w(torch.from_numpy(X[r][vm])).squeeze(-1).numpy() / len(seeds)
            print(f'  {list(ex) or "E"} fold {fk} {time.time() - t0:.0f}s', flush=True)
        if args.early_only:
            return oof, 0, base, None
        Xt, bt = features(T, 'test', ex, args.paired)
        with torch.no_grad():
            dt = np.mean([w(torch.from_numpy(Xt)).squeeze(-1).numpy().astype(np.float64) for w in models], 0)
        return oof, dt, base, bt

    sets = [{}, extras] if args.bag else [extras]
    fits = [fit(ex) for ex in sets]
    base, bt = fits[0][2], fits[0][3]
    bz = {r: zfeed(V['code'], base[r]) for r in REG}
    oof = {r: np.mean([f[0][r] for f in fits], 0) for r in REG}
    dt = np.mean([f[1] for f in fits], 0)
    noncold = (V['seg_row'] != 3).astype(np.float64)
    sc = scored_feed_mask(V['fid'], V['uid'], V['ts'])
    from recipes_0400.common.metrics import ndcg_pessimistic_per_feed

    gamma = args.gamma
    if gamma < 0:
        objs = {}
        for g_ in (0.25, 0.35, 0.5, 0.6, 0.7, 0.85):
            k4 = ndcg_pessimistic_per_feed(V['code'], tgt, bz['pub_k4'] + g_ * noncold * oof['pub_k4'])[sc].mean()
            k7 = ndcg_pessimistic_per_feed(V['code'], tgt, bz['priv_k7'] + g_ * noncold * oof['priv_k7'])[sc].mean()
            objs[g_] = 0.3 * k4 + 0.7 * k7
        gamma = max(objs, key=objs.get)
        print('gamma objective:', {k: round(v, 6) for k, v in objs.items()}, '->', gamma, flush=True)
    cand = {r: bz[r] + gamma * noncold * oof[r] for r in REG}
    np.savez_compressed(
        ROOT / f'submissions/{args.out}_val.npz',
        feed_id=np.repeat(V['fid'], V['M']),
        item_id=V['item'],
        **{r: cand[r].astype(np.float32) for r in REG},
    )
    if args.early_only:
        return
    rep = _audit_6h(args.out, cand, base, V['code'], tgt, sc, V['uid'], V['fid'], V['ts'], V['seg_f'], coff)
    g = rep['regimes']
    print('vs final4:', {r: (round(g[r]['delta'], 6), g[r]['halves_won']) for r in REG}, flush=True)

    final = zfeed(T['code'], bt) + gamma * (T['seg_row'] != 3) * dt
    fids = np.repeat(T['fid'], T['M'])
    clean = break_ties_fp32(fids, T['item'], final)
    sample = pl.read_parquet(R6 / 'sample_submission.parquet').select('feed_id', 'item_id')
    sub = sample.join(
        pl.DataFrame({'feed_id': fids, 'item_id': T['item'], 'score': clean}), on=['feed_id', 'item_id'], how='left'
    )
    assert sub['score'].null_count() == 0
    out = ROOT / f'submissions/{args.out}.parquet'
    sub.write_parquet(out)
    ver = verify_submission_frame(sub, sample)
    f7 = pl.read_parquet(R6 / 'submissions/final7_v3_record_verified.parquet')
    j = sub.join(f7.rename({'score': 'f7'}), on=['feed_id', 'item_id'])
    corr = float(np.corrcoef(j['score'].to_numpy(), j['f7'].to_numpy())[0, 1])
    (ROOT / f'submissions/{args.out}_audit.json').write_text(
        json.dumps(
            {
                'extras': extras,
                'paired': args.paired,
                'bag': args.bag,
                'gamma': gamma,
                'seeds': list(seeds),
                'vs_final4': rep,
                'verify': ver,
                'pearson_vs_final7_test': corr,
            },
            indent=1,
        )
    )
    print(f'saved {out} verify={ver} corr_vs_final7={corr:.5f} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
