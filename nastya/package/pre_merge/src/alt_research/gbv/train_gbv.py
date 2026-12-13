from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

VARIANTS = {
    'x83': dict(kind='lgb', objective='rank_xendcg', seed=83, inj_k=16),
    'lam': dict(kind='lgb', objective='lambdarank', seed=82, inj_k=16),
    'bin': dict(kind='lgb', objective='binary', seed=82, inj_k=16),
    'mlp': dict(kind='mlp', seed=82, inj_k=0),
    'sub': dict(kind='lgb', objective='rank_xendcg', seed=85, inj_k=0, colsample_bytree=0.4, num_leaves=31),
    'x84': dict(kind='lgb', objective='rank_xendcg', seed=84, inj_k=16),
}
ORDER = ('x83', 'lam', 'bin', 'mlp', 'sub', 'x84')
LGB_BASE = dict(
    learning_rate=0.03,
    num_leaves=63,
    max_depth=8,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.70,
    reg_alpha=5.0,
    reg_lambda=15.0,
    verbose=-1,
)


def log(*a):
    print(f'[gbv {time.strftime("%H:%M:%S")}]', *a, flush=True)


def inject(X: np.ndarray, y: np.ndarray, M: np.ndarray, k_max: int, seed: int):
    if k_max <= 0:
        return X, y, M
    rng = np.random.default_rng(seed)
    neg_pool = np.flatnonzero(y == 0)
    starts = np.r_[0, np.cumsum(M)]
    k = np.minimum(k_max, np.maximum(4, M // 3)).astype(np.int64)
    out = np.empty((len(y) + int(k.sum()), X.shape[1]), np.float32)
    yo = np.zeros(len(out), np.int64)
    p = 0
    for i, m in enumerate(M):
        a, b = starts[i], starts[i + 1]
        out[p : p + m] = X[a:b]
        yo[p : p + m] = y[a:b]
        out[p + m : p + m + k[i]] = X[rng.choice(neg_pool, size=int(k[i]), replace=False)]
        p += m + int(k[i])
    return out, yo, (M + k).astype(np.int64)


def rows_of(starts: np.ndarray, feeds: np.ndarray) -> np.ndarray:
    n = (starts[feeds + 1] - starts[feeds]).astype(np.int64)
    return np.repeat(starts[feeds], n) + (np.arange(int(n.sum())) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n))


def feed_ndcg10(score: np.ndarray, y: np.ndarray, M: np.ndarray) -> float:
    starts = np.r_[0, np.cumsum(M)]
    disc = 1.0 / np.log2(np.arange(2, 12))
    tot, n = 0.0, 0
    for i in range(len(M)):
        a, b = starts[i], starts[i + 1]
        yy = y[a:b]
        k = int(yy.sum())
        if k == 0:
            continue
        o = np.argsort(-score[a:b], kind='stable')[:10]
        tot += float((yy[o] * disc[: len(o)]).sum() / disc[: min(k, 10)].sum())
        n += 1
    return tot / max(n, 1)


def fit_lgb(spec: dict, D: dict, fk: int, n_jobs: int, n_estimators: int, es: int):
    import lightgbm as lgb

    Xf, yf, Mf = D['fit']
    tr_m = D['fold0'] if fk == 1 else ~D['fold0']
    f_idx = np.flatnonzero(tr_m)
    va_idx = np.flatnonzero(~tr_m)[:40000]
    r_idx = rows_of(np.r_[0, np.cumsum(Mf)], f_idx)
    va_r = rows_of(np.r_[0, np.cumsum(D['M_tr'])], va_idx)
    params = dict(
        LGB_BASE,
        objective=spec['objective'],
        metric='ndcg',
        ndcg_eval_at=[10],
        num_threads=n_jobs,
        seed=spec['seed'] + fk,
        **{k: v for k, v in spec.items() if k in ('colsample_bytree', 'num_leaves')},
    )
    dtr = lgb.Dataset(Xf[r_idx], label=yf[r_idx], group=Mf[f_idx].tolist(), free_raw_data=True)
    dva = lgb.Dataset(D['X_tr'][va_r], label=D['y_tr'][va_r], group=D['M_tr'][va_idx].tolist(), reference=dtr)
    bst = lgb.train(
        params, dtr, num_boost_round=n_estimators, valid_sets=[dva], callbacks=[lgb.early_stopping(es, verbose=False)]
    )
    bi = int(bst.best_iteration or n_estimators)
    return (lambda X: bst.predict(X, num_iteration=bi)), bi


def fit_mlp(spec: dict, D: dict, fk: int, epochs: int, device: str):
    import torch
    import torch.nn as nn

    torch.manual_seed(spec['seed'] + fk)
    dev = torch.device(device)
    X, y, M = D['X_tr'], D['y_tr'], D['M_tr']
    tr_m = D['fold0'] if fk == 1 else ~D['fold0']
    f_idx = np.flatnonzero(tr_m)
    va_idx = np.flatnonzero(~tr_m)[:40000]
    starts = np.r_[0, np.cumsum(M)]
    samp = rows_of(starts, f_idx[:: max(1, len(f_idx) // 20000)])
    mu, sd = X[samp].mean(0), X[samp].std(0) + 1e-3
    norm = lambda a: torch.from_numpy(np.clip((a - mu) / sd, -8, 8).astype(np.float32))
    d = X.shape[1]
    net = nn.Sequential(
        nn.Linear(d, 512),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(512, 512),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(512, 512),
        nn.GELU(),
        nn.Linear(512, 1),
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    bs = 512
    n_steps = epochs * (len(f_idx) // bs + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=n_steps)
    va_r = rows_of(starts, va_idx)
    Xva, yva, Mva = norm(X[va_r]).to(dev), y[va_r], M[va_idx]

    @torch.no_grad()
    def predict(A: np.ndarray) -> np.ndarray:
        net.eval()
        out = np.empty(len(A), np.float32)
        for i in range(0, len(A), 1_000_000):
            out[i : i + 1_000_000] = net(norm(A[i : i + 1_000_000]).to(dev)).squeeze(-1).float().cpu().numpy()
        return out

    rng = np.random.default_rng(spec['seed'] * 7 + fk)
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(f_idx)
        for i in range(0, len(perm), bs):
            fb = np.sort(perm[i : i + bs])
            r = rows_of(starts, fb)
            m = (starts[fb + 1] - starts[fb]).astype(np.int64)
            code = torch.from_numpy(np.repeat(np.arange(len(fb)), m)).to(dev)
            s = net(norm(X[r]).to(dev)).squeeze(-1).float()
            yy = torch.from_numpy(y[r].astype(np.float32)).to(dev)
            mx = torch.full((len(fb),), -1e9, device=dev).scatter_reduce(0, code, s.detach(), 'amax')
            lse = torch.log(torch.zeros(len(fb), device=dev).index_add_(0, code, torch.exp(s - mx[code]))) + mx
            npos = torch.zeros(len(fb), device=dev).index_add_(0, code, yy).clamp_min(1)
            loss = (-(yy * (s - lse[code]) / npos[code]).sum()) / len(fb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            v = feed_ndcg10(net(Xva).squeeze(-1).float().cpu().numpy(), yva, Mva)
        log(f'mlp fold {fk} epoch {ep + 1}/{epochs}: hold ndcg@10 {v:.5f}')
        if v > best + 1e-5:
            best, bad, best_state = v, 0, {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 2:
                break
    net.load_state_dict(best_state)
    return predict, round(best, 5)


def load_matrices(store: Path, smoke: bool) -> dict:
    """the training / val / test matrices of train_gbdt_300k, built by its own functions"""
    from ln import data as LN_D
    from recipes_0400.common.constants import CUT_DAYS
    from recipes_0400.r1_unified_fusion.agepop_12d import CausalAgePopTable
    from recipes_0400.r1_unified_fusion.train_r1 import _user_oof_mask
    from recipes_0400.v2_0406.module_d_graph_svd import build_graph_features_for_store
    from recipes_0400.v2_0406.train_gbdt_300k import _extract_feed_slice_features as feats

    tr_tags = LN_D.train_tags()
    build_graph_features_for_store(store, tr_tags)
    log('graph features ready')
    pop = CausalAgePopTable(store, tr_tags)
    X_l, y_l, M_l, fid_l, uid_l = [], [], [], [], []
    for tg in tr_tags[:2] if smoke else tr_tags:
        st = store / tg
        dom = np.load(st / 'dom_e11.npy')
        hold = np.load(st / 'hold_e11.npy').astype(bool)
        with np.load(st / 'cand.npz') as c:
            tgt_all = c['tgt']
        with np.load(st / 'feeds.npz') as f:
            coff = f['c_off']
        sel = (dom > 0.5) & (~hold) & (np.add.reduceat(tgt_all, coff[:-1]) > 0)
        if not sel.any():
            continue
        Xt, yt, Mt, fidt, uidt, _ = feats(
            store, tg, sel, pop, CUT_DAYS['fresh'], x2_name='xcand_x2ext_e0.npy', moda_name='modA_v2_e0.npy'
        )
        X_l.append(Xt)
        y_l.append(yt)
        M_l.append(Mt)
        fid_l.append(fidt)
        uid_l.append(uidt)
    D = dict(
        X_tr=np.vstack(X_l),
        y_tr=(np.concatenate(y_l) > 0.5).astype(np.int64),
        M_tr=np.concatenate(M_l).astype(np.int64),
    )
    fid_tr, uid_tr = np.concatenate(fid_l), np.concatenate(uid_l)
    D['fold0'] = _user_oof_mask(uid_tr, fid_tr, 0)
    log(
        f'randomized train feeds {len(D["M_tr"])}, rows {len(D["y_tr"])}, columns {D["X_tr"].shape[1]}, clicks {int(D["y_tr"].sum())}'
    )
    X_vf, y_vf, M_vf, fid_vf, uid_vf, item_vf = feats(store, 'val', None, pop, CUT_DAYS['fresh'])
    X_vk4 = feats(
        store, 'val', None, pop, CUT_DAYS['k4'], x2_name='xcand_x2ext_k4.npy', graph_name='graph_svd8_k4.npy'
    )[0]
    X_vk7 = feats(
        store, 'val', None, pop, CUT_DAYS['k7'], x2_name='xcand_x2ext_k7.npy', graph_name='graph_svd8_k7.npy'
    )[0]
    X_te, _, M_te, fid_te, _, item_te = feats(store, 'test', None, pop, CUT_DAYS['fresh'])
    with np.load(store / 'val/feeds.npz') as f:
        va_ts = f['ts']
    D.update(
        X_val=dict(val=X_vf, val_k4=X_vk4, val_k7=X_vk7),
        y_val=y_vf,
        M_val=M_vf,
        fid_val=fid_vf,
        uid_val=uid_vf,
        item_val=item_vf,
        ts_val=va_ts,
        X_te=X_te,
        M_te=M_te,
        fid_te=fid_te,
        item_te=item_te,
    )
    return D


def run_variant(name: str, spec: dict, D: dict, out_dir: Path, prefix: str, a) -> dict:
    import polars as pl
    from recipes_0400.common.constants import scored_feed_mask
    from recipes_0400.common.metrics import break_ties_fp32, ndcg_pessimistic_per_feed

    tag = f'{prefix}_{name}'
    res_path = out_dir / f'result_{tag}.json'
    if res_path.exists():
        log(f'{tag}: done earlier, skipped')
        return json.loads(res_path.read_text())
    t0 = time.time()
    D['fit'] = inject(D['X_tr'], D['y_tr'], D['M_tr'], spec.get('inj_k', 0), spec['seed'])
    log(f'{tag}: {spec}; fit rows {len(D["fit"][1])}')
    preds = {k: np.zeros(len(D['y_val']), np.float64) for k in D['X_val']}
    p_te = np.zeros(len(D['X_te']), np.float64)
    info = []
    for fk in (0, 1):
        if spec['kind'] == 'lgb':
            predict, bi = fit_lgb(spec, D, fk, a.jobs, a.trees, a.es)
        else:
            predict, bi = fit_mlp(spec, D, fk, a.mlp_epochs, a.device)
        info.append(bi)
        log(f'{tag}: fold {fk} best {bi} ({time.time() - t0:.0f}s)')
        for k, X in D['X_val'].items():
            preds[k] += 0.5 * np.asarray(predict(X), np.float64)
        p_te += 0.5 * np.asarray(predict(D['X_te']), np.float64)
    D.pop('fit')
    sc = scored_feed_mask(D['fid_val'], D['uid_val'], D['ts_val'])
    code = np.repeat(np.arange(len(D['fid_val']), dtype=np.int64), D['M_val'])
    fids = np.repeat(D['fid_val'], D['M_val'])
    metrics = {}
    for k, pr in preds.items():
        assert np.isfinite(pr).all(), f'{tag}: non-finite {k} scores'
        clean = break_ties_fp32(fids, D['item_val'], pr)
        pl.DataFrame({'feed_id': fids, 'item_id': D['item_val'], 'score': clean}).write_parquet(
            out_dir / f'{tag}_{k}.parquet'
        )
        metrics[k] = round(float(ndcg_pessimistic_per_feed(code, D['y_val'], clean)[sc].mean()), 6)
    assert np.isfinite(p_te).all(), f'{tag}: non-finite test scores'
    fids_t = np.repeat(D['fid_te'], D['M_te'])
    pl.DataFrame(
        {'feed_id': fids_t, 'item_id': D['item_te'], 'score': break_ties_fp32(fids_t, D['item_te'], p_te)}
    ).write_parquet(out_dir / f'{tag}_test.parquet')
    res = dict(tag=tag, spec=spec, best=info, metrics=metrics, elapsed_sec=round(time.time() - t0, 1))
    tmp = res_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, res_path)
    log(f'{tag}: {metrics} (gbdt_300k_s82: val 0.354747 / k4 0.353552 / k7 0.353458)')
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--prefix', default='gbv')
    ap.add_argument('--variants', default=','.join(ORDER))
    ap.add_argument('--trees', type=int, default=1500)
    ap.add_argument('--es', type=int, default=50)
    ap.add_argument('--mlp-epochs', type=int, default=8)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--jobs', type=int, default=max(1, min(32, os.cpu_count() or 8)))
    ap.add_argument(
        '--smoke',
        action='store_true',
        help='two train stores, 30 trees, 1 MLP epoch, prefix gbvsmoke: checks every path in minutes',
    )
    a = ap.parse_args(argv)
    if a.smoke:
        a.trees, a.es, a.mlp_epochs, a.prefix = 30, 30, 1, 'gbvsmoke'
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    D = load_matrices(Path(a.store), a.smoke)
    for name in a.variants.split(','):
        run_variant(name, VARIANTS[name], D, out, a.prefix, a)
    log('GBV DONE')


if __name__ == '__main__':
    main()
