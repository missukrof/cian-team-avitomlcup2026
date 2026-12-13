import glob, json, sys, time
import numpy as np, polars as pl

T0 = time.time()
log = lambda *a: print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)
A_NAMES = ['t_n', 't_has', 't_f1m', 't_f2m', 't_f3m', 't_f1d', 't_f2d', 't_f3d']
B_NAMES = ['t_nb', 't_na']
C_NAMES = ['icf_l', 'icf_e', 'icf_nl', 'icf_ne']


def load(data, part):
    cols = ['feed_id', 'user_id', 'timestamp', 'item_id', 'f1', 'f2', 'f3', 'history__item_id']
    d = pl.concat(
        [pl.read_parquet(f, columns=cols) for f in sorted(glob.glob(f'{data}/{part}/impressions/*.parquet'))]
    ).sort('feed_id')
    M = d['item_id'].list.len().to_numpy().astype(np.int64)
    e = d.select('item_id', 'f1', 'f2', 'f3').explode('item_id', 'f1', 'f2', 'f3')
    feed = dict(
        feed_id=d['feed_id'].to_numpy().astype(np.int64),
        user_id=d['user_id'].to_numpy().astype(np.int64),
        ts=d['timestamp'].to_numpy().astype(np.int64),
        M=M,
    )
    h = d.select(pl.col('history__item_id').list.len().alias('H'))['H'].to_numpy().astype(np.int64)
    hist = (
        d.select('history__item_id')
        .filter(pl.col('history__item_id').list.len() > 0)
        .explode('history__item_id')['history__item_id']
        .to_numpy()
        .astype(np.int64)
    )
    rows = dict(
        code=np.repeat(np.arange(len(M)), M),
        item=e['item_id'].to_numpy().astype(np.int64),
        f=np.stack([e[c].to_numpy().astype(np.float64) for c in ('f1', 'f2', 'f3')], 1),
    )
    return feed, rows, h, hist


def f_signals(feed, rows, keep_feed):
    """groups A and B; aggregates run over the rows of the kept feeds, a row never counts itself"""
    code, item, f = rows['code'], rows['item'], rows['f']
    ui, inv = np.unique(item, return_inverse=True)
    kr = keep_feed[code]
    n = np.bincount(inv[kr], minlength=len(ui)).astype(np.float64)
    S = np.stack([np.bincount(inv[kr], f[kr, j], minlength=len(ui)) for j in range(3)], 1)
    own = kr.astype(np.float64)
    n_oth = n[inv] - own
    mean = np.where(n_oth[:, None] > 0, (S[inv] - f * own[:, None]) / np.maximum(n_oth, 1)[:, None], 0.0)
    has = (n_oth > 0).astype(np.float64)
    ts = feed['ts'][code]
    key = inv.astype(np.int64) * (1 << 32) + ts
    ks = np.sort(key[kr])
    grp_lo = np.searchsorted(ks, inv.astype(np.int64) * (1 << 32), 'left')
    grp_hi = np.searchsorted(ks, (inv.astype(np.int64) + 1) * (1 << 32), 'left')
    nb = np.searchsorted(ks, key, 'left') - grp_lo
    na = grp_hi - np.searchsorted(ks, key, 'right')
    out = {'t_n': np.log1p(n_oth), 't_has': has, 't_nb': np.log1p(nb), 't_na': np.log1p(na)}
    for j in range(3):
        out[f't_f{j + 1}m'] = mean[:, j]
        out[f't_f{j + 1}d'] = (f[:, j] - mean[:, j]) * has
    return out


def icf_signals(feed, rows, H, hist, keep_user, chunk=200_000):
    nf = len(feed['feed_id'])
    code, item = rows['code'], rows['item']
    uid = np.where(feed['user_id'] == 0, -1 - np.arange(nf), feed['user_id'])
    h_off = np.r_[0, np.cumsum(H)]
    h_feed = np.repeat(np.arange(nf), H)

    o = np.lexsort((feed['ts'], uid))
    last = np.zeros(nf, bool)
    last[o[np.r_[uid[o][1:] != uid[o][:-1], True]]] = True
    isB = last & keep_user & (H > 0)
    ui, hinv = np.unique(hist, return_inverse=True)
    NI = len(ui)
    bm = isB[h_feed]
    kU = np.unique(h_feed[bm].astype(np.int64) * NI + hinv[bm])
    df = np.bincount(kU % NI, minlength=NI).astype(np.float64)
    idf = 1.0 / np.log(1.0 + np.maximum(df, 1.0))

    oi = np.argsort(kU % NI, kind='stable')
    it_s, b_s = (kU % NI)[oi], (kU // NI)[oi]
    lo_i = np.searchsorted(it_s, np.arange(NI), 'left')
    hi_i = np.searchsorted(it_s, np.arange(NI), 'right')

    ci = np.searchsorted(ui, item)
    cov = (ci < NI) & (ui[np.minimum(ci, NI - 1)] == item)
    r = np.flatnonzero(cov)
    cnt = (hi_i - lo_i)[ci[r]]
    r, cnt = r[cnt > 0], cnt[cnt > 0]
    pr = np.repeat(r, cnt)
    pb = b_s[np.repeat(lo_i[ci[r]], cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.r_[0, np.cumsum(cnt)[:-1]], cnt))]
    pa = code[pr]
    ok = uid[pb] != uid[pa]
    pr, pb, pa = pr[ok], pb[ok], pa[ok]

    pk, pinv = np.unique(pa.astype(np.int64) * nf + pb, return_inverse=True)
    ua, ub = pk // nf, pk % nf
    w = np.zeros(len(pk))

    kA = np.unique(h_feed.astype(np.int64) * NI + hinv)
    a_feed, a_item = kA // NI, kA % NI
    a_lo = np.searchsorted(a_feed, np.arange(nf), 'left')
    a_n = np.searchsorted(a_feed, np.arange(nf), 'right') - a_lo
    for s in range(0, len(pk), chunk):
        A, Bf = ua[s : s + chunk], ub[s : s + chunk]
        m = a_n[A]
        if m.sum() == 0:
            continue
        j = np.repeat(a_lo[A], m) + (np.arange(int(m.sum())) - np.repeat(np.r_[0, np.cumsum(m)[:-1]], m))
        it = a_item[j]
        q = np.repeat(Bf, m) * NI + it
        pos = np.searchsorted(kU, q)
        hit = (pos < len(kU)) & (kU[np.minimum(pos, len(kU) - 1)] == q)
        w[s : s + len(A)] = np.bincount(np.repeat(np.arange(len(A)), m), hit * idf[it], minlength=len(A))
    late = feed['ts'][pb] > feed['ts'][pa]
    nrow = len(code)
    pw = w[pinv]
    out = {
        'icf_l': np.log1p(np.bincount(pr, pw * late, minlength=nrow)),
        'icf_e': np.log1p(np.bincount(pr, pw * ~late, minlength=nrow)),
        'icf_nl': np.log1p(np.bincount(pr, late, minlength=nrow)),
        'icf_ne': np.log1p(np.bincount(pr, ~late, minlength=nrow)),
    }
    return out


def signals(data, part, thin=1.0, seed=0):
    feed, rows, H, hist = load(data, part)
    keep = np.random.default_rng(seed).random(len(feed['feed_id'])) < thin
    s = f_signals(feed, rows, keep)
    s.update(icf_signals(feed, rows, H, hist, keep))
    return feed, rows, s


def main():
    import torch

    sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
    import bjudge

    data, bundle, out = sys.argv[1:4]
    J = bjudge.Judge(bundle)
    log('judge ready; alt10 ' + ' '.join(f'{rg} {J.wm(J.N10[rg], rg):.5f}' for rg in bjudge.RG))
    feed, rows, sig = signals(data, 'val')
    log('val signals built')
    key = pl.DataFrame({'feed_id': feed['feed_id'][rows['code']], 'item_id': rows['item']}).with_columns(
        pl.Series('_s', np.arange(len(rows['item'])))
    )
    j = J.K.join(key, on=['feed_id', 'item_id'], how='left').sort('_r')
    assert j['_s'].null_count() == 0
    perm = j['_s'].to_numpy()
    X = {k: v[perm] for k, v in sig.items()}
    code, t, n = J.code, J.t, J.n
    res = {'auc': {}, 'cover': {}, 'fidelity': {}, 'groups': {}}

    rng = np.random.default_rng(1)

    def auc(s):
        o = np.lexsort((rng.random(len(s)), s, code))
        gs, tt = code[o], t[o]
        st = np.r_[0, np.flatnonzero(gs[1:] != gs[:-1]) + 1]
        c = np.diff(np.r_[st, len(gs)])
        cn = np.cumsum(1 - tt)
        nb = cn - np.repeat(cn[st] - (1 - tt)[st], c)
        npos = np.bincount(gs, tt, minlength=n)
        nneg = np.bincount(gs, minlength=n) - npos
        return float((tt * nb).sum() / (npos * nneg).sum())

    for k, v in X.items():
        res['auc'][k] = auc(v)
        res['cover'][k] = float((v != 0).mean())
        log(f'  {k:8s} pair AUC {res["auc"][k]:.4f}  non-zero rows {res["cover"][k]:.4f}')

    uid = (
        pl.DataFrame({'feed_id': J.fid})
        .join(
            pl.DataFrame(
                {
                    'feed_id': feed['feed_id'],
                    'u': np.where(feed['user_id'] == 0, -1 - np.arange(len(feed['feed_id'])), feed['user_id']),
                }
            ),
            on='feed_id',
            how='left',
        )['u']
        .to_numpy()
    )
    uu = np.unique(uid)
    fold = dict(zip(uu.tolist(), np.random.default_rng(2029).integers(0, 5, len(uu)).tolist()))
    fold = np.array([fold[u] for u in uid.tolist()])
    has = np.bincount(code, t, minlength=n) > 0
    base = torch.from_numpy(J.S10['fresh']).float()
    ct = torch.from_numpy(code)
    tt = torch.from_numpy(t).float()

    def oof_layer(names):
        Xs = np.stack([X[k] for k in names], 1)
        L = np.zeros(len(code))
        Wm = []
        for f in range(5):
            trm = torch.from_numpy(((fold != f) & has)[code])
            hom = (fold == f)[code]
            xt = torch.from_numpy(Xs).float()
            mu, sd = xt[trm].mean(0), xt[trm].std(0) + 1e-6
            xz = (xt - mu) / sd
            w = torch.zeros(len(names), requires_grad=True)
            a = torch.ones(1, requires_grad=True)
            opt = torch.optim.Adam([w, a], lr=0.03)
            g = ct[trm]
            gu, gi = torch.unique(g, return_inverse=True)
            G = len(gu)
            y = tt[trm]
            xb, bb = xz[trm], base[trm]
            npos = torch.zeros(G).index_add_(0, gi, y)
            for _ in range(250):
                s = a * bb + xb @ w
                mx = torch.zeros(G).index_reduce_(0, gi, s.detach(), 'amax', include_self=False)
                lse = torch.log(torch.zeros(G).index_add_(0, gi, torch.exp(s - mx[gi]))) + mx
                loss = -(torch.zeros(G).index_add_(0, gi, y * s) / npos - lse).mean() + 1e-3 * (w**2).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            lay = ((xz @ w.detach()) / a.detach().clamp_min(0.1)).numpy()
            L[hom] = lay[hom]
            Wm.append(w.detach().numpy() / float(a.detach()))
        return L, np.mean(Wm, 0)

    for gname, names in (
        ('A_fagg', A_NAMES),
        ('B_time', B_NAMES),
        ('C_icf', C_NAMES),
        ('ALL', A_NAMES + B_NAMES + C_NAMES),
    ):
        L, wmean = oof_layer(names)
        d = J.gain(L)
        res['groups'][gname] = {
            'w': dict(zip(names, map(float, wmean))),
            **{
                rg: (J.wm(d[rg], rg), J.wse(d[rg], rg), sum(J.wm(d[rg], rg, h) > 0 for h in J.SIDES))
                for rg in bjudge.RG
            },
        }
        log(f'OOF layer {gname:7s}: {J.fmt(d)}')
        log('     weights (per alt10 unit): ' + ' '.join(f'{k} {v:+.3f}' for k, v in zip(names, wmean)))

    nv = len(feed['feed_id'])
    st = lambda s: {k: (float(v.mean()), float((v != 0).mean())) for k, v in s.items()}
    res['fidelity']['val'] = st(sig)
    ft, _, s_full = signals(data, 'test')
    res['fidelity']['test_full'] = st(s_full)
    _, _, s_thin = signals(data, 'test', thin=nv / len(ft['feed_id']), seed=5)
    res['fidelity']['test_thin'] = st(s_thin)
    for k in A_NAMES + B_NAMES + C_NAMES:
        log(
            f'  fidelity {k:8s} mean / non-zero: '
            + ' | '.join(
                f'{p} {res["fidelity"][p][k][0]:.4f} / {res["fidelity"][p][k][1]:.4f}'
                for p in ('val', 'test_full', 'test_thin')
            )
        )
    json.dump(res, open(out, 'w'), indent=1)
    log('done')


if __name__ == '__main__':
    main()
