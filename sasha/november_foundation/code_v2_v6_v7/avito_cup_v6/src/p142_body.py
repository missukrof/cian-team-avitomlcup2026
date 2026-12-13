RS2 = 'v6k_x2_cat5ld4ssl_pd045_drop00_h_s104 v6k_x2_cat5ld4ssl_pd045_drop00_h_s105'.split()
frs2 = fam(RS2)
early = ~late
# v6 24.11 p142 (тело к голове p115_next.py, строки 1–41): почти одинаковые объявления в одной ленте val — кликают ли обычно одно из пары
# и выгодно ли опускать «второго» (кандидата, у которого в ленте есть более высокий по стаку почти-двойник). Двойник — косинус эмбеддингов товара > τ.
# Поправка s − β · 1[есть двойник выше] и s − β · log1p(число двойников выше); ΔNDCG к F1: весь val | ранняя | поздняя; выбор β на одной половине → другая.
# { sed -n '1,41p' p115_next.py; cat p142_body.py; } > p142_dups.py && python p142_dups.py 0.8 2.5 <K16>
w0 = np.array([PB[k] for k in KEYS])
GF1 = 0.1 * f6 + 0.2 * frs2 + 0.7 * fk16
add0 = PB['lam'] * fu10 + PB['wg'] * GF1
sA = MA @ w0 + add0
sF = MF @ w0 + add0
A0 = ndcg(V, sA + rule + eps)
F0 = ndcg(V, sF + rule + eps)
P(f'-- p142: состав F1 на val: {A0.mean():.5f} | ранняя {A0[early].mean():.5f} | поздняя {F0[late].mean():.5f}')
sz = np.asarray(V.sizes).astype(np.int64)
nF = len(sz)
off = np.concatenate([[0], np.cumsum(sz)])
n = int(off[-1])
yv = np.load(os.path.expanduser('./cup3/data/val/c_y.npy')).astype(np.float64)[ix]
assert abs(yv.sum() - float(np.asarray(V.nclk).sum())) < 0.5
eidx = np.load(os.path.expanduser('./cup3/data/val/c_eidx.npy')).astype(np.int64)[ix]
EM = np.memmap(os.path.expanduser('./cup3/data/emb_all.i8'), np.int8, 'r', shape=(81557944 + 2516711 + 4710948, 128))
TAU = (0.9, 0.95, 0.98, 0.995)
ndA = {t: np.zeros(n) for t in TAU}
ndF = {t: np.zeros(n) for t in TAU}
nall = {t: np.zeros(n) for t in TAU}
pr = {t: [0, 0, 0] for t in TAU}  # пары: с кликом хотя бы у одного, у обоих, всего
for i in range(nF):
    a, b = off[i], off[i + 1]
    X = EM[eidx[a:b]].astype(np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
    C = X @ X.T
    np.fill_diagonal(C, -1.0)
    y_ = yv[a:b] > 0
    hA = sA[a:b][None, :] > sA[a:b][:, None]
    hF = sF[a:b][None, :] > sF[a:b][:, None]  # [i, j]: j выше i
    for t in TAU:
        M = C > t
        ndA[t][a:b] = (M & hA).sum(1)
        ndF[t][a:b] = (M & hF).sum(1)
        nall[t][a:b] = M.sum(1)
        iu = np.triu(M, 1)
        yy = y_[:, None] | y_[None, :]
        bb = y_[:, None] & y_[None, :]
        pr[t][0] += int((iu & yy).sum())
        pr[t][1] += int((iu & bb).sum())
        pr[t][2] += int(iu.sum())
P(f'CTR всего {yv.mean():.4f}')
for t in TAU:
    m = nall[t] > 0
    P(
        f'τ {t}: строк с двойником {m.mean():.4f}, CTR у них {yv[m].mean():.4f}; пар {pr[t][2]}, с кликом {pr[t][0]}, у обоих {pr[t][1]} (доля {pr[t][1] / max(pr[t][0], 1):.3f}); '
        f'CTR «второго» (есть двойник выше по стаку) {yv[ndA[t] > 0].mean():.4f} против «первого» {yv[m & (ndA[t] == 0)].mean():.4f}'
    )
m3 = lambda d: '{0:+5.1f}±{1:3.1f}'.format(d.mean() * 1e4, d.std(ddof=1) / np.sqrt(len(d)) * 1e4)
BET = (0.25, 0.5, 1.0, 2.0, 4.0)
for t in TAU:
    for kind in ('ind', 'log'):
        hA_ = (ndA[t] > 0).astype(np.float64) if kind == 'ind' else np.log1p(ndA[t])
        hF_ = (ndF[t] > 0).astype(np.float64) if kind == 'ind' else np.log1p(ndF[t])
        res = {}
        P(f'-- τ {t}, {kind}: β | ΔNDCG ×1e-4 весь | ранняя | поздняя')
        for bt in BET:
            a = ndcg(V, sA - bt * hA_ + rule + eps) - A0
            f = ndcg(V, sF - bt * hF_ + rule + eps) - F0
            res[bt] = (a, f)
            P(f'    {bt:4.2f}: {m3(a)} | {m3(a[early])} | {m3(f[late])}')
        be = max(BET, key=lambda x: res[x][0][early].mean())
        bl = max(BET, key=lambda x: res[x][1][late].mean())
        d = np.concatenate([res[be][1][late], res[bl][0][early]])
        P(
            f'    выбор на ранней ({be}) → поздняя {res[be][1][late].mean() * 1e4:+.1f}; на поздней ({bl}) → ранняя {res[bl][0][early].mean() * 1e4:+.1f}; вместе {d.mean() * 1e4:+.1f} ± {d.std(ddof=1) / np.sqrt(len(d)) * 1e4:.1f}'
        )
P('P142_DONE')
