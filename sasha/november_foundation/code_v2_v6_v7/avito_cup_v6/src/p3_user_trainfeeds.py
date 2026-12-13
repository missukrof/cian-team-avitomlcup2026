"""v6 p3 (H2): ленты train того же человека как источник знаний для кандидатов val: верх его прошлой выдачи прода, клики и пропуски.
Признаки кандидата val (по лентам, у чьего user_id > 0 есть ленты train): близость к товарам прошлых лент — к верху выдачи, к кликнутым, к пропущенным
(показаны выше последнего клика и не кликнуты), с весом по рангу; доля категории кандидата в прошлых лентах; CTR человека по категории.
Добавкой к K3 (только покрытые ленты; остальным 0).  python p3_user_trainfeeds.py"""

import os, sys, numpy as np, resource

resource.setrlimit(resource.RLIMIT_AS, (50 << 30, 50 << 30))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6lib import *  # noqa

P = lambda *a: print(*a, flush=True)
N_EMB = 81557944 + 2516711 + 4710948
E = np.memmap(f'{D}/emb_all.i8', np.int8, 'r', shape=(N_EMB, 128))
B = K3()
V = B.V
# train
tcl = np.asarray(LD('train', 'c_len')).astype(np.int64)
toff = np.concatenate([[0], np.cumsum(tcl)])
tu = np.asarray(LD('train', 'user_id')).astype(np.int64)
tts = np.asarray(LD('train', 'ts')).astype(np.int64)
tce, tpos, ty, tcat = LD('train', 'c_eidx'), LD('train', 'c_pos'), LD('train', 'c_y'), LD('train', 'c_cat')
ou = np.argsort(tu, kind='stable')
tus = tu[ou]
# val (порядок cup3)
cl = np.asarray(LD('val', 'c_len')).astype(np.int64)
off = np.concatenate([[0], np.cumsum(cl)])
vu = np.asarray(LD('val', 'user_id')).astype(np.int64)
vfeed = np.asarray(LD('val', 'feed_id')).astype(np.int64)
ci = np.asarray(LD('val', 'c_item')).astype(np.int64)
ce = np.asarray(LD('val', 'c_eidx')).astype(np.int64)
vcat = np.asarray(LD('val', 'c_cat')).astype(np.int64)
nrm = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
NAMES = [
    'max_all',
    'max_top10',
    'max_clk',
    'max_skip',
    'clk_minus_skip',
    'wmean_r10',
    'wmean_r30',
    'top3mean_all',
    'cat_share',
    'cat_share_top20',
    'cat_ctr',
    'cnt_close08',
]
F = np.zeros((len(ci), len(NAMES)), np.float32)
cov = np.zeros(len(ci), bool)
nf = 0
ntr = []
for i in range(len(cl)):
    u = vu[i]
    if u <= 0:
        continue
    a, b = np.searchsorted(tus, u), np.searchsorted(tus, u, 'right')
    if a == b:
        continue
    fs = ou[a:b]
    ntr.append(b - a)
    ee, rr, yy, cc, ex = [], [], [], [], []
    for f in fs:
        s, t = toff[f], toff[f + 1]
        p = np.asarray(tpos[s:t]).astype(np.int64)
        r = np.argsort(np.argsort(p))
        y = np.asarray(ty[s:t]).astype(np.int64)
        lc = r[y > 0].max()
        ee.append(np.asarray(tce[s:t]).astype(np.int64))
        rr.append(r)
        yy.append(y)
        cc.append(np.asarray(tcat[s:t]).astype(np.int64))
        ex.append(r < lc)
    ee, rr, yy, cc, ex = map(np.concatenate, (ee, rr, yy, cc, ex))
    g = ee >= 0
    if g.sum() < 3:
        continue
    Et = nrm(np.asarray(E[ee[g]]).astype(np.float32))
    r_, y_, x_ = rr[g], yy[g], ex[g]
    s, t = off[i], off[i + 1]
    okc = ce[s:t] >= 0
    Ev = nrm(np.asarray(E[np.maximum(ce[s:t], 0)]).astype(np.float32))
    S = Ev @ Et.T  # M x m
    S = np.where(S > 0.9995, -1.0, S)  # тот же товар — не в счёт (p4 прошлой сессии)

    def mx(m):
        return S[:, m].max(1) if m.any() else np.zeros(len(S), np.float32)

    f = np.zeros((t - s, len(NAMES)), np.float32)
    f[:, 0] = mx(np.ones(len(r_), bool))
    f[:, 1] = mx(r_ < 10)
    f[:, 2] = mx(y_ > 0)
    f[:, 3] = mx(x_ & (y_ == 0))
    f[:, 4] = f[:, 2] - f[:, 3]
    for k, tau in ((5, 10.0), (6, 30.0)):
        w = np.exp(-r_ / tau)
        f[:, k] = (np.maximum(S, 0) * w).sum(1) / w.sum()
    f[:, 7] = np.sort(S, 1)[:, -3:].mean(1)
    cv = vcat[s:t]
    f[:, 8] = (cv[:, None] == cc[None, :]).mean(1)
    top = rr < 20
    f[:, 9] = (cv[:, None] == cc[None, top]).mean(1) if top.any() else 0
    nc = (cv[:, None] == cc[None, :]).sum(1)
    kc = ((cv[:, None] == cc[None, :]) & (yy[None, :] > 0)).sum(1)
    f[:, 10] = (kc + 0.02 * 5) / (nc + 5)
    f[:, 11] = (S > 0.8).sum(1)
    F[s:t] = f
    cov[s:t] = okc
    nf += 1
P(
    f'лент val с лентами train у того же человека: {nf} из {len(cl)} ({nf / len(cl):.3f}); лент train на такого: среднее {np.mean(ntr):.2f} медиана {np.median(ntr):.0f}'
)
fidv = np.repeat(vfeed, cl)
key = fidv * (1 << 32) + ci
ko = np.argsort(key)
kc_ = B.feed * (1 << 32) + B.item
ix = ko[np.searchsorted(key[ko], kc_)]
assert np.array_equal(key[ix], kc_)
okr = cov[ix]
zb = zfeed(V, B.base_all)
fc = fsum(V, okr.astype(float)) > 0
P(
    f'покрыто строк {okr.mean():.4f}; K3 на покрытых лентах {B.n_all[fc].mean():.5f}, на остальных {B.n_all[~fc].mean():.5f}; CTR покрытых строк {V.y[okr].mean():.4f}'
)
P('формат: β: Δ весь val ×1e-4 ± sd | Δ поздняя вперёд ×1e-4 ± sd (среднее по ВСЕМ лентам; покрыто ~30 %)')
Z = {}
for k, nm in enumerate(NAMES):
    x = F[ix, k].astype(np.float64)
    z = zcov(V, x, okr)
    Z[nm] = z
    cy = float(np.corrcoef(z[okr], V.y[okr])[0, 1])
    cb = float(np.corrcoef(z[okr], zb[okr])[0, 1])
    q = np.quantile(z[okr], [0.1, 0.3, 0.7, 0.9])
    bq = np.digitize(z, q)
    P(
        f'-- {nm}: корр. с кликом {cy:+.4f}, с K3 {cb:+.3f}; CTR по квинтилям z '
        + ' '.join(f'{V.y[okr & (bq == i)].mean():.4f}' for i in range(5))
    )
    B.show(nm, z, betas=(-0.2, -0.1, -0.05, 0.05, 0.1, 0.2))
# остаток после K3: частная связь признака с кликом при фиксированном скоре стака (логит по строкам покрытых лент)
np.savez('./tmp/v6_kek/out/p3_feats.npz', F=F[ix], ok=okr, names=np.array(NAMES))
P('DONE')
