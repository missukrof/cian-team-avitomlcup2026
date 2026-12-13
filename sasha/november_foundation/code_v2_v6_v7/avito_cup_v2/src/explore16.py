"""Check 4: is the user history of val/test feeds different in kind from the history of train feeds?
Event type / source mix (first 128 stored events = what the model sees), length, category overlap with the candidates."""

import numpy as np

D = './shm/cup2/data'
np.set_printoptions(linewidth=250, precision=3, suppress=True)


def part(p, lo, hi):
    ho = np.load(f'{D}/{p}/h_off.npy')
    co = np.load(f'{D}/{p}/c_off.npy')
    ht = np.load(f'{D}/{p}/h_type.npy', mmap_mode='r')
    hs = np.load(f'{D}/{p}/h_src.npy', mmap_mode='r')
    hc = np.load(f'{D}/{p}/h_cat.npy', mmap_mode='r')
    he = np.load(f'{D}/{p}/h_emb.npy', mmap_mode='r')
    cc = np.load(f'{D}/{p}/c_cat.npy', mmap_mode='r')
    ce = np.load(f'{D}/{p}/c_emb.npy', mmap_mode='r')
    H = (ho[lo + 1 : hi + 1] - ho[lo:hi]).astype(np.int64)
    a, b = int(ho[lo]), int(ho[hi])
    T = np.asarray(ht[a:b]).astype(np.int64)
    S = np.asarray(hs[a:b]).astype(np.int64)
    idx_in = np.arange(b - a) - np.repeat((ho[lo:hi] - ho[lo]).astype(np.int64), H)
    print(
        f'== {p} feeds {hi - lo}: history length pct 5,25,50,75,95 {np.percentile(H, [5, 25, 50, 75, 95])} mean {H.mean():.1f} share empty {np.mean(H == 0):.3f} share >=128 {np.mean(H >= 128):.3f} max {H.max()}'
    )
    m128 = idx_in < 128
    nt = int(T.max()) + 1
    ns = int(S.max()) + 1
    print('   type mix (first 128):', np.round(np.bincount(T[m128], minlength=nt) / m128.sum(), 4))
    print('   src  mix (first 128):', np.round(np.bincount(S[m128], minlength=ns) / m128.sum(), 4))
    for k in (0, 1, 2, 5, 20, 100):
        mk = idx_in == k
        print(
            f'   stored index {k}: type mix {np.round(np.bincount(T[mk], minlength=nt) / max(mk.sum(), 1), 3)} src mix {np.round(np.bincount(S[mk], minlength=ns) / max(mk.sum(), 1), 3)}'
        )
    print(
        '   h_emb: share without embedding',
        float(np.mean(np.asarray(he[a:b]) < 0)),
        '| row index pct 1,50,99',
        np.percentile(np.asarray(he[a:b]).astype(np.int64), [1, 50, 99]),
        '| c_emb row index pct 1,50,99',
        np.percentile(np.asarray(ce[int(co[lo]) : int(co[hi])]).astype(np.int64), [1, 50, 99]),
    )
    # repeated consecutive events (same item several times in a row), unique items share
    E = np.asarray(he[a:b]).astype(np.int64)
    same = (E[1:] == E[:-1]) & (idx_in[1:] > 0)
    print('   share of events equal to the previous stored one (same item):', float(same.mean()))
    # category of candidates vs category of the most recent history events
    C = np.asarray(hc[a:b])
    C = C.reshape(len(C), -1)[:, 0].astype(np.int64)
    cc_ = np.asarray(cc[int(co[lo]) : int(co[hi])])
    cc_ = cc_.reshape(len(cc_), -1)[:, 0].astype(np.int64)
    M = (co[lo + 1 : hi + 1] - co[lo:hi]).astype(np.int64)
    first_cat = np.full(hi - lo, -1, np.int64)
    st = (ho[lo:hi] - ho[lo]).astype(np.int64)
    has = H > 0
    first_cat[has] = C[st[has]]
    last_cat = np.full(hi - lo, -1, np.int64)
    last_cat[has] = C[st[has] + H[has] - 1]
    fc = np.repeat(first_cat, M)
    lc = np.repeat(last_cat, M)
    print(
        f'   share of candidates in the category of stored event 0: {np.mean(cc_ == fc):.3f} | of the LAST stored event: {np.mean(cc_ == lc):.3f}'
    )


ntr = len(np.load(f'{D}/train/c_off.npy')) - 1
part('train', ntr - 15000, ntr)
part('train', ntr // 2, ntr // 2 + 15000)
nv = len(np.load(f'{D}/val/c_off.npy')) - 1
part('val', 0, nv)
nt = len(np.load(f'{D}/test/c_off.npy')) - 1
part('test', 0, 15000)
