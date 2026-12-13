"""Why is the predicted prod order related to clicks positively on train feeds and negatively on val feeds?
Check 1: candidates that are already in the user's history (same embedding row = same item): share, CTR, where in the history
the match is, the event type of the match - train (last feeds) vs val. Numpy only."""

import sys, numpy as np

D = './shm/cup2/data'
R = './shm/cup2/runs'
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 60000


def part(p, lo, hi, aux=None):
    co = np.load(f'{D}/{p}/c_off.npy')
    ho = np.load(f'{D}/{p}/h_off.npy')
    ce = np.load(f'{D}/{p}/c_emb.npy', mmap_mode='r')
    he = np.load(f'{D}/{p}/h_emb.npy', mmap_mode='r')
    ht = np.load(f'{D}/{p}/h_type.npy', mmap_mode='r')
    hs = np.load(f'{D}/{p}/h_src.npy', mmap_mode='r')
    y = np.load(f'{D}/{p}/c_target.npy', mmap_mode='r')
    pos = np.load(f'{D}/{p}/c_pos.npy', mmap_mode='r') if p == 'train' else None
    Y = []
    INH = []
    MI = []
    MT = []
    MS = []
    RP = []
    HL = []
    AZ = []
    NH = []
    for i in range(lo, hi):
        a, b = int(co[i]), int(co[i + 1])
        c = np.asarray(ce[a:b]).astype(np.int64)
        h0, h1 = int(ho[i]), int(ho[i + 1])
        h = np.asarray(he[h0:h1]).astype(np.int64)
        yy = np.asarray(y[a:b]).astype(np.float32)
        mi = np.full(len(c), -1, np.int64)
        mt = np.full(len(c), -1, np.int64)
        ms = np.full(len(c), -1, np.int64)
        if len(h):
            o = np.argsort(h, kind='stable')
            hsort = h[o]
            j = np.searchsorted(hsort, c)
            j2 = np.minimum(j, len(h) - 1)
            hit = (hsort[j2] == c) & (c >= 0)
            mi[hit] = o[j2[hit]]  # first (smallest index) occurrence in the stored history
            mt[hit] = np.asarray(ht[h0:h1])[mi[hit]]
            ms[hit] = np.asarray(hs[h0:h1])[mi[hit]]
        Y.append(yy)
        MI.append(mi)
        MT.append(mt)
        MS.append(ms)
        HL.append(np.full(len(c), len(h)))
        NH.append(len(h))
        if pos is not None:
            pp = np.asarray(pos[a:b]).astype(np.int64)
            rk = pp.argsort(kind='stable').argsort()
            RP.append(rk / max(len(c) - 1, 1))
        if aux is not None:
            z = aux[a:b]
            AZ.append((z - z.mean()) / max(z.std(), 1e-6))
    Y = np.concatenate(Y)
    MI = np.concatenate(MI)
    MT = np.concatenate(MT)
    MS = np.concatenate(MS)
    HL = np.concatenate(HL)
    inh = MI >= 0
    print(
        f'== {p}: feeds {hi - lo} rows {len(Y)} CTR {Y.mean():.4f} | history length mean {np.mean(NH):.1f} median {np.median(NH):.0f} share of empty {np.mean(np.array(NH) == 0):.3f}'
    )
    print(
        f'   candidates already in the history: {inh.mean():.4f} | CTR of them {Y[inh].mean():.4f} vs others {Y[~inh].mean():.4f} | share of clicks that are on in-history items {Y[inh].sum() / Y.sum():.4f}'
    )
    for lo_, hi_ in ((0, 1), (1, 3), (3, 10), (10, 30), (30, 128), (128, 10**6)):
        m = inh & (MI >= lo_) & (MI < hi_)
        if m.sum() > 20:
            extra = f' mean rel. shown position {np.concatenate(RP)[m].mean():.3f}' if RP else ''
            extra += f' mean aux z {np.concatenate(AZ)[m].mean():+.3f}' if AZ else ''
            print(f'     match at history index [{lo_},{hi_}): share {m.mean():.5f} CTR {Y[m].mean():.4f}{extra}')
    for t in np.unique(MT[inh])[:12]:
        m = inh & (MT == t)
        print(f'     matched event type {int(t)}: share {m.mean():.5f} CTR {Y[m].mean():.4f}')
    for s in np.unique(MS[inh])[:12]:
        m = inh & (MS == s)
        print(f'     matched event src {int(s)}: share {m.mean():.5f} CTR {Y[m].mean():.4f}')
    if RP:
        RPc = np.concatenate(RP)
        print(
            f'   in-history items: mean relative shown position {RPc[inh].mean():.3f} (others {RPc[~inh].mean():.3f}); share of them shown first {np.mean(RPc[inh] == 0):.4f}'
        )
    if AZ:
        AZc = np.concatenate(AZ)
        print(
            f'   aux z of in-history items {AZc[inh].mean():+.3f} | of clicked {AZc[Y > 0].mean():+.3f} | of clicked and not in history {AZc[(Y > 0) & ~inh].mean():+.3f}'
        )


n = len(np.load(f'{D}/train/c_off.npy')) - 1
part('train', n - NT, n)
part('train', n // 2, n // 2 + NT // 2)
nv = len(np.load(f'{D}/val/c_off.npy')) - 1
part('val', 0, nv, np.load(f'{R}/M3_joint_lm4cc_e4_aux15/val_aux.npy'))
