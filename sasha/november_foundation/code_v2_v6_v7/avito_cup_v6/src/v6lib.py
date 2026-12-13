"""v6: общая обвязка проб поверх K3 на приборе стака (kek, ./tmp/cup3_stkc_1117). Только чтение кэша."""

import sys, os, numpy as np

sys.path.insert(0, './tmp/cup3_stkc_1117')
from stk_lib import *  # noqa

D = os.path.expanduser(os.environ.get('CUP3_DATA', './cup3/data'))
LD = lambda p, k: np.load(f'{D}/{p}/{k}.npy', mmap_mode='r')
CUR = {'S': 0.56, 'A': 0.16, 'lgb': 0.08, 'U': 0.20, 'm1': 0.1, 'covl': 0.5, 'ho': 0.3, 'VC': 0.6, 'V6': 0.2}


class K3:
    """База K3 на val: весь val (части 'all') и поздняя половина вперёд (части 'fwd50', только поздние ленты)."""

    def __init__(s):
        s.V = V = load('val')
        R = V.raw
        C = np.load('./tmp/cup3_stkc_1117/cache/comp_val.npz')
        s.late = V.inc50.astype(bool)
        s.eps = R['eps']
        s.rule = R['rule']
        Z = {k: zfeed(V, R[k]) for k in ('VC', 'V6')}

        def comp(nm):
            d = {'lgb': C[f'{nm}_lgb'], 'm1': C['m1'], 'covl': C['covl'], 'ho': C['ho']}
            d['A'] = np.mean([C[f'{nm}_A{i}'] for i in range(5)], 0).astype(np.float64)
            d['S'] = np.mean([C[f'{nm}_S{i}'] for i in range(18)], 0).astype(np.float64)
            d['U'] = np.mean([C[f'{nm}_U{i}'] for i in range(2)], 0).astype(np.float64)
            d.update(Z)
            return d

        w = {**CUR, 'm1': 0.1 * 1.75, 'covl': 0.5 * 1.75, 'ho': 0.3 * 1.75}
        s.base_all = sum(v * d for v, d in ((w[k], comp('all')[k]) for k in w))
        s.base_fwd = sum(v * d for v, d in ((w[k], comp('fwd50')[k]) for k in w))
        s.n_all = ndcg(V, s.base_all + s.rule + s.eps)
        s.n_fwd = ndcg(V, s.base_fwd + s.rule + s.eps)
        s.item = R['item_id'].astype(np.int64)
        s.feed = R['feed_id'].astype(np.int64)

    def add(s, x):
        """Δ NDCG от добавки x (по строкам кэша): (весь val: среднее, P, sd), (поздняя вперёд: среднее, P, sd)"""
        V = s.V
        d1 = ndcg(V, s.base_all + x + s.rule + s.eps) - s.n_all
        d2 = (ndcg(V, s.base_fwd + x + s.rule + s.eps) - s.n_fwd)[s.late]
        return boot(d1), boot(d2)

    def show(s, nm, x, betas=(-0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.4)):
        out = []
        for b in betas:
            a, l = s.add(b * x)
            out.append(f'β {b:+.2f}: {a[0] * 1e4:+5.1f}±{a[2] * 1e4:.1f} | {l[0] * 1e4:+5.1f}±{l[2] * 1e4:.1f}')
        print(f'{nm}: ' + '   '.join(out), flush=True)


def zcov(V, x, ok):
    """z внутри ленты по покрытым кандидатам; непокрытым — 0"""
    w = ok.astype(np.float64)
    n = np.maximum(fsum(V, w), 1.0)
    m = (fsum(V, x * w) / n)[V.gi]
    d = (x - m) * w
    sd = np.sqrt(fsum(V, d * d) / np.maximum(n - 1, 1))[V.gi]
    return np.where(ok & (sd > 1e-9), d / (sd + 1e-6), 0.0)
