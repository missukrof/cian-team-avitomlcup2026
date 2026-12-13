"""v6 p33: потенциал раздельной маски счётчиков. Состояния кандидата по таблицам pop (показы кол. 0, история кол. 2), половины A и B
считаются отдельно и усредняются с весом 0,5: доля кандидатов, доля кликов, CTR, где стак K3 + 1,6·SSL6 zs ставит клики
(перцентиль места в ленте, 0 — верх) и NDCG лент, где клик в этом состоянии.
python p33_state_ranks.py"""

import numpy as np
import os

src = open('./tmp/v6_kek/src/p8_stack_add.py').read().split('B0 = score(0.0, 1.75)')[0]
exec(src)
R6 = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
D = os.path.expandvars('$SASHA_STORE/avito_cup_v6/pop')
S6 = 'v6_e4pop_ssl_s71 v6_e4pop_ssl_s72 v6_e4pop_sslw1_s71 v6_e4pop_ssl_pd045_s71 v6_pop_ssl_s71 v6_e4pop_ssl_ep6_s71'.split()
add = 1.6 * ldz(','.join(f'{R6}/{n}/val_zs.npy' for n in S6))
k = 1.75 * fstd(V, mixA + add)[nr].mean() / sd0
s = mixA + add + k * corA + rule + eps
rk = ranks(V, s).astype(float)
sz = V.sizes[V.gi].astype(float)
pct = (rk - 1) / np.maximum(sz - 1, 1)
y = V.y
nd = ndcg(V, s)
names = ['ничего', 'только показы', 'только история', 'оба']
st = np.zeros((V.n, 4))
for h in 'AB':
    t = np.load(f'{D}/val_cnt{h}.npy', mmap_mode='r')[ix]
    S = t[:, 0] > 0
    H = t[:, 2] > 0
    for j, m in enumerate([~S & ~H, S & ~H, ~S & H, S & H]):
        st[:, j] += 0.5 * m
print(
    f'кандидатов {V.n}, кликов {int(y.sum())}; NDCG всего val {nd.mean():.5f}; средний перцентиль места клика {pct[y > 0].mean():.3f}',
    flush=True,
)
for j, nm in enumerate(names):
    w = st[:, j]
    wc = w * (y > 0)
    fc = fsum(V, wc)  # «доля клика» ленты в этом состоянии
    one = V.nclk == 1
    m1 = one & (fc > 0.99)
    print(
        f'{nm:15s}: кандидатов {w.mean():.3f}, кликов {wc.sum() / (y > 0).sum():.3f}, CTR {wc.sum() / w.sum():.4f}, '
        f'перцентиль клика {np.sum(pct * wc) / wc.sum():.3f}; лент с одним кликом в этом состоянии {m1.sum()}, их NDCG {nd[m1].mean():.4f}',
        flush=True,
    )
print('DONE')
