"""v6 24.11 p145 (gpu2, процессор): проверка x2_thin из cup3_v6t.py на настоящих строках X2. Строки train (случайные 2 млн из
train_x2_all_i8) прореживаются при ρ ∈ {1, 0,85, 0,7, 0,55, 0,45}; сравнение с test и val по корзинам tte_h: доля покрытых,
среднее log1p n_fut у покрытых, n_past1d, доля «нет первого показа ≥ 30 мин», b1_lgap у покрытых. Цель — какая ρ даёт test-подобный вход."""

import sys, os, numpy as np, torch

sys.path.insert(0, os.path.expanduser('./cup3/src'))
torch.set_num_threads(8)
from cup3_v6t import x2_thin, XC, X2MU, X2SD

X = './shm/akr_cup3/x2'
rng = np.random.default_rng(0)
tr = np.load(f'{X}/train_x2_all_i8.npy', mmap_mode='r')
ix = np.sort(rng.choice(len(tr), 2_000_000, replace=False))
xt = torch.from_numpy(np.asarray(tr[ix])).float() / 25.0


def lo(nm):
    return torch.from_numpy(np.asarray(np.load(f'{X}/{nm}_x2_i8.npy'))).float() / 25.0


xs = {'test': lo('test'), 'val': lo('val')}
raw = lambda x, c: x[:, XC[c]] * X2SD[XC[c]] + X2MU[XC[c]]
edges = np.quantile(raw(xt, 'tte_h').numpy(), np.linspace(0, 1, 6))


def prof(nm, x):
    t = raw(x, 'tte_h').numpy()
    cov = x[:, XC['covered']].numpy() > 0.5
    nf = raw(x, 'n_fut').numpy()
    npst = raw(x, 'n_past1d').numpy()
    nb1 = x[:, XC['nan_b1_lgap']].numpy() > 0.5
    lg = raw(x, 'b1_lgap').numpy()
    n0 = raw(x, 'n_0_30m').numpy()
    c = x[:, XC['corr']].numpy()
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t <= b)
        cm = m & cov
        out.append(
            f'{np.mean(cov[m]):.3f}/{nf[cm].mean():.2f}/{npst[m].mean():.3f}/{np.mean(nb1[m]):.3f}/{lg[m & ~nb1].mean():.2f}'
        )
    print(
        f'{nm:<14} covered {cov.mean():.3f} corr {c.mean():+.3f} | по корзинам tte (покрыто/ln n_fut покр./n_past1d/нет b1/b1_lgap): '
        + ' '.join(out),
        flush=True,
    )


print('корзины tte_h:', np.round(edges, 1))
for nm, x in xs.items():
    prof(nm, x)
L = 100
for r in (1.0, 0.55, 0.35):
    xb = xt[: len(xt) // L * L].reshape(-1, L, 37)
    cm = torch.ones(xb.shape[:2], dtype=torch.bool)
    g = torch.Generator().manual_seed(1)
    y = torch.cat(
        [
            x2_thin(xb[i : i + 2000], cm[i : i + 2000], torch.full((min(2000, len(xb) - i), 1), r), gen=g)
            for i in range(0, len(xb), 2000)
        ]
    ).reshape(-1, 37)
    prof(f'train ρ {r}', y)
    if r == 1.0:
        d = (y - xt[: len(y)]).abs().max(0).values
        print(
            '   ρ 1: наибольшее изменение по столбцам (должно быть ≈ 0 кроме округления счётчиков):',
            {c: round(float(d[i]), 3) for c, i in XC.items() if float(d[i]) > 0.05},
        )
print('P145_DONE')
