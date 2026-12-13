"""v6: группы похожих товаров — k-средних по косинусу на карте (torch), затем номер группы для каждой строки общей таблицы эмбеддингов.
python clu_kmeans.py <папка выхода> [K=65536] [выборка=4000000] [итераций=12]"""

import sys, os, time, numpy as np, torch

OUT = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 65536
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 4_000_000
IT = int(sys.argv[4]) if len(sys.argv) > 4 else 12
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
P = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)
N = 81557944 + 2516711 + 4710948
dev = 'cuda'
E = np.memmap(os.path.expanduser('./cup3/data/emb_all.i8'), np.int8, 'r', shape=(N, 128))
g = torch.Generator().manual_seed(0)
idx = torch.randperm(N, generator=g)[:NS].sort().values.numpy()
X = torch.nn.functional.normalize(torch.from_numpy(np.ascontiguousarray(E[idx])).to(dev).float(), dim=1)
P('выборка', tuple(X.shape))
C = X[torch.randperm(NS, generator=g)[:K].to(dev)].clone()


def assign(Xc, C, bs=32768):
    out = torch.empty(len(Xc), dtype=torch.int32, device=dev)
    Ch = C.half().T.contiguous()
    for a in range(0, len(Xc), bs):
        out[a : a + bs] = (Xc[a : a + bs].half() @ Ch).argmax(1).int()
    return out


for it in range(IT):
    a = assign(X, C).long()
    S = torch.zeros(K, 128, device=dev).index_add_(0, a, X)
    n = torch.bincount(a, minlength=K)
    empty = n == 0
    S[empty] = X[torch.randint(0, NS, (int(empty.sum()),), device=dev)]
    C = torch.nn.functional.normalize(S, dim=1)
    P(f'итерация {it}: пустых групп {int(empty.sum())}, средний косинус к центру {float((X * C[a]).sum(1).mean()):.4f}')
del X
out = np.empty(N, np.int32)
step = 2_000_000
for s in range(0, N, step):
    Xc = torch.nn.functional.normalize(torch.from_numpy(np.ascontiguousarray(E[s : s + step])).to(dev).float(), dim=1)
    out[s : s + step] = assign(Xc, C).cpu().numpy()
    if (s // step) % 10 == 0:
        P('назначено', s)
np.save(f'{OUT}/assign.npy', out)
np.save(f'{OUT}/centroids.npy', C.cpu().numpy().astype(np.float16))
sz = np.bincount(out, minlength=K)
P(
    'готово: групп',
    K,
    'размер группы: медиана',
    int(np.median(sz)),
    'p10',
    int(np.quantile(sz, 0.1)),
    'p90',
    int(np.quantile(sz, 0.9)),
    'макс',
    int(sz.max()),
)
