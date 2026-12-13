"""Признаки совместной встречаемости для кандидатов train на GPU (то же, что pop.py cv, но поиском на карте).
python pop_gpu.py train   -> ./data/pop14/train_cv.npy (float16, log1p, те же 8 признаков и масштабы)
Лента половины X берёт таблицу половины 1-X. На карте одновременно лежит одна таблица (~9,3 ГБ)."""

import sys, os, time, numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import load
from pop import half, D, SH, HN, SCALE

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
part = sys.argv[1] if len(sys.argv) > 1 else 'train'
BUD = int(os.environ.get('BUD', '6000000'))  # бюджет пар (кандидат × событие истории) на батч
t0 = time.time()
d = load(part, ['c_item', 'h_item', 'c_len', 'h_len', 'user_id'])
cl = torch.from_numpy(np.asarray(d['c_len']).astype(np.int64))
hl = torch.from_numpy(np.asarray(d['h_len']).astype(np.int64))
co = torch.from_numpy(np.asarray(d['c_off'][:-1]))
ho = torch.from_numpy(np.asarray(d['h_off'][:-1]))
ci = torch.from_numpy(np.ascontiguousarray(d['c_item'])).to(dev)
hi = torch.from_numpy(np.ascontiguousarray(d['h_item'])).to(dev)
hf = torch.from_numpy(half(np.asarray(d['user_id'])))
nc = int(d['c_off'][-1])
out = np.lib.format.open_memmap(f'{D}/{part}_cv.npy', 'w+', np.float16, (nc, 8))
sc = torch.tensor(SCALE, device=dev, dtype=torch.float32)
print('данные на карте', round(time.time() - t0), flush=True)


def look(tab, cnt, q):
    i = torch.searchsorted(tab, q).clamp(max=len(tab) - 1)
    return torch.where(tab[i] == q, cnt[i], torch.zeros((), dtype=cnt.dtype, device=dev))


for X in (0, 1):
    T = HN[1 - X]
    keys = torch.from_numpy(np.load(f'{D}/keys{T}.npy')).to(dev)
    kc = torch.from_numpy(np.load(f'{D}/kcnt{T}.npy')).to(dev)
    hit = torch.from_numpy(np.load(f'{D}/hitem{T}.npy')).to(dev)
    hc = torch.from_numpy(np.load(f'{D}/hcnt{T}.npy')).to(dev)
    feeds = torch.nonzero(hf == X).squeeze(1)
    feeds = feeds[torch.argsort(cl[feeds] * 1000 + hl[feeds])]
    print('половина', HN[X], 'лент', len(feeds), 'таблица', T, len(keys), round(time.time() - t0), flush=True)
    j = 0
    nb = 0
    while j < len(feeds):
        k = min(j + 4096, len(feeds))
        while k - j > 1 and (k - j) * int(cl[feeds[k - 1]]) * max(1, int(hl[feeds[j:k]].max())) > BUD:
            k = j + max(1, (k - j) // 2)
        idx = feeds[j:k]
        j = k
        nb += 1
        M = int(cl[idx].max())
        H = max(1, int(hl[idx].max()))
        cm = torch.arange(M)[None] < cl[idx][:, None]
        hm = torch.arange(H)[None] < hl[idx][:, None]
        cp = torch.where(cm, co[idx][:, None] + torch.arange(M)[None], 0).to(dev)
        hp = torch.where(hm, ho[idx][:, None] + torch.arange(H)[None], 0).to(dev)
        cmg, hmg = cm.to(dev), hm.to(dev)
        c = ci[cp].long()
        h = hi[hp].long() * hmg
        key = torch.minimum(c[:, :, None], h[:, None, :]) * SH + torch.maximum(c[:, :, None], h[:, None, :])
        cmx = look(keys, kc, key.reshape(-1)).reshape(key.shape).float() * (h[:, None, :] > 0)
        ncnt = look(hit, hc, c.reshape(-1)).reshape(c.shape).float()
        nh = look(hit, hc, h.reshape(-1)).reshape(h.shape).float()
        lift = cmx / torch.sqrt((ncnt[:, :, None] + 1.0) * (nh[:, None, :] + 1.0))
        pos = torch.arange(H, device=dev).float()
        f = torch.stack(
            [
                cmx.sum(-1),
                lift.sum(-1),
                (lift * torch.exp(-pos / 20.0)).sum(-1),
                lift.max(-1).values,
                (cmx > 0).sum(-1).float(),
                lift[..., :10].sum(-1),
                cmx.max(-1).values,
                (lift * torch.exp(-pos / 5.0)).sum(-1),
            ],
            -1,
        )
        f = torch.log1p(f * sc)
        out[cp[cmg].cpu().numpy()] = f[cmg].half().cpu().numpy()
        if nb % 500 == 0:
            print(f'  {HN[X]} батч {nb} лент {j}/{len(feeds)} {time.time() - t0:.0f}s', flush=True)
    del keys, kc, hit, hc
    (torch.cuda.empty_cache() if torch.cuda.is_available() else None)
out.flush()
print(
    part,
    'cv готово; доля кандидатов со связью',
    round(float((np.asarray(out[:3000000, 4]) > 0).mean()), 3),
    round(time.time() - t0),
    flush=True,
)
