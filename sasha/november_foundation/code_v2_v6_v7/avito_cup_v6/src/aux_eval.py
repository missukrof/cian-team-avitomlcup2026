"""v6: голова «порядок прода» обученной сети на val/test и её связь с кликом (H100, карта).
Сохраняет <run>/{val,test}_aux.npy; печатает NDCG головы порядка (+/−), корреляцию с головой клика в ленте, смеси zs + λ·z(aux).
python aux_eval.py <каталог прогона> [код: cup3|cup3_v6]"""

import sys, os, json, argparse, importlib, numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = sys.argv[1]
cup3 = importlib.import_module(sys.argv[2] if len(sys.argv) > 2 else 'cup3')
from data import Part
from lib import val_split, ndcg_feeds

a = argparse.Namespace(**json.load(open(f'{R}/args.json')))
a.mem_frac = 0
ck = f'{R}/pre.pt' if os.path.exists(f'{R}/pre.pt') else f'{R}/pre_tmp.pt'
model = cup3.Net(a).to(a.dev)
model.load_state_dict(torch.load(ck, map_location=a.dev))
print('веса', ck, flush=True)
h1, h2 = model.head, model.head2


def zn(s, off, ln):
    mu = np.add.reduceat(s, off) / ln
    d = s - np.repeat(mu, ln)
    return d / np.repeat(np.maximum(np.sqrt(np.add.reduceat(d * d, off) / ln), 1e-6), ln)


for part in ('val', 'test'):
    P = Part(part, a.dev, items=False, pop=a.pop)
    E = cup3.compact_emb([P], a.dev)
    model.head = h2
    s2 = cup3.predict(model, P, E, a)
    np.save(f'{R}/{part}_aux.npy', s2)
    if part == 'val':
        model.head = h1
        s1 = cup3.predict(model, P, E, a)
        y, off = P.y_np(), P.off_np()
        late = val_split(P.ts.cpu().numpy())
        ln = P.c_len_np.astype(np.int64)
        o = off[:-1]
        z1, z2 = zn(s1.astype(np.float64), o, ln), zn(s2.astype(np.float64), o, ln)
        nd = lambda s: ndcg_feeds(s, y, off)
        cor = (np.add.reduceat(z1 * z2, o) / ln).mean()
        rnd = nd(np.zeros(len(y))).mean()
        print(
            f'val: голова клика {nd(s1).mean():.4f}; голова порядка +{nd(s2).mean():.4f} / −{nd(-s2).mean():.4f}; случайно {rnd:.4f}; корр. в ленте {cor:+.3f}',
            flush=True,
        )
        q = np.clip((z2 * 2 + 5).astype(int), 0, 9)
        print(
            '   CTR по корзинам z головы порядка (низ → верх прода):',
            ' '.join(f'{y[q == j].mean():.4f}' for j in range(10) if (q == j).sum() > 500),
            flush=True,
        )
        base = nd(z1)
        for lam in (-0.6, -0.4, -0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.3):
            d = nd(z1 + lam * z2) - base
            print(
                f'   zs + {lam:+.2f}·z(порядок): {d.mean() * 1e4:+6.1f} ± {d.std() / np.sqrt(len(d)) * 1e4:.1f}   поздняя {d[late].mean() * 1e4:+6.1f}  ранняя {d[~late].mean() * 1e4:+6.1f}',
                flush=True,
            )
    del P, E
print('AUX_DONE')
