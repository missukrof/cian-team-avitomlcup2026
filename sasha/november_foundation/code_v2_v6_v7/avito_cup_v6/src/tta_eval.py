"""v6 20.11: варианты применения уже обученной сети cup3 (без переобучения), оценка на val. Веса — runs/<имя>/pre.pt (zs, EMA).
Варианты:
  base      — как predict(): среднее двух проходов со счётчиками половин A и B (должно совпасть с val_zs.npy);
  popsum    — один проход со счётчиками по ВСЕМ людям train: log1p(expm1(A) + expm1(B)) (больше покрытие, масштаб ближе к train);
  ab+sum    — среднее base и popsum;
  sub<p>x<K> — усреднение по K случайным подмножествам кандидатов (каждый кандидат остаётся с вероятностью p; счётчики A/B чередуются);
               сеть видит ленты короче — ближе к длинам train; скор кандидата = среднее по раундам, где он остался.
python tta_eval.py <имя прогона> [варианты через запятую] [часть: val|test]   (из ./cup3, данные и счётчики — из окружения CUP3_DATA, CUP3_POP)"""

import sys, os, json, time, argparse, numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CODE = os.environ.get('TTA_CODE', 'cup3_v6g')
M = __import__(CODE)
from data import Part, load_emb, bucket_batches
from lib import ndcg_feeds, val_split

name = sys.argv[1]
variants = (sys.argv[2] if len(sys.argv) > 2 else 'base,popsum,ab+sum,sub0.7x8,sub0.5x12,sub0.85x8').split(',')
part = sys.argv[3] if len(sys.argv) > 3 else 'val'
RUNS = os.environ.get('TTA_RUNS', os.path.expanduser('./cup3/runs'))
a = argparse.Namespace(**json.load(open(f'{RUNS}/{name}/args.json')))
a.dev = 'cuda'
dd = os.environ.get('TTA_DATA_DEV', 'cpu')
a.data_dev = dd
t0 = time.time()
P = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True)
E = load_emb(dd, in_ram=(dd != 'cpu'))
V = Part(part, dd, 0, None, items=False, pop=a.pop)
model = M.Net(a).to(a.dev)
model.load_state_dict(torch.load(f'{RUNS}/{name}/pre.pt', map_location=a.dev))
model.eval()
P(f'{name}: часть {part}, лент {V.n}, кандидатов {V.nc}, pop {a.pop}, fp16 {getattr(a, "fp16", 0)}, код {CODE}')
has_y = V.c_y is not None
if has_y:
    y = V.y_np()
    off = V.off_np()
    late = val_split(V.ts.cpu().numpy())

    def ev(s):
        nd = ndcg_feeds(s, y, off)
        return f'{nd.mean():.5f} | поздняя {nd[late].mean():.5f} | ранняя {nd[~late].mean():.5f}'


feeds = torch.arange(V.n)
BATCHES = bucket_batches(V, feeds, a.bs, False, tok_budget=a.tok or 120000)


@torch.no_grad()
def run(mode='ab', keep=1.0, rounds=1, seed=0):
    """mode: ab — среднее проходов A и B; sum — счётчики A+B; alt — в каждом раунде A или B по очереди"""
    g = torch.Generator(device=a.dev).manual_seed(seed)
    out = np.zeros(V.nc, np.float64)
    cnt = np.zeros(V.nc, np.float64)
    for r in range(rounds):
        for idx in BATCHES:
            b = M.batch_on(V, E, idx, a)
            b2 = (
                M.batch_on(V, E, idx, a, pop_alt=True)
                if (V.c_pop2 is not None and (mode in ('ab', 'sum') or (mode == 'alt' and r % 2 == 1)))
                else None
            )
            cm0 = b['cm']
            if keep < 1.0:
                km = (torch.rand(cm0.shape, device=a.dev, generator=g) < keep) & cm0
                few = km.sum(1) < 2
                km = torch.where(few[:, None], cm0, km)  # лента, где осталось меньше двух кандидатов, идёт целиком
            else:
                km = cm0
            with M.amp(a):
                if mode == 'sum':
                    b['pop'] = torch.log1p(torch.expm1(b['pop'].float()) + torch.expm1(b2['pop'].float()))
                    b['cm'] = km
                    sc = model(b).float()
                elif mode == 'ab':
                    b['cm'] = km
                    sc = model(b).float()
                    if b2 is not None:
                        b2['cm'] = km
                        sc = 0.5 * (sc + model(b2).float())
                else:  # alt
                    bb = b2 if b2 is not None else b
                    bb['cm'] = km
                    sc = model(bb).float()
            ii = b['cp'][km].cpu().numpy()
            out[ii] += sc[km].double().cpu().numpy()
            cnt[ii] += 1
    return out, cnt


res = {}
for v in variants:
    if v == 'base':
        s, c = run('ab')
        res[v] = s
    elif v == 'popsum':
        s, c = run('sum')
        res[v] = s
    elif v == 'ab+sum':
        if 'base' not in res:
            res['base'] = run('ab')[0]
        if 'popsum' not in res:
            res['popsum'] = run('sum')[0]
        s = 0.5 * (res['base'] + res['popsum'])
        c = np.ones_like(s)
        res[v] = s
    elif v.startswith('sub'):
        p, k = v[3:].split('x')
        s, c = run('alt', float(p), int(k), seed=1)
        if 'base' not in res:
            res['base'] = run('ab')[0]
        miss = c == 0
        s = np.where(miss, res['base'], s / np.maximum(c, 1))
        res[v] = s
        P(f'  {v}: кандидатов без единого раунда {int(miss.sum())}, среднее число раундов {c.mean():.2f}')
    else:
        raise SystemExit(f'неизвестный вариант {v}')
    np.save(f'{RUNS}/{name}/tta_{part}_{v}.npy', res[v].astype(np.float32))
    P(f'{v:12s} ' + (ev(res[v]) if has_y else 'записано'))
if has_y and os.path.exists(f'{RUNS}/{name}/val_zs.npy') and 'base' in res and part == 'val':
    z0 = np.load(f'{RUNS}/{name}/val_zs.npy').astype(np.float64)
    P(
        f'сверка base с val_zs.npy: корр. {np.corrcoef(z0, res["base"])[0, 1]:.6f}, макс. |разность| {np.abs(z0 - res["base"]).max():.4f}; val_zs.npy: {ev(z0)}'
    )
P('TTA_DONE')
