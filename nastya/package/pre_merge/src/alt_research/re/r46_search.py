import os
import sys, glob, json, time

sys.path.insert(0, 're')
from stackjudge import *
import stackjudge as _sj, wrake_alt

KISH = wrake_alt.install(_sj)
import multiprocessing as mp

OUT = sys.argv[1]
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
EPS = 0.00003
W8 = (-0.1, 0.05, 0.1, 0.2, 0.35)
RS = ('pub', 'priv')
OBJ = {'pub': 0.3, 'priv': 0.7}
t0 = time.time()
log = lambda s: print(f'[{time.time() - t0:7.0f}s] {s}', flush=True)

_P = np.flatnonzero(t > 0)
_pr = np.repeat(np.arange(len(_P)), cnt[code[_P]])
_rr = np.concatenate([np.arange(start[code[p]], start[code[p]] + cnt[code[p]]) for p in _P])
_pp = _P[_pr]
_fp = code[_P]
_slow = ndcg


def ndcg(x):
    a, b = x[_rr], x[_pp]
    ahead = (a > b) | ((a == b) & (tie[_rr] < tie[_pp]))
    place = np.bincount(_pr, ahead, minlength=len(_P))
    return np.bincount(_fp, 1 / np.log2(place + 2), minlength=n) / cs[npos]


_x = B['pub'] + 0.3 * LAY
assert np.allclose(_slow(_x), ndcg(_x), atol=1e-12, equal_nan=True), 'fast ndcg differs'
_x = np.round(_x, 1)
assert np.allclose(_slow(_x), ndcg(_x), atol=1e-12, equal_nan=True), 'fast ndcg differs on ties'
_ts = time.time()
ndcg(_x)
log(f'fast ndcg verified on two inputs (with ties); {time.time() - _ts:.3f}s per call')
j10 = member(H + 'e10_results/x/e5j_e10_s80_{}.parquet')
e11j = member(H + 'e11_results/x/e5j_e11_s82_{}.parquet')
LONG = (Mf[code] > 120).astype(np.float32)
S10 = {rg: B[rg] + 0.3 * LAY + 0.05 * j10[rg] + 0.2 * LONG * e11j[rg] for rg in RG}
N10 = {rg: ndcg(S10[rg]) for rg in RG}


skip = (
    'tmp/',
    '/alt_results/f5t2/',
    '/alt_results/e10j80/',
    '/alt_results/e11j82/',
    'pop6_age/e4_s17',
    '/alt_results/ed1/',
    '/alt_results/edits/',
    'deliveries/cohist1/',
)
main = sorted(
    {
        p[: -len('_val_k7.parquet')]
        for p in glob.glob(H + '*/*/*_val_k7.parquet') + glob.glob(H + '*/*/*/*_val_k7.parquet')
        if not any(s in p for s in skip)
    }
)
local = sorted(
    p[: -len('_val_k7.parquet')] for p in glob.glob('deliveries/*/*_val_k7.parquet') if not any(x in p for x in skip)
)
names, Z = [], []
for p in main + local:
    try:
        z = {rg: zf(col(f'{p}_{SUF[rg]}.parquet')).astype(np.float32) for rg in RS}
    except Exception as ex:
        log(f'skip {p}: {type(ex).__name__}')
        continue
    names.append(p.replace(H, 'H/'))
    Z.append(z)
log(f'library: {len(names)} members; raked weights, Kish n {KISH}')
GATES = {'all': np.ones_like(LONG), 'long': LONG, 'short': 1 - LONG}
moves = [(i, g, w) for i in range(len(names)) for g in GATES for w in W8]

MASKS = [h for hh in halves for h in (hh, ~hh)] + [np.ones(n, bool)]
WM = {rg: np.stack([W[rg] * m for m in MASKS]) for rg in RG}
WM = {rg: WM[rg] / WM[rg].sum(1, keepdims=True) for rg in RG}

CUR, CURN = None, None


def build(combo, Zs=None, rgs=RS):
    Zs = Zs or Z
    return {rg: S10[rg] + sum(w * GATES[g] * Zs[i][rg] for i, g, w in (moves[k] for k in combo)) for rg in rgs}


def eval_move(k):
    i, g, w = moves[k]
    return np.stack([WM[rg] @ (ndcg(CUR[rg] + w * GATES[g] * Z[i][rg]) - CURN[rg]) for rg in RS])


memo = {}


def expand(combo):
    global CUR, CURN
    if combo in memo:
        return memo[combo]
    CUR = build(combo)
    CURN = {rg: ndcg(CUR[rg]) for rg in RS}
    with mp.get_context('fork').Pool(8) as pool:
        r = np.stack(pool.map(eval_move, range(len(moves)), chunksize=16))
    memo[combo] = r
    log(f'expanded {len(combo)}-step combo {[desc(k) for k in combo]} ({len(memo)} expansions)')
    return r


def desc(k):
    i, g, w = moves[k]
    return f'{names[i]}|{g}|{w:+.2f}'


def path(mi):
    combo, trail = (), []
    for _ in range(STEPS):
        r = expand(combo)
        obj = OBJ['pub'] * r[:, 0, mi] + OBJ['priv'] * r[:, 1, mi]
        used = {moves[k][0] for k in combo}
        obj[[k for k in range(len(moves)) if moves[k][0] in used]] = -1
        b = int(np.argmax(obj))
        if obj[b] <= EPS:
            break
        combo += (b,)
        trail.append((desc(b), float(r[b, 0, mi]), float(r[b, 1, mi])))
    return combo, trail


res = {'names': names, 'paths': []}

r0 = expand(())
o0 = OBJ['pub'] * r0[:, 0, 6] + OBJ['priv'] * r0[:, 1, 6]
for k in np.argsort(-o0)[:40]:
    hp = int((r0[k, 0, :6] > 0).sum())
    hq = int((r0[k, 1, :6] > 0).sum())
    log(f'  single {desc(k):70s} pub {r0[k, 0, 6]:+.5f} ({hp}/6) priv {r0[k, 1, 6]:+.5f} ({hq}/6)')
res['single_top'] = [(desc(k), float(r0[k, 0, 6]), float(r0[k, 1, 6])) for k in np.argsort(-o0)[:80]]

fz = {}


def zfresh(i):
    if i not in fz:
        p = names[i].replace('H/', H)
        fz[i] = zf(col(f'{p}_{SUF["fresh"]}.parquet')).astype(np.float32)
    return fz[i]


reads = {rg: [] for rg in RG}
for mi in range(6):
    combo, trail = path(mi)
    rd = MASKS[mi ^ 1]
    sc = build(combo)
    sc['fresh'] = S10['fresh'] + sum(w * GATES[g] * zfresh(i) for i, g, w in (moves[k] for k in combo))
    rr = {rg: float(wm(ndcg(sc[rg]) - N10[rg], rg, rd)) for rg in RG}
    for rg in RG:
        reads[rg].append(rr[rg])
    res['paths'].append({'half': mi, 'trail': trail, 'read': rr})
    log(f'half {mi}: {len(combo)} moves {[t[0] for t in trail]} -> read {rr}')
res['nested'] = {rg: (float(np.mean(reads[rg])), int(sum(x > 0 for x in reads[rg]))) for rg in RG}
log(f'NESTED honest read of the whole procedure: {res["nested"]}')
combo, trail = path(6)
sc = build(combo)
sc['fresh'] = S10['fresh'] + sum(w * GATES[g] * zfresh(i) for i, g, w in (moves[k] for k in combo))
full = {rg: ndcg(sc[rg]) - N10[rg] for rg in RG}
res['full'] = {
    'trail': trail,
    'summary': {
        rg: (wm(full[rg], rg), wse(full[rg], rg), wm(full[rg], rg, dayA), wm(full[rg], rg, ~dayA)) for rg in RG
    },
}
log(f'full-data recipe: {trail}')
log(f'full-data gain (in-sample): {res["full"]["summary"]}')
json.dump(res, open(OUT, 'w'), indent=1)
log('done')
