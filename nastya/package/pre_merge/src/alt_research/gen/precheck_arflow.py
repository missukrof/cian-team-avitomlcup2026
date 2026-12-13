import sys, time, glob, json, math
import numpy as np, polars as pl, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / 'analysis/cache'
NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 80000
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 25
L = 256
rng = np.random.default_rng(0)
t00 = time.time()
HC = ['history__item_id__embedding_idx', 'history__category_id', 'history__event_type', 'history__event_source']


def pad_hist(v):
    n = v.height
    H = v[HC[0]].list.len().to_numpy().astype(np.int64)
    rows = np.repeat(np.arange(n), H)
    off = np.r_[0, np.cumsum(H)[:-1]]
    k = np.arange(H.sum()) - off[rows]
    col = H[rows] - 1 - k
    out = []
    for c, dt, fill in zip(HC, [np.int32, np.int8, np.int8, np.int8], [-1, 0, 0, 0]):
        a = np.full((n, L), fill, dt)
        a[rows, col] = v[c].explode().drop_nulls().to_numpy()
        out.append(a)
    return out, H


def cands(v):
    M = v['item_id__embedding_idx'].list.len().to_numpy().astype(np.int64)
    return v['item_id__embedding_idx'].explode().to_numpy().astype(np.int64), M


parts = {}
files = sorted(glob.glob(str(ROOT / 'data/train/impressions/*.parquet')))[::16]
tr = pl.concat([pl.read_parquet(f, columns=['feed_id'] + HC + ['item_id__embedding_idx']) for f in files]).sample(
    NTR, seed=0
)
(h, hc, ht, hs), H = pad_hist(tr)
ce, M = cands(tr)
uniq, inv = np.unique(np.r_[h[h >= 0], ce[ce >= 0]], return_inverse=True)
Etr = np.empty((len(uniq), 128), np.int8)
CH = 2_000_000
with open(ROOT / 'data/train/item_embeddings/data.memmap', 'rb') as fh:
    for s0 in range(0, int(uniq.max()) + 1, CH):
        buf = np.frombuffer(fh.read(CH * 128), dtype=np.int8).reshape(-1, 128)
        a, b = np.searchsorted(uniq, [s0, s0 + CH])
        if b > a:
            Etr[a:b] = buf[uniq[a:b] - s0]
E = [Etr]
print(f'train subset: {NTR} feeds, {len(uniq)} unique items gathered [{time.time() - t00:.0f}s]', flush=True)
loc = np.full(h.shape, -1, np.int64)
loc[h >= 0] = inv[: (h >= 0).sum()]
cl = np.full(len(ce), -1, np.int64)
cl[ce >= 0] = inv[(h >= 0).sum() :]
parts['train'] = dict(h=loc, hc=hc, ht=ht, hs=hs, H=H, c=cl, M=M, dom=0)
off = len(uniq)
for p in ['val', 'test']:
    v = pl.read_parquet(
        str(ROOT / f'data/{p}/impressions/*.parquet'), columns=['feed_id'] + HC + ['item_id__embedding_idx']
    ).sort('feed_id')
    (h, hc, ht, hs), H = pad_hist(v)
    ce, M = cands(v)
    Ep = np.fromfile(ROOT / f'data/{p}/item_embeddings/data.memmap', dtype=np.int8).reshape(-1, 128)
    E.append(Ep)
    parts[p] = dict(
        h=np.where(h >= 0, h + off, -1),
        hc=hc,
        ht=ht,
        hs=hs,
        H=H,
        c=np.where(ce >= 0, ce + off, -1),
        M=M,
        dom=1,
        feed_id=v['feed_id'].to_numpy(),
    )
    off += len(Ep)
E = torch.from_numpy(np.concatenate(E))
print('embedding rows', E.shape, f'[{time.time() - t00:.0f}s]', flush=True)
keys = ['h', 'hc', 'ht', 'hs', 'H']
A = {k: np.concatenate([parts[p][k] for p in parts]) for k in keys}
A['dom'] = np.concatenate([np.full(len(parts[p]['H']), parts[p]['dom']) for p in parts])
A['c'] = np.concatenate([parts[p]['c'] for p in parts])
A['M'] = np.concatenate([parts[p]['M'] for p in parts])
A['coff'] = np.r_[0, np.cumsum(A['M'])[:-1]]
N = len(A['H'])
dev = torch.device('mps')
SC = math.sqrt(128) / 256


def emb(ix):
    x = E[ix.clamp(min=0)].float() * SC
    return x * (ix >= 0).unsqueeze(-1)


class Block(nn.Module):
    def __init__(s, d, nh):
        super().__init__()
        s.n1 = nn.LayerNorm(d)
        s.n2 = nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d)
        s.o = nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        s.nh = nh

    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.nh, D // s.nh).permute(2, 0, 3, 1, 4)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + s.ff(s.n2(x))


class Net(nn.Module):
    def __init__(s, d=192, nl=4, nh=4, w=768):
        super().__init__()
        s.inp = nn.Linear(128, d)
        s.noemb = nn.Parameter(torch.zeros(d))
        s.cat = nn.Embedding(64, d)
        s.typ = nn.Embedding(16, d)
        s.src = nn.Embedding(32, d)
        s.pos = nn.Embedding(L + 1, d)
        s.bos = nn.Parameter(torch.zeros(d))
        s.blocks = nn.ModuleList([Block(d, nh) for _ in range(nl)])
        s.nf = nn.LayerNorm(d)
        s.mt = nn.Embedding(16, d)
        s.ms = nn.Embedding(32, d)
        s.mexp = nn.Embedding(2, d)
        s.tproj = nn.Linear(64, w)
        s.xin = nn.Linear(128, w)
        s.cin = nn.Linear(d, w)
        s.res = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w)) for _ in range(3)]
        )
        s.out = nn.Linear(w, 128)

    def states(s, x, has, cat, typ, src):
        tok = (
            torch.where(has.unsqueeze(-1), s.inp(x), s.noemb.expand(x.shape[0], x.shape[1], -1))
            + s.cat(cat)
            + s.typ(typ)
            + s.src(src)
        )
        z = torch.cat([s.bos.expand(x.shape[0], 1, -1), tok], 1) + s.pos.weight[None]
        for b in s.blocks:
            z = b(z)
        return s.nf(z)

    def vel(s, xt, t, cond):
        fr = torch.exp(torch.arange(32, device=xt.device) * (-math.log(1000.0) / 31))
        te = torch.cat([torch.sin(t[..., None] * 1000 * fr), torch.cos(t[..., None] * 1000 * fr)], -1)
        hh = s.xin(xt) + s.tproj(te) + s.cin(cond)
        for r in s.res:
            hh = hh + r(hh)
        return s.out(F.silu(hh))


net = Net().to(dev)
print('params', sum(p.numel() for p in net.parameters()) / 1e6, 'M', flush=True)
B, NC = 96, 32
steps_planned = int(3 * N / B)
opt = torch.optim.AdamW(net.parameters(), lr=6e-4, weight_decay=0.01, betas=(0.9, 0.98))


def batch(ix):
    hi = torch.from_numpy(A['h'][ix])
    x = emb(hi).to(dev)
    has = (hi >= 0).to(dev)
    cat, typ, src = (torch.from_numpy(A[k][ix].astype(np.int64)).to(dev) for k in ('hc', 'ht', 'hs'))
    Hh = torch.from_numpy(A['H'][ix]).to(dev)
    return x, has, cat, typ, src, Hh


def fm(x0, cond):
    t = torch.rand(x0.shape[:-1], device=dev)
    e = torch.randn_like(x0)
    xt = t[..., None] * x0 + (1 - t[..., None]) * e
    return ((net.vel(xt, t, cond) - (x0 - e)) ** 2).mean(-1)


t0 = time.time()
step = 0
perm = rng.permutation(N)
ema = [None, None]
while True:
    if step * B % N + B > N:
        perm = rng.permutation(N)
    ix = np.sort(perm[step * B % N : step * B % N + B])
    x, has, cat, typ, src, Hh = batch(ix)
    lr = 6e-4 * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1, step / steps_planned)))
    for g in opt.param_groups:
        g['lr'] = lr
    z = net.states(x, has, cat, typ, src)
    valid = has & (torch.arange(L, device=dev)[None] < Hh[:, None])
    lh = (fm(x, z[:, :L] + net.mt(typ) + net.ms(src)) * valid).sum() / valid.sum()
    ci = np.stack([A['c'][A['coff'][i] + rng.integers(0, A['M'][i], NC)] for i in ix])
    ci = torch.from_numpy(ci)
    xc = emb(ci).to(dev)
    hasc = (ci >= 0).to(dev)
    zf = z[torch.arange(len(ix), device=dev), Hh]
    dom = torch.from_numpy(A['dom'][ix]).to(dev)
    le = (fm(xc, (zf + net.mexp(dom))[:, None].expand(-1, NC, -1)) * hasc).sum() / hasc.sum()
    loss = lh + le
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    step += 1
    for j, vv in enumerate((lh.item(), le.item())):
        ema[j] = vv if ema[j] is None else 0.98 * ema[j] + 0.02 * vv
    if step % 100 == 0:
        print(
            f'step {step}/{steps_planned} hist {ema[0]:.4f} exp {ema[1]:.4f} lr {lr:.2e} {(time.time() - t0) / step:.3f}s/step',
            flush=True,
        )
    if step >= steps_planned or time.time() - t0 > MINUTES * 60:
        break
print(f'trained {step} steps in {(time.time() - t0) / 60:.1f} min', flush=True)

net.eval()
pv = parts['val']
nv = len(pv['H'])
base = NTR
TG = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]
NE = 2
gen = torch.Generator(device='cpu').manual_seed(1)
EPS = torch.randn(NE, 128, generator=gen).to(dev)
modes = ['click11', 'exp_rand', 'exp_train', 'deep20']
out = {m: [] for m in modes}
cosm = {m: [] for m in modes[:2]}
coff = A['coff'][base : base + nv]
Mv = pv['M']
with torch.no_grad():
    for s0 in range(0, nv, 64):
        ix = np.arange(base + s0, min(base + s0 + 64, base + nv))
        x, has, cat, typ, src, Hh = batch(ix)
        zf = net.states(x, has, cat, typ, src)[torch.arange(len(ix), device=dev), Hh]
        cidx = np.concatenate([A['c'][A['coff'][i] : A['coff'][i] + A['M'][i]] for i in ix])
        rep = torch.from_numpy(np.repeat(np.arange(len(ix)), A['M'][ix])).to(dev)
        x0 = emb(torch.from_numpy(cidx)).to(dev)
        one = torch.ones(1, dtype=torch.long, device=dev)
        conds = {
            'click11': zf + net.mt(one) + net.ms(one),
            'exp_rand': zf + net.mexp(one),
            'exp_train': zf + net.mexp(one * 0),
            'deep20': zf + net.mt(one * 2) + net.ms(one * 0),
        }
        for m in modes:
            cd = conds[m][rep]
            cols = []
            for tv in TG:
                acc = 0
                for e in EPS:
                    xt = tv * x0 + (1 - tv) * e
                    acc = acc + ((net.vel(xt, torch.full((len(x0),), tv, device=dev), cd) - (x0 - e)) ** 2).mean(-1)
                cols.append(acc / NE)
            out[m].append(torch.stack(cols, 1).cpu().numpy().astype(np.float16))
            if m in cosm:
                mu = sum(net.vel(e.expand_as(x0), torch.zeros(len(x0), device=dev), cd) + e for e in EPS) / NE
                cosm[m].append(F.cosine_similarity(mu, x0, dim=-1).cpu().numpy().astype(np.float16))
np.savez(
    C / 'gen_val_scores.npz',
    feed_id=np.repeat(pv['feed_id'], Mv),
    tgrid=np.array(TG),
    **{'L_' + m: np.concatenate(out[m]) for m in modes},
    **{'cos_' + m: np.concatenate(cosm[m]) for m in cosm},
)
print('saved', f'[{time.time() - t00:.0f}s total]')
