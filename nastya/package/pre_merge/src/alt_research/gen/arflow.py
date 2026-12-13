import argparse, time, glob, math, json
import numpy as np, polars as pl, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--data', default=str(Path(__file__).resolve().parents[1] / 'data'))
ap.add_argument('--train-feeds', type=int, default=50000)
ap.add_argument('--file-stride', type=int, default=8)
ap.add_argument('--holdout', type=int, default=2000)
ap.add_argument('--d', type=int, default=192)
ap.add_argument('--layers', type=int, default=4)
ap.add_argument('--heads', type=int, default=4)
ap.add_argument('--width', type=int, default=768)
ap.add_argument('--epochs', type=float, default=3)
ap.add_argument('--batch', type=int, default=96)
ap.add_argument('--lr', type=float, default=6e-4)
ap.add_argument('--max-minutes', type=float, default=0)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--no-score', action='store_true')
ap.add_argument('--load', default='')
ap.add_argument('--ttt-steps', type=int, default=0)
ap.add_argument('--ttt-lr', type=float, default=0.03)
ap.add_argument('--ttt-wd', type=float, default=0.0)
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(a.data)
L = 256
NC = 32
rng = np.random.default_rng(a.seed)
torch.manual_seed(a.seed)
t00 = time.time()
dev = torch.device('cuda' if torch.cuda.is_available() else 'mps')
cuda = dev.type == 'cuda'


def P(*x):
    s = ' '.join(str(v) for v in x)
    print(s, flush=True)
    open(OUT / 'log.txt', 'a').write(s + '\n')


P('args', json.dumps(vars(a)), 'device', dev)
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
        arr = np.full((n, L), fill, dt)
        arr[rows, col] = v[c].explode().drop_nulls().to_numpy()
        out.append(arr)
    return out, H


def cands(v):
    M = v['item_id__embedding_idx'].list.len().to_numpy().astype(np.int64)
    return v['item_id__embedding_idx'].explode().to_numpy().astype(np.int64), M


parts = {}
files = sorted(glob.glob(str(DATA / 'train/impressions/*.parquet')))[:: a.file_stride]
tr = pl.concat([pl.read_parquet(f, columns=['feed_id'] + HC + ['item_id__embedding_idx']) for f in files])
NTR = min(a.train_feeds, tr.height)
tr = tr.sample(NTR, seed=a.seed, shuffle=True)
(h, hc, ht, hs), H = pad_hist(tr)
ce, M = cands(tr)
del tr
uniq, inv = np.unique(np.r_[h[h >= 0], ce[ce >= 0]], return_inverse=True)
Etr = np.empty((len(uniq), 128), np.int8)
CH = 2_000_000
with open(DATA / 'train/item_embeddings/data.memmap', 'rb') as fh:
    for s0 in range(0, int(uniq.max()) + 1, CH):
        buf = np.frombuffer(fh.read(CH * 128), dtype=np.int8).reshape(-1, 128)
        lo, hi = np.searchsorted(uniq, [s0, s0 + CH])
        if hi > lo:
            Etr[lo:hi] = buf[uniq[lo:hi] - s0]
E = [Etr]
P(f'train subset: {NTR} feeds, {len(uniq)} unique items [{time.time() - t00:.0f}s]')
loc = np.full(h.shape, -1, np.int64)
loc[h >= 0] = inv[: (h >= 0).sum()]
cl = np.full(len(ce), -1, np.int64)
cl[ce >= 0] = inv[(h >= 0).sum() :]
parts['train'] = dict(h=loc, hc=hc, ht=ht, hs=hs, H=H, c=cl, M=M, dom=0)
off = len(uniq)
for p in ['val', 'test']:
    v = pl.read_parquet(
        str(DATA / f'{p}/impressions/*.parquet'), columns=['feed_id'] + HC + ['item_id__embedding_idx']
    ).sort('feed_id')
    (h, hc, ht, hs), H = pad_hist(v)
    ce, M = cands(v)
    Ep = np.fromfile(DATA / f'{p}/item_embeddings/data.memmap', dtype=np.int8).reshape(-1, 128)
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
E = E.to(dev) if cuda else E
P('embedding rows', tuple(E.shape), f'[{time.time() - t00:.0f}s]')
A = {k: np.concatenate([parts[p][k] for p in parts]) for k in ['h', 'hc', 'ht', 'hs', 'H']}
A['dom'] = np.concatenate([np.full(len(parts[p]['H']), parts[p]['dom']) for p in parts])
A['c'] = np.concatenate([parts[p]['c'] for p in parts])
A['M'] = np.concatenate([parts[p]['M'] for p in parts])
A['coff'] = np.r_[0, np.cumsum(A['M'])[:-1]]
N = len(A['H'])
SC = math.sqrt(128) / 256
HOLD = np.arange(NTR - a.holdout, NTR)
TRAIN = np.r_[np.arange(0, NTR - a.holdout), np.arange(NTR, N)]


def emb(ix):
    ix = torch.from_numpy(ix)
    ix = ix.to(dev) if cuda else ix
    x = E[ix.clamp(min=0)].float() * SC
    return (x * (ix >= 0).unsqueeze(-1)).to(dev), (ix >= 0).to(dev)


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
    def __init__(s, d, nl, nh, w):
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
            torch.where(has.unsqueeze(-1), s.inp(x), s.noemb.expand(x.shape[0], x.shape[1], -1).to(x.dtype))
            + s.cat(cat)
            + s.typ(typ)
            + s.src(src)
        )
        z = torch.cat([s.bos.expand(x.shape[0], 1, -1).to(tok.dtype), tok], 1) + s.pos.weight[None]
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


net = Net(a.d, a.layers, a.heads, a.width).to(dev)
if a.load:
    P('loaded', a.load, net.load_state_dict(torch.load(a.load, map_location='cpu')['model']))
P('params %.2f M' % (sum(p.numel() for p in net.parameters()) / 1e6))
B = a.batch
steps_planned = int(a.epochs * len(TRAIN) / B)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
ac = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if cuda else (lambda: torch.autocast('cpu', enabled=False))


def batch(ix):
    x, has = emb(A['h'][ix])
    cat, typ, src = (torch.from_numpy(A[k][ix].astype(np.int64)).to(dev) for k in ('hc', 'ht', 'hs'))
    return x, has, cat, typ, src, torch.from_numpy(A['H'][ix]).to(dev)


def fm(x0, cond, g=None):
    t = torch.rand(x0.shape[:-1], device=dev, generator=g)
    e = torch.randn(x0.shape, device=dev, generator=g)
    xt = t[..., None] * x0 + (1 - t[..., None]) * e
    return ((net.vel(xt, t, cond).float() - (x0 - e)) ** 2).mean(-1)


def losses(ix, g=None, r=rng):
    x, has, cat, typ, src, Hh = batch(ix)
    with ac():
        z = net.states(x, has, cat, typ, src)
        valid = has & (torch.arange(L, device=dev)[None] < Hh[:, None])
        lh = (fm(x, z[:, :L] + net.mt(typ) + net.ms(src), g) * valid).sum() / valid.sum()
        ci = A['c'][A['coff'][ix][:, None] + (r.random((len(ix), NC)) * A['M'][ix][:, None]).astype(np.int64)]
        xc, hasc = emb(ci)
        zf = z[torch.arange(len(ix), device=dev), Hh]
        dom = torch.from_numpy(A['dom'][ix]).to(dev)
        le = (fm(xc, (zf + net.mexp(dom))[:, None].expand(-1, NC, -1), g) * hasc).sum() / hasc.sum()
    return lh, le


def heldout():
    net.eval()
    g = torch.Generator(device=dev).manual_seed(123)
    r = np.random.default_rng(123)
    acc = np.zeros(2)
    n = 0
    with torch.no_grad():
        for s0 in range(0, len(HOLD), 128):
            lh, le = losses(HOLD[s0 : s0 + 128], g, r)
            acc += [lh.item(), le.item()]
            n += 1
    net.train()
    return acc / max(n, 1)


t0 = time.time()
step = 0
perm = rng.permutation(TRAIN)
ptr = 0
ema = [None, None]
while step < steps_planned:
    if ptr + B > len(perm):
        perm = rng.permutation(TRAIN)
        ptr = 0
    ix = np.sort(perm[ptr : ptr + B])
    ptr += B
    lr = a.lr * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1, step / steps_planned)))
    for gr in opt.param_groups:
        gr['lr'] = lr
    lh, le = losses(ix)
    loss = lh + le
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    step += 1
    for j, vv in enumerate((lh.item(), le.item())):
        ema[j] = vv if ema[j] is None else 0.98 * ema[j] + 0.02 * vv
    if step % 200 == 0 or step == steps_planned:
        msg = f'step {step}/{steps_planned} train hist {ema[0]:.4f} exp {ema[1]:.4f} lr {lr:.2e} {(time.time() - t0) / step:.3f}s/step'
        if a.holdout and (step % 1000 == 0 or step == steps_planned):
            ho = heldout()
            msg += f' | HELD-OUT hist {ho[0]:.4f} exp {ho[1]:.4f}'
        P(msg)
    if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
        break
if a.holdout:
    ho = heldout()
    P(f'final HELD-OUT hist {ho[0]:.4f} exp {ho[1]:.4f} | train-ema hist {ema[0]:.4f} exp {ema[1]:.4f}')
P(
    f'trained {step} steps in {(time.time() - t0) / 60:.1f} min; peak GPU mem {torch.cuda.max_memory_allocated() / 2**30 if cuda else 0:.1f} GiB'
)
if not a.load:
    torch.save({'model': net.state_dict(), 'args': vars(a)}, OUT / 'ckpt.pt')
if not a.no_score:
    net.eval()
    pv = parts['val']
    nv = len(pv['H'])
    TG = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]
    NE = 2
    EPS = torch.randn(NE, 128, generator=torch.Generator(device='cpu').manual_seed(1)).to(dev)
    modes = ['click11', 'exp_rand', 'exp_train', 'deep20'] + (
        ['click11_ttt', 'exp_rand_ttt', 'deep20_ttt'] if a.ttt_steps else []
    )
    out = {m: [] for m in modes}
    net.requires_grad_(False)
    with torch.no_grad():
        for s0 in range(0, nv, 64):
            ix = np.arange(NTR + s0, min(NTR + s0 + 64, NTR + nv))
            x, has, cat, typ, src, Hh = batch(ix)
            zf = net.states(x, has, cat, typ, src)[torch.arange(len(ix), device=dev), Hh]
            cidx = np.concatenate([A['c'][A['coff'][i] : A['coff'][i] + A['M'][i]] for i in ix])
            rep = torch.from_numpy(np.repeat(np.arange(len(ix)), A['M'][ix])).to(dev)
            x0, _ = emb(cidx)
            one = torch.ones(1, dtype=torch.long, device=dev)
            conds = {
                'click11': zf + net.mt(one) + net.ms(one),
                'exp_rand': zf + net.mexp(one),
                'exp_train': zf + net.mexp(one * 0),
                'deep20': zf + net.mt(one * 2) + net.ms(one * 0),
            }
            if a.ttt_steps:
                zs = net.states(x, has, cat, typ, src)[:, :L].float()
                base_c = zs + net.mt(typ) + net.ms(src)
                valid = (has & (torch.arange(L, device=dev)[None] < Hh[:, None])).float()
                with torch.enable_grad():
                    Pv = torch.zeros(len(ix), zs.shape[-1], device=dev, requires_grad=True)
                    o = torch.optim.Adam([Pv], lr=a.ttt_lr, weight_decay=a.ttt_wd)
                    for _ in range(a.ttt_steps):
                        l = ((fm(x, base_c + Pv[:, None]) * valid).sum(1) / valid.sum(1).clamp_min(1)).sum()
                        o.zero_grad()
                        l.backward()
                        o.step()
                Pv = Pv.detach()
                conds['click11_ttt'] = conds['click11'] + Pv
                conds['exp_rand_ttt'] = conds['exp_rand'] + Pv
                conds['deep20_ttt'] = conds['deep20'] + Pv
            for m in modes:
                cd = conds[m][rep]
                cols = []
                for tv in TG:
                    acc = 0
                    for e in EPS:
                        xt = tv * x0 + (1 - tv) * e
                        acc = acc + ((net.vel(xt, torch.full((len(x0),), tv, device=dev), cd) - (x0 - e)) ** 2).mean(-1)
                    cols.append(acc / NE)
                out[m].append(torch.stack(cols, 1).float().cpu().numpy())
    np.savez(
        OUT / 'val_scores.npz',
        feed_id=np.repeat(pv['feed_id'], pv['M']),
        tgrid=np.array(TG),
        **{'L_' + m: np.concatenate(out[m]) for m in modes},
    )
P(f'done [{time.time() - t00:.0f}s total]')
