import argparse, time, glob, math, json, sys, contextlib
import numpy as np, polars as pl, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['pretrain', 'rank', 'ratio', 'ft', 'ordscore', 'tholdout'], default='rank')
ap.add_argument('--out', required=True)
ap.add_argument('--data', default=str(Path(__file__).resolve().parents[1] / 'data'))
ap.add_argument('--file-stride', type=int, default=16)
ap.add_argument('--file-offset', type=int, default=0)
ap.add_argument('--d', type=int, default=192)
ap.add_argument('--layers', type=int, default=4)
ap.add_argument('--heads', type=int, default=4)
ap.add_argument('--width', type=int, default=768)
ap.add_argument('--blocks', type=int, default=2)
ap.add_argument('--init', default='')
ap.add_argument('--epochs', type=float, default=6)
ap.add_argument('--batch', type=int, default=64)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--lr-backbone', type=float, default=0.0)
ap.add_argument('--wd', type=float, default=0.02)
ap.add_argument('--gen-aux', type=float, default=0.0)
ap.add_argument('--order-w', type=float, default=0.5)
ap.add_argument('--gen-feats', action='store_true')
ap.add_argument('--sid', default='')
ap.add_argument('--sid-drop', type=float, default=0.1)
ap.add_argument('--device', default='cuda')
ap.add_argument('--cooldown', type=float, default=0.0)
ap.add_argument('--cool-dose', type=float, default=0.02)
ap.add_argument('--cool-lr', type=float, default=0.03)
ap.add_argument('--ema', type=float, default=0.0)
ap.add_argument('--holdout', type=int, default=0)
ap.add_argument('--hold-min-p', type=float, default=0.9)
ap.add_argument('--select', choices=['last', 'hold'], default='last')
ap.add_argument('--cool-recent', type=int, default=0)
ap.add_argument('--cand-drop', type=float, default=0.0)
ap.add_argument('--xfeat', action='store_true')
ap.add_argument('--fut-live', action='store_true')
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--fut', default='')
ap.add_argument('--cat-text', default='')
ap.add_argument('--extra-hist', default='')
ap.add_argument('--extra-mask-only', action='store_true')
ap.add_argument('--xlen', type=int, default=128)
ap.add_argument('--ratio-t', default='0.2,0.4,0.6')
ap.add_argument('--emb-cpu', action='store_true')
ap.add_argument('--no-dom-token', action='store_true')
ap.add_argument('--no-order-gate', action='store_true')
ap.add_argument('--w-col', default='')
ap.add_argument('--min-p', type=float, default=0.0)
ap.add_argument('--read-min-p', type=float, default=0.0)
ap.add_argument('--dom-head', action='store_true')
ap.add_argument('--rand-col', default='p')
ap.add_argument('--val-only', action='store_true')
ap.add_argument('--load', default='')
ap.add_argument('--val-dom', type=float, default=-1.0)
ap.add_argument('--rand-p', default='')
ap.add_argument('--rand-w', type=float, default=0.0)
ap.add_argument('--pos-bias', action='store_true')
ap.add_argument('--folds', type=int, default=5)
ap.add_argument('--ft-epochs', type=float, default=2.0)
ap.add_argument('--ft-lr', type=float, default=1e-4)
ap.add_argument('--lora', type=int, default=0)
ap.add_argument('--ft-head', action='store_true')
ap.add_argument('--no-test', action='store_true')
ap.add_argument('--score-test', action='store_true')
ap.add_argument('--max-minutes', type=float, default=0)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(a.data)
XT = pl.read_parquet(a.extra_hist).with_columns(pl.col('feed_id').cast(pl.Int64)) if a.extra_hist else None
XUSE = XT is not None and not a.extra_mask_only
FUTC = ['napp', 'gA', 'gB', 'gL', 'gp1', 'gC', 'gp2', 'n24', 'dnA', 'dnB', 'dnL', 'dp1', 'dnC', 'dmx', 'dmn', 'dp2']
FUT = pl.read_parquet(a.fut) if a.fut else None
NFUT = len(FUTC) + 2 if (a.fut or a.fut_live) else 0
if a.fut_live:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 're'))
    from f5feat import footprint


def live_fut(files, part):
    e_ = (
        pl.concat(
            [pl.read_parquet(f_, columns=['feed_id', 'user_id', 'timestamp', 'item_id', 'f4', 'f5']) for f_ in files]
        )
        .explode('item_id', 'f4', 'f5')
        .with_columns(pl.col('timestamp').cast(pl.Int64).alias('ts'), pl.col('user_id').cast(pl.Int64))
    )
    e_ = e_.with_columns(
        (((pl.col('ts') + 10800) // 86400 - 20702) // 4 if part == 'train' else pl.lit(0)).alias('win')
    )
    s_ = footprint(e_)
    return s_.filter(pl.col('dnA').is_not_null() | pl.col('dp1').is_not_null()).select(
        [pl.col('feed_id').cast(pl.Int64), pl.col('item_id').cast(pl.Int64)]
        + [pl.col(k_).cast(pl.Float32) for k_ in FUTC]
    )


CTX = torch.from_numpy(np.load(a.cat_text).astype(np.float32)) if a.cat_text else None
if CTX is not None:
    u_ = CTX.abs().sum(1) > 0
    CTX[u_] = CTX[u_] - CTX[u_].mean(0, keepdim=True)
    CTX[u_] = CTX[u_] / CTX[u_].norm(dim=1, keepdim=True).clamp_min(1e-6) * 4.0
L = 256 + (a.xlen if XUSE else 0)
NC = 32
MMAX = 300
rng = np.random.default_rng(a.seed)
torch.manual_seed(a.seed)
t00 = time.time()
dev = torch.device(a.device)


def P(*x):
    s = ' '.join(str(v) for v in x)
    print(s, flush=True)
    open(OUT / 'log.txt', 'a').write(s + '\n')


P('args', json.dumps(vars(a)))
HC = ['history__item_id__embedding_idx', 'history__category_id', 'history__event_type', 'history__event_source']
FC = ['f1', 'f2', 'f3', 'f4', 'f5']
KEEP = None


def read(files, part, off):
    out = []
    FW = FUT
    for fi_, f in enumerate(files):
        if a.fut_live and (fi_ % 16 == 0 or part != 'train'):
            if part == 'train' or fi_ == 0:
                FW = live_fut(files[fi_ : fi_ + 16] if part == 'train' else files, part)
        cols = (
            ['feed_id', 'user_id', 'timestamp', 'user_embedding', 'item_id', 'item_id__embedding_idx', 'category_id']
            + HC
            + FC
            + (['target'] if part != 'test' else [])
            + (['pos'] if part == 'train' else [])
        )
        v = pl.read_parquet(f, columns=cols)
        if part == 'train' and KEEP is not None:
            v = v.filter(pl.col('feed_id').cast(pl.Int64).is_in(KEEP))
            if v.height == 0:
                continue
        if part != 'train':
            v = v.sort('feed_id')
        n = v.height
        H = v[HC[0]].list.len().to_numpy().astype(np.int64)
        rows = np.repeat(np.arange(n), H)
        o = np.r_[0, np.cumsum(H)[:-1]]
        col = H[rows] - 1 - (np.arange(H.sum()) - o[rows])
        d = {}
        XS = np.zeros(n, np.int64)
        xj = None
        if XUSE:
            xj = (
                v.select(pl.col('feed_id').cast(pl.Int64))
                .with_row_index('_r')
                .join(XT, on='feed_id', how='left')
                .sort('_r')
            )
            XS = np.minimum(xj['xi'].list.len().fill_null(0).to_numpy().astype(np.int64), a.xlen)
        for c, k, dt, fill in zip(HC, ['h', 'hc', 'ht', 'hs'], [np.int32, np.int8, np.int8, np.int8], [-1, 0, 0, 0]):
            arr = np.full((n, L), fill, dt)
            arr[rows, col + XS[rows]] = v[c].explode().drop_nulls().to_numpy()
            d[k] = arr
        d['h'] = np.where(d['h'] >= 0, d['h'] + off, -1).astype(np.int32)
        if XUSE and XS.sum() > 0:
            xr = np.repeat(np.arange(n), XS)
            xo = np.r_[0, np.cumsum(XS)[:-1]]
            xc_ = np.arange(XS.sum()) - xo[xr]
            cut = lambda nm: xj.select(pl.col(nm).list.tail(a.xlen)).explode(nm).drop_nulls()[nm].to_numpy()
            d['h'][xr, xc_] = cut('xi')
            d['hc'][xr, xc_] = cut('xc')
            d['ht'][xr, xc_] = cut('xt')
            d['hs'][xr, xc_] = 31
        H = H + XS
        d['H'] = H
        d['M'] = v['item_id'].list.len().to_numpy().astype(np.int64)
        ce = v['item_id__embedding_idx'].explode().to_numpy().astype(np.int64)
        d['c'] = np.where(ce >= 0, ce + off, -1).astype(np.int32)
        d['ccat'] = v['category_id'].explode().to_numpy().astype(np.int8)
        d['cf'] = np.column_stack([v[c].explode().to_numpy() for c in FC]).astype(np.float16)
        if FW is not None:
            fj = (
                v.select(pl.col('feed_id').cast(pl.Int64), 'item_id')
                .explode('item_id')
                .with_columns(pl.col('item_id').cast(pl.Int64))
                .with_row_index('_r')
                .join(FW, on=['feed_id', 'item_id'], how='left')
                .sort('_r')
            )
            fx = fj.select(FUTC).to_numpy().astype(np.float32)
            hn = ~np.isnan(fx[:, FUTC.index('dnA')])
            hp = ~np.isnan(fx[:, FUTC.index('dp1')])
            for j_, nm_ in enumerate(FUTC):
                fx[:, j_] = np.log1p(np.maximum(fx[:, j_], 0)) if nm_[0] in 'gn' else np.clip(fx[:, j_] * 3, -3, 3)
            d['cx'] = np.column_stack([np.nan_to_num(fx, nan=0.0), hn, hp]).astype(np.float16)
        d['ct'] = v['target'].explode().to_numpy().astype(np.int8) if part != 'test' else np.zeros(len(ce), np.int8)
        d['cp'] = v['pos'].explode().to_numpy().astype(np.int16) if part == 'train' else np.zeros(len(ce), np.int16)
        d['ue'] = v['user_embedding'].explode().to_numpy().astype(np.int8).reshape(n, 128)
        d['feed_id'] = v['feed_id'].to_numpy()
        d['uid'] = v['user_id'].to_numpy()
        d['ts'] = v['timestamp'].to_numpy()
        d['item_id'] = v['item_id'].explode().to_numpy()
        out.append(d)
    return {k: np.concatenate([x[k] for x in out]) for k in out[0]}


if a.mode == 'ft':
    a.val_only = True
PARTS = ([] if a.val_only else ['train']) + ['val'] + ([] if a.no_test else ['test'])
assert not (a.val_only and a.sid), 'semantic-id cache covers the full table'
meta = {
    p: json.loads((DATA / f'{p}/item_embeddings/data.meta').read_text())['shape'][0] for p in ['train', 'val', 'test']
}
offs = {}
o_ = 0
for p in PARTS if a.val_only else ['train', 'val', 'test']:
    offs[p] = o_
    o_ += meta[p]
edev = torch.device('cpu') if a.emb_cpu else dev
E = torch.empty((o_, 128), dtype=torch.int8, device=edev)
for p in offs:
    with open(DATA / f'{p}/item_embeddings/data.memmap', 'rb') as fh:
        for s0 in range(0, meta[p], 4_000_000):
            buf = np.frombuffer(fh.read(4_000_000 * 128), dtype=np.int8).reshape(-1, 128)
            E[offs[p] + s0 : offs[p] + s0 + len(buf)] = torch.from_numpy(buf.copy()).to(edev)
P('embedding table on GPU', tuple(E.shape), f'[{time.time() - t00:.0f}s]')
SID = None
KS = [int(k) for k in a.sid.split(',')] if a.sid else []
if KS:
    cache = OUT.parent / f'sid_{"_".join(map(str, KS))}.pt'
    if cache.exists():
        SID = torch.load(cache).to(dev)
    else:
        g = torch.Generator(device=dev).manual_seed(0)
        X = E[torch.randint(0, len(E), (3_000_000,), device=dev, generator=g)].float() * (math.sqrt(128) / 256)
        cents = []
        for K in KS:
            C = X[torch.randperm(len(X), device=dev, generator=g)[:K]].clone()
            for _ in range(15):
                idx = torch.cat(
                    [(X[i : i + 131072] @ C.T - 0.5 * (C * C).sum(1)).argmax(1) for i in range(0, len(X), 131072)]
                )
                S = torch.zeros_like(C).index_add_(0, idx, X)
                cn = torch.bincount(idx, minlength=K).float()
                C = torch.where(cn[:, None] > 0, S / cn[:, None].clamp_min(1), C)
            cents.append(C)
            X = X - C[idx]
        SID = torch.empty((len(E), len(KS)), dtype=torch.int16, device=dev)
        for i in range(0, len(E), 131072):
            x = E[i : i + 131072].float() * (math.sqrt(128) / 256)
            for j, C in enumerate(cents):
                idx = (x @ C.T - 0.5 * (C * C).sum(1)).argmax(1)
                SID[i : i + 131072, j] = idx.to(torch.int16)
                x = x - C[idx]
        torch.save(SID.cpu(), cache)
        del X, cents
    P('semantic ids', KS, 'used codes level 1:', int(torch.unique(SID[::97, 0]).numel()), f'[{time.time() - t00:.0f}s]')
trf = sorted(glob.glob(str(DATA / 'train/impressions/*.parquet')))[a.file_offset :: a.file_stride]
parts = {}
if a.read_min_p > 0:
    KEEP = pl.read_parquet(a.rand_p).filter(pl.col(a.rand_col) >= a.read_min_p)['feed_id'].cast(pl.Int64)
if 'train' in PARTS:
    parts['train'] = read(trf, 'train', 0)
parts['val'] = read([str(DATA / 'val/impressions/*.parquet')], 'val', offs['val'])
if 'test' in PARTS:
    parts['test'] = read([str(DATA / 'test/impressions/*.parquet')], 'test', offs['test'])
nfe = {p: len(parts[p]['H']) for p in parts}
RP = np.zeros(nfe.get('train', 0), np.float32)
WT = np.ones(nfe.get('train', 0), np.float32)
if a.rand_p and 'train' in parts:
    rp = pl.read_parquet(a.rand_p).with_columns(pl.col('feed_id').cast(pl.Int64)).sort('feed_id')
    k_ = np.searchsorted(rp['feed_id'].to_numpy(), parts['train']['feed_id'])
    assert (rp['feed_id'].to_numpy()[k_] == parts['train']['feed_id']).all()
    RP = np.clip(rp[a.rand_col].to_numpy()[k_], 0, 1).astype(np.float32)
    if a.w_col:
        WT = rp[a.w_col].to_numpy()[k_].astype(np.float32)
        WT = WT / WT.mean()
    P(
        'random-order probability: mean %.3f, share > 0.5: %.3f | loss weights: max %.2f, effective share %.3f'
        % (RP.mean(), (RP > 0.5).mean(), WT.max(), WT.sum() ** 2 / (WT**2).sum() / len(WT))
    )
TRFID = parts['train']['feed_id'] if 'train' in parts else None
TRDAY = (parts['train']['ts'].astype(np.int64) + 10800) // 86400 if 'train' in parts else None
VDOM = a.val_dom if a.val_dom >= 0 else (1.0 if a.rand_p else 0.0)
names = list(parts)
f0 = {p: sum(nfe[q] for q in names[:i]) for i, p in enumerate(names)}
A = {
    k: np.concatenate([parts[p][k] for p in names])
    for k in ['h', 'hc', 'ht', 'hs', 'H', 'M', 'c', 'ccat', 'cf', 'ct', 'cp', 'ue'] + (['cx'] if NFUT else [])
}
A['dom'] = np.concatenate(
    [RP if p == 'train' else np.full(nfe[p], 1.0 if a.mode == 'pretrain' else VDOM, np.float32) for p in names]
).astype(np.float32)
A['w'] = np.concatenate([WT if p == 'train' else np.ones(nfe[p], np.float32) for p in names])
A['coff'] = np.r_[0, np.cumsum(A['M'])[:-1]]
N = len(A['H'])
VAL = dict(
    feed_id=parts['val']['feed_id'],
    uid=parts['val']['uid'],
    ts=parts['val']['ts'],
    M=parts['val']['M'],
    item_id=parts['val']['item_id'],
)
TEST = (
    dict(feed_id=parts['test']['feed_id'], M=parts['test']['M'], item_id=parts['test']['item_id'])
    if 'test' in parts
    else None
)
P('feeds', nfe, 'candidates', len(A['c']), f'[{time.time() - t00:.0f}s]')
del parts
if NFUT:
    P(
        'future features: share of candidate rows with a later appearance - '
        + ', '.join(
            f'{p_} {float((A["cx"][int(A["coff"][f0[p_]]) : int(A["coff"][f0[p_]]) + int(A["M"][f0[p_] : f0[p_] + nfe[p_]].sum()), -2] > 0).mean()):.3f}'
            for p_ in names
        )
    )
if XUSE:
    P(
        'recovered history: share of feeds with extra events - '
        + ', '.join(f'{p_} {float((A["hs"][f0[p_] : f0[p_] + nfe[p_], 0] == 31).mean()):.3f}' for p_ in names),
        '| longest history',
        int(A['H'].max()),
    )
SC = math.sqrt(128) / 256


def emb(ix):
    ix = torch.from_numpy(np.asarray(ix, dtype=np.int64))
    x = E[ix.clamp(min=0).to(edev)].to(dev).float() * SC
    ix = ix.to(dev)
    ok = ix >= 0
    sc = None
    if SID is not None:
        sc = SID[ix.clamp(min=0)].long()
        sc = torch.where(ok.unsqueeze(-1), sc, torch.tensor(KS, device=dev).expand_as(sc))
    return x * ok.unsqueeze(-1), ok, sc


def sid_sum(tabs, sc, train):
    out = sum(t(sc[..., j]) for j, t in enumerate(tabs))
    if train and a.sid_drop > 0:
        out = out * (torch.rand(sc.shape[:-1], device=sc.device) >= a.sid_drop).unsqueeze(-1)
    return out


class Block(nn.Module):
    def __init__(s, d, nh):
        super().__init__()
        s.n1 = nn.LayerNorm(d)
        s.n2 = nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d)
        s.o = nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        s.nh = nh

    def forward(s, x, mask=None):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.nh, D // s.nh).permute(2, 0, 3, 1, 4)
        y = (
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if mask is None
            else F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        )
        x = x + s.o(y.transpose(1, 2).reshape(B, T, D))
        return x + s.ff(s.n2(x))


class Net(nn.Module):
    def __init__(s, d, nl, nh, w):
        super().__init__()
        s.inp = nn.Linear(128, d)
        s.noemb = nn.Parameter(torch.zeros(d))
        s.cat = nn.Embedding(64, d)
        s.typ = nn.Embedding(16, d)
        s.src = nn.Embedding(32, d)
        if CTX is not None:
            s.ctx = nn.Linear(CTX.shape[1], d)
            s.register_buffer('ctab', CTX.clone())
        s.pos = nn.Embedding(L + 1, d)
        s.bos = nn.Parameter(torch.zeros(d))
        s.blocks = nn.ModuleList([Block(d, nh) for _ in range(nl)])
        s.nf = nn.LayerNorm(d)
        s.mt = nn.Embedding(16, d)
        s.ms = nn.Embedding(32, d)
        s.mexp = nn.Embedding(2, d)
        s.sids = nn.ModuleList([nn.Embedding(K + 1, d) for K in KS])
        for t in s.sids:
            nn.init.normal_(t.weight, std=0.02)
        s.tproj = nn.Linear(64, w)
        s.xin = nn.Linear(128, w)
        s.cin = nn.Linear(d, w)
        s.res = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w)) for _ in range(3)]
        )
        s.out = nn.Linear(w, 128)

    def states(s, x, has, cat, typ, src, sc=None):
        tok = (
            torch.where(has.unsqueeze(-1), s.inp(x), s.noemb.expand(x.shape[0], x.shape[1], -1).to(x.dtype))
            + s.cat(cat)
            + s.typ(typ)
            + s.src(src)
            + (s.ctx(s.ctab[cat]) if CTX is not None else 0)
        )
        if sc is not None and len(s.sids):
            tok = tok + sid_sum(s.sids, sc, s.training)
        z = torch.cat([s.bos.expand(x.shape[0], 1, -1).to(tok.dtype), tok], 1) + s.pos.weight[None, : x.shape[1] + 1]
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


class Cross(nn.Module):
    def __init__(s, d, nh):
        super().__init__()
        s.n1 = nn.LayerNorm(d)
        s.nm = nn.LayerNorm(d)
        s.n2 = nn.LayerNorm(d)
        s.q = nn.Linear(d, d)
        s.k = nn.Linear(d, d)
        s.v = nn.Linear(d, d)
        s.o = nn.Linear(d, d)
        s.alpha = nn.Parameter(torch.full((nh,), 4.0))
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        s.nh = nh

    def forward(s, x, mem, mmask, prior):
        B, M, D = x.shape
        K = mem.shape[1]
        h = s.nh
        mm = s.nm(mem)
        q = s.q(s.n1(x)).view(B, M, h, D // h).transpose(1, 2)
        k = s.k(mm).view(B, K, h, D // h).transpose(1, 2)
        v = s.v(mm).view(B, K, h, D // h).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(D // h) + s.alpha.view(1, h, 1, 1).to(q.dtype) * prior[:, None].to(
            q.dtype
        )
        att = att.masked_fill(~mmask[:, None, None, :], float('-inf')).softmax(-1)
        x = x + s.o((att @ v).transpose(1, 2).reshape(B, M, D))
        return x + s.ff(s.n2(x))


ND = 28 + NFUT + (43 if a.xfeat else 0)


class Ranker(nn.Module):
    def __init__(s, bb, d, nh, nblocks, gen_feats):
        super().__init__()
        s.bb = bb
        s.gf = gen_feats
        nd = ND + (6 if gen_feats else 0)
        s.user = nn.Linear(128, d)
        s.rec = nn.Embedding(L, d)
        s.cand = nn.Linear(256, d)
        s.ccat = nn.Embedding(64, d)
        s.cmiss = nn.Parameter(torch.zeros(d))
        s.dom = nn.Embedding(2, d)
        if CTX is not None:
            s.cctx = nn.Linear(CTX.shape[1], d)
            s.register_buffer('cctab', CTX.clone())
        s.dense = nn.Sequential(nn.Linear(nd, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        s.cn = nn.LayerNorm(d)
        s.csids = nn.ModuleList([nn.Embedding(K + 1, d) for K in KS])
        for t in s.csids:
            nn.init.normal_(t.weight, std=0.02)
        s.cross = nn.ModuleList([Cross(d, nh) for _ in range(nblocks)])
        s.sets = nn.ModuleList([Block(d, nh) for _ in range(nblocks)])
        s.pb = nn.Embedding(48, 1)
        nn.init.zeros_(s.pb.weight)
        if a.dom_head:
            s.head2 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            s.wide2 = nn.Linear(nd, 1)
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        s.ohead = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        s.wide = nn.Linear(nd, 1)

    def features(s, b):
        m = b['cm']
        mf = m.float()
        cnt = mf.sum(1, keepdim=True)
        f = b['cf']
        mu = (f * mf[..., None]).sum(1, keepdim=True) / cnt[..., None]
        sd = (((f - mu) ** 2 * mf[..., None]).sum(1, keepdim=True) / cnt[..., None]).sqrt().clamp_min(1e-4)
        z = ((f - mu) / sd).clamp(-5, 5)
        pr = f.masked_fill(~m[..., None], float('inf')).argsort(1).argsort(1).float() / (cnt[..., None] - 1).clamp_min(
            1
        )
        cu = b['xc'] / math.sqrt(128)
        hu = b['x'] / math.sqrt(128)
        uu = b['xu'] / b['xu'].norm(dim=-1, keepdim=True).clamp_min(1e-3)
        cosu = (cu * uu[:, None]).sum(-1)
        cmu = (cosu * mf).sum(1, keepdim=True) / cnt
        csd = (((cosu - cmu) ** 2 * mf).sum(1, keepdim=True) / cnt).sqrt().clamp_min(1e-4)
        C = torch.einsum('bmd,bkd->bmk', cu, hu)
        vk = b['hv'] & b['has']
        K = C.shape[-1]

        def mx(sel):
            ok = (vk & sel)[:, None, :]
            r = C.masked_fill(~ok, -2.0).max(-1).values
            return torch.where(r < -1.5, torch.zeros_like(r), r)

        ar = torch.arange(K, device=C.device)[None]
        newest = ar >= (b['H'][:, None] - 16)
        allk = torch.ones_like(vk)
        top3 = C.masked_fill(~vk[:, None, :], -2.0).topk(min(3, K), -1).values
        top3 = torch.where(top3 < -1.5, torch.zeros_like(top3), top3).mean(-1)
        same = ((b['hc'][:, None, :] == b['cc'][:, :, None]) & b['hv'][:, None, :]).float().sum(-1)
        Hf = b['H'].float()[:, None]
        share = ((b['cc'][:, :, None] == b['cc'][:, None, :]) & m[:, None, :]).float().sum(-1) / cnt
        cols = [
            f,
            z,
            pr,
            cosu[..., None],
            ((cosu - cmu) / csd).clamp(-5, 5)[..., None],
            mx(allk)[..., None],
            top3[..., None],
            mx(newest)[..., None],
            mx(b['ht'] == 1)[..., None],
            mx(b['ht'] >= 2)[..., None],
            torch.log1p(same)[..., None],
            (same / Hf.clamp_min(1))[..., None],
            share[..., None],
            cnt.log().expand_as(cosu)[..., None],
            torch.log1p(Hf).expand_as(cosu)[..., None] / 5,
            (~b['chas']).float()[..., None],
        ]
        if a.xfeat:
            kk = min(3, K)
            tv, ti = C.masked_fill(~vk[:, None, :], -2.0).topk(kk, -1)
            okk = (tv > -1.5).float()
            Mx = C.shape[1]
            ht_g = torch.gather(b['ht'][:, None, :].expand(-1, Mx, -1), 2, ti)
            hc_g = torch.gather(b['hc'][:, None, :].expand(-1, Mx, -1), 2, ti)
            rec_g = (b['H'][:, None, None] - 1 - ti).clamp_min(0).float() / 256.0
            d3 = torch.cat(
                [
                    F.one_hot(ht_g.clamp(0, 10), 11).float() * okk[..., None],
                    (rec_g * okk)[..., None],
                    ((hc_g == b['cc'][..., None]).float() * okk)[..., None],
                ],
                -1,
            ).flatten(2)
            if kk < 3:
                d3 = F.pad(d3, (0, (3 - kk) * 13))
            cols += [
                d3,
                (f[..., 4] == 0).float()[..., None],
                ((f[..., 4] - 1 / 62).abs() < 1e-4).float()[..., None],
                (f[..., 4] > 61 / 62 - 1e-4).float()[..., None],
                ((f[..., 0] - 1 / 56).abs() < 1e-4).float()[..., None],
            ]
        if 'cx' in b:
            cols.append(b['cx'])
        return torch.cat(cols, -1), torch.cat([cosu[..., None], C * vk[:, None, :]], -1)

    @torch.no_grad()
    def genfeats(s, b, zf):
        x0 = b['xc']
        one = torch.ones(1, dtype=torch.long, device=x0.device)
        eps = torch.randn(128, device=x0.device, generator=b['g'])
        conds = [
            zf + s.bb.mt(one) + s.bb.ms(one),
            zf + s.bb.mt(one * 2) + s.bb.ms(one * 0),
            zf + s.bb.mexp(one),
            zf + s.bb.mexp(one * 0),
        ]
        out = []
        for tv in (0.2, 0.5):
            xt = tv * x0 + (1 - tv) * eps
            t = torch.full(x0.shape[:2], tv, device=x0.device)
            Ls = [
                ((s.bb.vel(xt, t, c.float()[:, None].expand(-1, x0.shape[1], -1)) - (x0 - eps)) ** 2).mean(-1)
                for c in conds
            ]
            out += [Ls[2] - Ls[0], Ls[2] - Ls[1], Ls[2] - Ls[3]]
        o = torch.stack(out, -1)
        mf = b['cm'].float()[..., None]
        mu = (o * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True)
        sd = (((o - mu) ** 2 * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True)).sqrt().clamp_min(1e-5)
        return ((o - mu) / sd).clamp(-5, 5)

    def forward(s, b, z):
        Hh = b['H']
        K = b['x'].shape[1]
        zf = z[torch.arange(len(Hh), device=z.device), Hh]
        with torch.autocast('cuda', enabled=False):
            dense, prior = s.features(b)
            if s.gf:
                dense = torch.cat([dense, s.genfeats(b, zf.detach().float())], -1)
        rec = (Hh[:, None] - 1 - torch.arange(K, device=z.device)[None]).clamp(0, L - 1)
        mem = torch.cat([s.user(b['xu'])[:, None], z[:, 1 : K + 1] + s.rec(rec)], 1)
        mmask = torch.cat([torch.ones_like(b['hv'][:, :1]), b['hv']], 1)
        uu = b['xu'] / b['xu'].norm(dim=-1, keepdim=True).clamp_min(1e-3)
        tok = (
            s.cand(torch.cat([b['xc'], b['xc'] * uu[:, None]], -1))
            + s.ccat(b['cc'])
            + (s.cctx(s.cctab[b['cc']]) if CTX is not None else 0)
            + s.dense(dense)
            + (~b['chas']).unsqueeze(-1) * s.cmiss
            + torch.lerp(
                s.dom.weight[0],
                s.dom.weight[1],
                (b['dom'] * (0.0 if a.no_dom_token else 1.0))[:, None].to(s.dom.weight.dtype),
            )[:, None]
        )
        if b.get('csid') is not None and len(s.csids):
            tok = tok + sid_sum(s.csids, b['csid'], s.training)
        tok = s.cn(tok)
        for cr, st in zip(s.cross, s.sets):
            tok = cr(tok, mem, mmask, prior)
            tok = st(tok, b['cm'])
        with torch.autocast('cuda', enabled=False):
            tf = tok.float()
            sc = s.head(tf).squeeze(-1) + s.wide(dense).squeeze(-1)
            if a.dom_head:
                sc = torch.lerp(sc, s.head2(tf).squeeze(-1) + s.wide2(dense).squeeze(-1), b['dom'][:, None].float())
            return sc, s.ohead(tf).squeeze(-1), zf


class RatioRanker(nn.Module):
    def __init__(s, bb):
        super().__init__()
        s.bb = bb
        s.ts = [float(x) for x in a.ratio_t.split(',')]
        s.temp = nn.Parameter(torch.tensor(3.0))
        s.wt = nn.Parameter(torch.zeros(len(s.ts)))

    def forward(s, b, z):
        Hh = b['H']
        zf = z[torch.arange(len(Hh), device=z.device), Hh].float()
        x0 = b['xc']
        one = torch.ones(1, dtype=torch.long, device=x0.device)
        g = b.get('g')
        eps = (
            torch.randn((x0.shape[0], 1, 128), device=x0.device, generator=g)
            if g is not None
            else torch.randn((x0.shape[0], 1, 128), device=x0.device)
        )
        cc = (zf + s.bb.mt(one) + s.bb.ms(one))[:, None].expand(-1, x0.shape[1], -1)
        ce = (zf + torch.lerp(s.bb.mexp.weight[0], s.bb.mexp.weight[1], b['dom'][:, None].float()))[:, None].expand(
            -1, x0.shape[1], -1
        )
        sc = 0.0
        w = torch.softmax(s.wt, 0)
        with torch.autocast('cuda', enabled=False):
            for i, tv in enumerate(s.ts):
                xt = tv * x0 + (1 - tv) * eps
                t = torch.full(x0.shape[:2], tv, device=x0.device)
                tg = x0 - eps
                sc = sc + w[i] * (
                    ((s.bb.vel(xt, t, ce) - tg) ** 2).mean(-1) - ((s.bb.vel(xt, t, cc) - tg) ** 2).mean(-1)
                )
        return sc * torch.exp(s.temp), None, zf


bb = Net(a.d, a.layers, a.heads, a.width)
if a.init:
    sd = torch.load(a.init, map_location='cpu')['model']
    sd = {k[3:]: v for k, v in sd.items() if k.startswith('bb.')} or sd
    P('init backbone from', a.init, bb.load_state_dict(sd, strict=False))
model = (
    Ranker(bb, a.d, a.heads, a.blocks, a.gen_feats)
    if a.mode in ('rank', 'ft', 'ordscore', 'tholdout')
    else RatioRanker(bb)
    if a.mode == 'ratio'
    else bb
).to(dev)
bb = bb.to(dev)
if a.load:
    P('load', a.load, model.load_state_dict(torch.load(a.load, map_location='cpu')['model'], strict=False))


class LoRA(nn.Module):
    def __init__(s, lin, r):
        super().__init__()
        s.lin = lin
        s.A = nn.Linear(lin.in_features, r, bias=False)
        s.B = nn.Linear(r, lin.out_features, bias=False)
        nn.init.zeros_(s.B.weight)

    def forward(s, x):
        return s.lin(x) + s.B(s.A(x))


if a.lora > 0:
    for mod in list(model.modules()):
        for nm in ('qkv', 'o', 'q', 'k', 'v'):
            if isinstance(getattr(mod, nm, None), nn.Linear):
                setattr(mod, nm, LoRA(getattr(mod, nm), a.lora).to(dev))
P(
    'params %.2f M (backbone %.2f M)'
    % (sum(p.numel() for p in model.parameters()) / 1e6, sum(p.numel() for p in bb.parameters()) / 1e6)
)


def hist(ix):
    Lb = max(int(A['H'][ix].max()), 1)
    x, has, hsid = emb(A['h'][ix][:, :Lb])
    cat, typ, src = (torch.from_numpy(A[k][ix][:, :Lb].astype(np.int64)).to(dev) for k in ('hc', 'ht', 'hs'))
    Hh = torch.from_numpy(A['H'][ix]).to(dev)
    return dict(
        x=x, has=has, hc=cat, ht=typ, hs=src, H=Hh, hv=torch.arange(Lb, device=dev)[None] < Hh[:, None], hsid=hsid
    )


def cands(ix, b, g=None):
    Mb = min(int(A['M'][ix].max()), MMAX)
    ar = np.arange(Mb)[None]
    m = ar < np.minimum(A['M'][ix], MMAX)[:, None]
    idx = A['coff'][ix][:, None] + np.where(m, ar, 0)
    xc, chas, csid = emb(A['c'][idx])
    xu = torch.from_numpy(A['ue'][ix]).to(dev).float() * SC
    b.update(
        xc=xc,
        chas=chas,
        csid=csid,
        cm=torch.from_numpy(m).to(dev),
        cc=torch.from_numpy(A['ccat'][idx].astype(np.int64)).to(dev),
        cf=torch.from_numpy(A['cf'][idx].astype(np.float32)).to(dev),
        **({'cx': torch.from_numpy(A['cx'][idx].astype(np.float32)).to(dev)} if 'cx' in A else {}),
        ct=torch.from_numpy((A['ct'][idx] * m).astype(np.float32)).to(dev),
        cp=torch.from_numpy(A['cp'][idx].astype(np.float32)).to(dev),
        xu=xu,
        dom=torch.from_numpy(A['dom'][ix]).to(dev),
        w=torch.from_numpy(A['w'][ix]).to(dev),
        g=g,
        idx=idx,
    )
    return b


def fm(x0, cond):
    t = torch.rand(x0.shape[:-1], device=dev)
    e = torch.randn_like(x0)
    xt = t[..., None] * x0 + (1 - t[..., None]) * e
    return ((bb.vel(xt, t, cond).float() - (x0 - e)) ** 2).mean(-1)


def gen_losses(b, z, ix):
    valid = b['has'] & b['hv']
    K = b['x'].shape[1]
    lh = (fm(b['x'], z[:, :K] + bb.mt(b['ht']) + bb.ms(b['hs'])) * valid).sum() / valid.sum().clamp_min(1)
    ci = A['c'][A['coff'][ix][:, None] + (rng.random((len(ix), NC)) * A['M'][ix][:, None]).astype(np.int64)]
    xe, he, _ = emb(ci)
    zf = z[torch.arange(len(ix), device=dev), b['H']]
    le = (
        fm(
            xe,
            (zf + bb.mexp(torch.from_numpy((A['dom'][ix] > 0.5).astype(np.int64)).to(dev)))[:, None].expand(-1, NC, -1),
        )
        * he
    ).sum() / he.sum().clamp_min(1)
    return lh, le


def ac():
    return torch.autocast('cuda', dtype=torch.bfloat16) if dev.type == 'cuda' else contextlib.nullcontext()


def gmem():
    return torch.cuda.max_memory_allocated() / 2**30 if dev.type == 'cuda' else 0.0


def batches(pool, B):
    perm = rng.permutation(pool)
    out = []
    for s0 in range(0, len(perm), B * 64):
        ch = perm[s0 : s0 + B * 64]
        ch = ch[np.argsort(A['M'][ch], kind='stable')]
        out += [np.sort(ch[i : i + B]) for i in range(0, len(ch), B)]
    return [out[i] for i in rng.permutation(len(out))]


ntr = nfe.get('train', 0)
TR = np.arange(ntr)
VA = np.arange(f0['val'], f0['val'] + nfe['val'])
ALL = np.arange(N)

vf = (
    pl.DataFrame({'feed_id': VAL['feed_id'], 'uid': VAL['uid'], 'ts': VAL['ts']})
    .with_row_index('r')
    .sort('ts', 'feed_id')
    .with_columns(((pl.col('uid') == 0) | (pl.col('feed_id') == pl.col('feed_id').last().over('uid'))).alias('keep'))
    .sort('r')
)
vkeep = vf['keep'].to_numpy()
vcode = np.repeat(np.arange(nfe['val']), VAL['M'])
vc0 = int(A['coff'][f0['val']])
vt = A['ct'][vc0 : vc0 + len(vcode)].astype(np.float64)
vstart = np.r_[0, np.cumsum(VAL['M'])[:-1]]
vnpos = np.bincount(vcode, vt, minlength=nfe['val']).astype(int)
CS = np.r_[0, np.cumsum(1 / np.log2(np.arange(400) + 2))]


def val_ndcg(s, sel=None):
    o = np.lexsort((np.random.default_rng(0).random(len(vcode)), -s, vcode))
    r = np.arange(len(vcode)) - vstart[vcode[o]]
    return float(
        (np.bincount(vcode[o], vt[o] / np.log2(r + 2), minlength=nfe['val']) / CS[vnpos])[
            vkeep if sel is None else vkeep & sel
        ].mean()
    )


@torch.no_grad()
def score(pool, ncand):
    model.eval()
    out = np.zeros(ncand, np.float32)
    c0 = int(A['coff'][pool[0]])
    order = pool[np.argsort(A['M'][pool], kind='stable')]
    g = torch.Generator(device=dev).manual_seed(7)
    for s0 in range(0, len(order), 128):
        ix = np.sort(order[s0 : s0 + 128])
        b = cands(ix, hist(ix), g)
        b['dom'] = torch.full_like(b['dom'], VDOM)
        with ac():
            z = bb.states(b['x'], b['has'], b['hc'], b['ht'], b['hs'], b['hsid'])
            sc, _, _ = model(b, z)
        m = b['cm'].cpu().numpy()
        out[(b['idx'] - c0)[m]] = sc.float().cpu().numpy()[m]
    model.train()
    return out


HOLD = np.zeros(0, np.int64)
if a.holdout > 0 and ntr and a.mode == 'rank':
    c_ = TR[(RP >= a.hold_min_p) & (A['M'][TR] >= 50)]
    HOLD = np.sort(np.random.default_rng(12345).permutation(c_)[: a.holdout])
    P('hold-out of random-order train feeds:', len(HOLD), 'of', len(c_), 'eligible')
EMA = {}
ST = {'ow': 1.0}


def ema_update(d_):
    with torch.no_grad():
        for n_, p_ in model.named_parameters():
            if n_ not in EMA:
                EMA[n_] = p_.detach().clone()
            else:
                EMA[n_].mul_(d_).add_(p_.detach(), alpha=1 - d_)


class ema_weights:
    def __enter__(s):
        s.bak = {n_: p_.detach().clone() for n_, p_ in model.named_parameters()} if EMA else None
        if EMA:
            with torch.no_grad():
                for n_, p_ in model.named_parameters():
                    p_.copy_(EMA[n_])

    def __exit__(s, *e_):
        if s.bak:
            with torch.no_grad():
                for n_, p_ in model.named_parameters():
                    p_.copy_(s.bak[n_])


@torch.no_grad()
def feeds_ndcg(pool):
    model.eval()
    order = pool[np.argsort(A['M'][pool], kind='stable')]
    out = np.zeros(N)
    CSt = torch.tensor(CS, device=dev, dtype=torch.float32)
    for s0 in range(0, len(order), 128):
        ix = np.sort(order[s0 : s0 + 128])
        b = cands(ix, hist(ix))
        b['dom'] = torch.full_like(b['dom'], VDOM)
        with ac():
            z = bb.states(b['x'], b['has'], b['hc'], b['ht'], b['hs'], b['hsid'])
            sc, _, _ = model(b, z)
        m = b['cm']
        o = sc.float().masked_fill(~m, float('-inf')).argsort(1, descending=True)
        t_ = torch.gather(b['ct'], 1, o)
        out[ix] = (
            (
                (t_ / torch.log2(torch.arange(t_.shape[1], device=dev).float() + 2)).sum(1)
                / CSt[b['ct'].sum(1).long()].clamp_min(1e-9)
            )
            .cpu()
            .numpy()
        )
    model.train()
    return out[pool]


VAS = lambda: VA[:256] if a.smoke else VA


def rank_loss(b, z, ix, train_part):
    cands(ix, b)
    if a.cand_drop > 0 and train_part:
        b['cm'] = b['cm'] & ~((torch.rand(b['cm'].shape, device=dev) < a.cand_drop) & (b['ct'] == 0))
    sc, oc, _ = model(b, z)
    m = b['cm']
    tp = b['ct'] / b['ct'].sum(1, keepdim=True).clamp_min(1)
    lg = sc
    if a.pos_bias and train_part:
        lg = sc + model.pb(torch.clamp((4 * torch.log2(b['cp'] + 1)).long(), 0, 47)).squeeze(-1).float()
    lf = -(F.log_softmax(lg.masked_fill(~m, float('-inf')), -1).masked_fill(~m, 0) * tp).sum(1)
    wf = (1 + a.rand_w * b['dom']) * b['w'] if train_part else torch.ones_like(lf)
    loss = (lf * wf).sum() / wf.sum()
    logs = {'rank': loss.item()}
    if a.order_w > 0 and train_part and oc is not None:
        op = F.softmax((-b['cp'] / 10).masked_fill(~m, float('-inf')), -1)
        lo = -(F.log_softmax(oc.masked_fill(~m, float('-inf')), -1).masked_fill(~m, 0) * op).sum(1)
        wo = torch.ones_like(b['dom']) if a.no_order_gate else 1 - b['dom']
        lo = (lo * wo).sum() / wo.sum().clamp_min(1e-3)
        loss = loss + a.order_w * ST['ow'] * lo
        logs['order'] = lo.item()
    return loss, logs


def fit(pool, epochs, groups, train_part):
    B = a.batch
    steps = int(epochs * len(pool) / B)
    opt = torch.optim.AdamW(groups, weight_decay=a.wd, betas=(0.9, 0.98))
    base_lr = [g['lr'] for g in opt.param_groups]
    allp = [p_ for g in groups for p_ in g['params']]
    t0 = time.time()
    step = 0
    ema = {}
    queue = []
    ep = 0
    warm = min(300, max(1, steps // 10))
    cool = a.cooldown > 0 and train_part and a.mode == 'rank'
    c0_ = int((1 - a.cooldown) * steps) if cool else steps
    DPOOL = pool[RP[pool] >= 0.5] if cool and len(RP) else np.zeros(0, np.int64)
    best = [-1.0, -1]
    RPOOL = pool[TRDAY[pool] > TRDAY.max() - a.cool_recent] if cool and a.cool_recent > 0 else np.zeros(0, np.int64)
    while step < steps:
        if not queue:
            queue = batches(pool, B)
            ep += 1
            if a.mode in ('rank', 'ratio') and ep > 1 and train_part:
                with ema_weights():
                    sv = score(VAS(), len(vcode))
                    hn = float(feeds_ndcg(HOLD[:256] if a.smoke else HOLD).mean()) if len(HOLD) else float('nan')
                    if len(HOLD) and hn > best[0]:
                        best[:] = [hn, step]
                        torch.save(
                            {
                                'model': {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()},
                                'args': vars(a),
                                'step': step,
                            },
                            OUT / 'ckpt_hold.pt',
                        )
                P(
                    f'== epoch {ep - 1} done, step {step}: val NDCG {val_ndcg(sv):.5f} | hold-out NDCG {hn:.5f} (best {best[0]:.5f} at step {best[1]}) [{(time.time() - t0) / 60:.1f} min]'
                )
        ix = queue.pop()
        wu = min(1, (step + 1) / warm)
        ST['ow'] = 0.2 if (cool and step >= c0_) else 1.0
        f = wu * (
            0.5 * (1 + math.cos(math.pi * min(1, step / steps)))
            if not cool
            else (
                1.0
                if step < c0_
                else a.cool_lr + (1 - a.cool_lr) * 0.5 * (1 + math.cos(math.pi * (step - c0_) / max(1, steps - c0_)))
            )
        )
        if cool and step >= c0_ and len(RPOOL) and rng.random() < 0.5:
            ix = np.sort(rng.choice(RPOOL, min(B, len(RPOOL)), replace=False))
        if cool and step >= c0_ and len(DPOOL) and rng.random() < a.cool_dose:
            ix = np.sort(rng.choice(DPOOL, min(B, len(DPOOL)), replace=False))
        for g_, bl in zip(opt.param_groups, base_lr):
            g_['lr'] = bl * f
        b = hist(ix)
        logs = {}
        with ac():
            z = bb.states(b['x'], b['has'], b['hc'], b['ht'], b['hs'], b['hsid'])
            loss = 0.0
            if a.mode != 'pretrain':
                l_, logs = rank_loss(b, z, ix, train_part)
                loss = loss + l_
            if a.mode == 'pretrain' or (a.gen_aux > 0 and train_part):
                lh, le = gen_losses(b, z, ix)
                loss = loss + (1.0 if a.mode == 'pretrain' else a.gen_aux) * (lh + le)
                logs['hist'] = lh.item()
                logs['exp'] = le.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(allp, 1.0)
        opt.step()
        step += 1
        if a.ema > 0 and train_part and step >= min(200, steps // 2):
            ema_update(a.ema)
        for k, v in logs.items():
            ema[k] = v if k not in ema else 0.98 * ema[k] + 0.02 * v
        if step % 200 == 0 and train_part:
            P(
                f'step {step}/{steps} '
                + ' '.join(f'{k} {v:.4f}' for k, v in ema.items())
                + f' {(time.time() - t0) / step:.3f}s/step mem {gmem():.1f}G'
            )
        if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
            break
    return step, (time.time() - t0) / 60


def save_val(sv):
    np.savez(OUT / 'val_scores.npz', feed_id=np.repeat(VAL['feed_id'], VAL['M']), item_id=VAL['item_id'], score=sv)


TE = np.arange(f0['test'], f0['test'] + nfe['test']) if TEST is not None else None


def save_test(st):
    np.savez(OUT / 'test_scores.npz', feed_id=np.repeat(TEST['feed_id'], TEST['M']), item_id=TEST['item_id'], score=st)


if a.mode == 'tholdout':
    model.eval()
    order = TR[np.argsort(A['M'][TR], kind='stable')]
    nd = np.zeros(ntr)
    CSt = torch.tensor(CS, device=dev, dtype=torch.float32)
    with torch.no_grad():
        for s0 in range(0, len(order), 128):
            ix = np.sort(order[s0 : s0 + 128])
            b = cands(ix, hist(ix))
            b['dom'] = torch.full_like(b['dom'], VDOM)
            with ac():
                z = bb.states(b['x'], b['has'], b['hc'], b['ht'], b['hs'], b['hsid'])
                sc, _, _ = model(b, z)
            m = b['cm']
            o = sc.float().masked_fill(~m, float('-inf')).argsort(1, descending=True)
            t = torch.gather(b['ct'], 1, o)
            dcg = (t / torch.log2(torch.arange(t.shape[1], device=dev).float() + 2)).sum(1)
            nd[ix] = (dcg / CSt[b['ct'].sum(1).long()].clamp_min(1e-9)).cpu().numpy()
    Mh = A['M'][TR]
    w = RP
    P(
        f'TRAIN-HOLDOUT (test-domain-like feeds, files offset {a.file_offset} stride {a.file_stride}): feeds {ntr} | NDCG {nd.mean():.5f} | weighted by domain probability {float((nd * w).sum() / w.sum()):.5f} | '
        + ' | '.join(
            f'M {lo}-{hi}: {nd[(Mh >= lo) & (Mh < hi)].mean():.4f}' for lo, hi in [(5, 41), (41, 121), (121, 301)]
        )
        + f' | domain p > 0.9: {nd[w > 0.9].mean():.5f} (n={int((w > 0.9).sum())})'
        + (
            lambda cv: (
                f' | WITH recovered history {nd[cv].mean():.5f} (n={int(cv.sum())}), without {nd[~cv].mean():.5f}'
            )
        )(np.isin(TRFID.astype(np.int64), XT['feed_id'].to_numpy()) if XT is not None else np.zeros(ntr, bool))
    )
elif a.mode == 'ordscore':
    model.eval()
    rows = []
    order = TR[np.argsort(A['M'][TR], kind='stable')]
    rk = lambda x: np.argsort(np.argsort(x, kind='stable'), kind='stable').astype(np.float64)

    def cor(x, y):
        x = x - x.mean()
        y = y - y.mean()
        d = math.sqrt(float((x * x).sum() * (y * y).sum()))
        return float((x * y).sum() / d) if d > 0 else 0.0

    with torch.no_grad():
        for s0 in range(0, len(order), 128):
            ix = np.sort(order[s0 : s0 + 128])
            b = cands(ix, hist(ix))
            with ac():
                z = bb.states(b['x'], b['has'], b['hc'], b['ht'], b['hs'], b['hsid'])
                sc, oc, _ = model(b, z)
            m = b['cm'].cpu().numpy()
            o_ = oc.float().cpu().numpy()
            s_ = sc.float().cpu().numpy()
            p_ = b['cp'].cpu().numpy()
            t_ = b['ct'].cpu().numpy()
            for i in range(len(ix)):
                mi = m[i]
                k = int(mi.sum())
                rp_ = rk(p_[i, mi])
                tt = t_[i, mi]
                rows.append(
                    (
                        int(TRFID[ix[i]]),
                        k,
                        cor(rp_, rk(-o_[i, mi])) if k >= 3 else 0.0,
                        cor(rp_, rk(-s_[i, mi])) if k >= 3 else 0.0,
                        int(tt.sum()),
                        float((rp_ * tt).sum() / max(tt.sum(), 1) / max(k - 1, 1)),
                    )
                )
    pl.DataFrame(
        rows, schema=['feed_id', 'M', 'rho_order', 'rho_score', 'clicks', 'click_relpos'], orient='row'
    ).write_parquet(OUT / 'ordscore.parquet')
    P('ordscore rows', len(rows))
elif a.mode != 'ft':
    pool = (TR[RP >= a.min_p] if a.min_p > 0 else TR) if a.mode in ('rank', 'ratio') else ALL
    pool = np.setdiff1d(pool, HOLD) if len(HOLD) else pool
    P('training pool', len(pool))
    new = [p_ for n_, p_ in model.named_parameters() if not n_.startswith('bb.')] if a.mode in ('rank', 'ratio') else []
    groups = [{'params': list(bb.parameters()), 'lr': a.lr_backbone or a.lr}] + (
        [{'params': new, 'lr': a.lr}] if new else []
    )
    if a.lora > 0 and a.mode == 'rank':
        for n_, p_ in model.named_parameters():
            p_.requires_grad = '.A.' in n_ or '.B.' in n_ or (a.ft_head and n_.split('.')[0] in ('head', 'wide'))
        tr_ = [p_ for p_ in model.parameters() if p_.requires_grad]
        groups = [{'params': tr_, 'lr': a.lr}]
        P('adapter training: trainable %.3f M' % (sum(p_.numel() for p_ in tr_) / 1e6))
    step, mins = fit(pool, a.epochs, groups, True) if len(pool) and a.epochs > 0 else (0, 0.0)
    P(f'trained {step} steps in {mins:.1f} min; peak GPU mem {gmem():.1f} GiB')

    def merged_state():
        sd = model.state_dict()
        out = {}
        for k, v in sd.items():
            if k.endswith('.A.weight') or k.endswith('.B.weight'):
                continue
            if '.lin.' in k:
                base = k.replace('.lin.', '.')
                pre = k[: k.index('.lin.')]
                out[base] = v + sd[pre + '.B.weight'] @ sd[pre + '.A.weight'] if k.endswith('.lin.weight') else v
            else:
                out[k] = v
        return out

    _ew = ema_weights()
    _ew.__enter__()
    if step:
        torch.save({'model': merged_state() if a.lora > 0 else model.state_dict(), 'args': vars(a)}, OUT / 'ckpt.pt')
    if a.mode in ('rank', 'ratio'):
        if len(HOLD):
            hn = float(feeds_ndcg(HOLD[:256] if a.smoke else HOLD).mean())
            P(f'FINAL hold-out NDCG (last step) {hn:.5f}')
            if a.select == 'hold' and (OUT / 'ckpt_hold.pt').exists():
                ck = torch.load(OUT / 'ckpt_hold.pt', map_location=dev)
                if ck.get('step', -1) > 0:
                    model.load_state_dict(ck['model'])
                    P('scoring with the best hold-out checkpoint, step', ck['step'])
        sv = score(VAS(), len(vcode))
        P(f'FINAL val NDCG {val_ndcg(sv):.5f}')
        save_val(sv)
        if XT is not None:
            cv = np.isin(VAL['feed_id'].astype(np.int64), XT['feed_id'].to_numpy())
            P(
                f'FINAL val NDCG on feeds WITH recovered history {val_ndcg(sv, cv):.5f} (n={int((cv & vkeep).sum())}) | without {val_ndcg(sv, ~cv):.5f}'
            )
        if a.score_test and TEST is not None:
            save_test(score(TE, int(TEST['M'].sum())))
else:
    state0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sv0 = score(VA, len(vcode))
    P(f'before fine-tuning: val NDCG {val_ndcg(sv0):.5f}')
    vu = np.where(VAL['uid'] == 0, -VAL['feed_id'].astype(np.int64), VAL['uid'].astype(np.int64))
    uu = np.unique(vu)
    fo = dict(zip(uu.tolist(), np.random.default_rng(a.seed + 77).integers(0, a.folds, len(uu)).tolist()))
    fold = np.array([fo[u] for u in vu.tolist()])
    oof = np.zeros(len(vcode), np.float32)
    tst = None
    for k in range(a.folds):
        model.load_state_dict(state0)
        if a.lora > 0:
            for n_, p_ in model.named_parameters():
                p_.requires_grad = '.A.' in n_ or '.B.' in n_ or (a.ft_head and n_.split('.')[0] in ('head', 'wide'))
        tr = [p_ for p_ in model.parameters() if p_.requires_grad]
        step, mins = fit(VA[fold != k], a.ft_epochs, [{'params': tr, 'lr': a.ft_lr}], False)
        sv = score(VA, len(vcode))
        mk = (fold == k)[vcode]
        oof[mk] = sv[mk]
        P(
            f'fold {k}: {step} steps, trainable {sum(p_.numel() for p_ in tr) / 1e6:.2f} M | held-out NDCG {val_ndcg(sv0, fold == k):.5f} -> {val_ndcg(sv, fold == k):.5f} | in-fold {val_ndcg(sv0, fold != k):.5f} -> {val_ndcg(sv, fold != k):.5f}'
        )
        if a.score_test and TEST is not None:
            st = score(TE, int(TEST['M'].sum()))
            tst = st if tst is None else tst + st
    P(f'OOF val NDCG {val_ndcg(oof):.5f} (before {val_ndcg(sv0):.5f})')
    save_val(oof)
    if tst is not None:
        save_test(tst / a.folds)
P(f'done [{time.time() - t00:.0f}s total]')
