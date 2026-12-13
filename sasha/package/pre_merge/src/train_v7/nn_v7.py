# v7 NN: candidate -> history target attention + explicit cosine sims; listwise softmax on TRAIN feeds,
# train-only nuisance (prod position bucket, distance-to-end bucket) added to the logit and dropped at inference.
# GPU-resident data. Usage: python nn_v7.py --tag a1 [--epochs 1] ...
import os, sys, time, json, math, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, EMB, EMB_N, ndcg_feeds, feed_index

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--epochs', type=float, default=1.0)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--wd', type=float, default=0.01)
ap.add_argument('--d', type=int, default=128)
ap.add_argument('--heads', type=int, default=4)
ap.add_argument('--tok', type=int, default=49152)
ap.add_argument('--maxb', type=int, default=768)
ap.add_argument('--hmax', type=int, default=256)
ap.add_argument('--eval_every', type=int, default=1500)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--nuis', type=int, default=1)
ap.add_argument('--drop_last_click', type=int, default=0)
ap.add_argument('--out', default=os.environ.get('CUP7_OUT', './runs_pre_merge/v7n3'))
ap.add_argument('--max_feeds', type=int, default=0)
args = ap.parse_args()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUT = f'{args.out}/nn_{args.tag}'
os.makedirs(OUT, exist_ok=True)
log = open(f'{OUT}/log.txt', 'a')


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n')
    log.flush()


P('args', vars(args))
t0 = time.time()


def T(x, dt=None):
    x = np.asarray(x)
    t = torch.from_numpy(np.array(x))
    if dt is not None:
        t = t.to(dt)
    return t.to(dev)


def load_part(part):
    d = load(part, mmap=True)
    g = {}
    g['c_off'] = T(d['c_off'], torch.int64)
    g['h_off'] = T(d['h_off'], torch.int64)
    g['c_eidx'] = T(d['c_eidx'])
    g['c_cat'] = T(d['c_cat'].astype(np.uint8))
    g['c_f'] = T(d['c_f'], torch.float16)
    g['h_eidx'] = T(d['h_eidx'])
    g['h_cat'] = T(d['h_cat'].astype(np.uint8))
    g['h_et'] = T(d['h_et'].astype(np.uint8))
    g['h_es'] = T(d['h_es'].astype(np.uint8))
    g['uemb'] = T(d['uemb'])
    if 'c_tgt' in d:
        g['c_tgt'] = T(d['c_tgt'])
    if 'c_pos' in d:
        g['c_pos'] = T(d['c_pos'])
    g['F'] = len(d['c_off']) - 1
    g['L'] = torch.diff(g['c_off'])
    g['H'] = torch.diff(g['h_off'])
    # embedding table
    mm = np.memmap(EMB[part], np.int8, 'r', shape=(EMB_N[part], 128))
    tab = torch.empty((EMB_N[part] + 1, 128), dtype=torch.int8, device=dev)
    ch = 4_000_000
    NE = EMB_N[part]
    for i in range(0, NE, ch):
        j = min(i + ch, NE)
        tab[i:j] = torch.from_numpy(np.array(mm[i:j])).to(dev)
    tab[-1] = 0  # idx -1 -> last row (zeros)
    g['tab'] = tab
    return g


tr = load_part('train')
P(
    'train on gpu',
    round(time.time() - t0, 1),
    's, mem',
    (torch.cuda.memory_allocated() // 2**20 if dev.type == 'cuda' else 0),
    'MiB',
)
va = load_part('val')
te = load_part('test')
P(
    'val/test on gpu',
    round(time.time() - t0, 1),
    'mem',
    (torch.cuda.memory_allocated() // 2**20 if dev.type == 'cuda' else 0),
)

# nuisance buckets for train: pos bucket, distance-to-end (by pos rank within feed)
with torch.no_grad():
    fi = torch.repeat_interleave(torch.arange(tr['F'], device=dev), tr['L'])
    key = fi * 4096 + tr['c_pos'].to(torch.int64).clamp(0, 4095)
    order = torch.argsort(key)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=dev) - torch.repeat_interleave(tr['c_off'][:-1], tr['L'])
    endd = (tr['L'][fi] - 1 - rank).clamp(0, 31).to(torch.uint8)
    p = tr['c_pos'].to(torch.float32)
    pb = torch.where(p < 32, p, 32 + torch.floor(torch.log2(p.clamp(min=32) / 32) * 8)).clamp(0, 63).to(torch.uint8)
    tr['endb'] = endd
    tr['posb'] = pb
    if args.drop_last_click:
        # mark last click in feed (max pos among clicked) -> excluded from positives
        tg = tr['c_tgt'].to(torch.int64)
        kc = torch.where(tg > 0, rank, torch.full_like(rank, -1))
        mx = torch.full((tr['F'],), -1, device=dev, dtype=torch.int64).scatter_reduce(0, fi, kc, 'amax')
        is_last = (tg > 0) & (rank == mx[fi])
        tr['c_tgt_eff'] = torch.where(is_last, torch.zeros_like(tr['c_tgt']), tr['c_tgt'])
    del fi, key, order, rank, p
(torch.cuda.empty_cache() if dev.type == 'cuda' else None)
P('nuisance ready', round(time.time() - t0, 1))


def make_batches(g, feeds, shuffle, rng):
    L = g['L'][feeds].cpu().numpy()
    noise = rng.random(len(feeds)) if shuffle else np.zeros(len(feeds))
    o = np.lexsort((noise, L))
    fs = feeds[o]
    Ls = L[o]
    batches = []
    i = 0
    n = len(fs)
    while i < n:
        j = i
        mx = 0
        while j < n and (j - i) < args.maxb:
            mx2 = max(mx, Ls[j])
            if (j - i + 1) * mx2 > args.tok and j > i:
                break
            mx = mx2
            j += 1
        batches.append(fs[i:j])
        i = j
    if shuffle:
        rng.shuffle(batches)
    return batches


def gather(g, fb, train):
    fb_t = torch.as_tensor(fb, device=dev)
    co = g['c_off'][fb_t]
    L = g['L'][fb_t]
    Lm = int(L.max())
    ar = torch.arange(Lm, device=dev)
    cm = ar[None, :] < L[:, None]
    ci = torch.where(cm, co[:, None] + ar[None, :], torch.zeros_like(ar)[None, :])
    ho = g['h_off'][fb_t]
    H = g['H'][fb_t].clamp(max=args.hmax)
    Hm = max(int(H.max()), 1)
    arh = torch.arange(Hm, device=dev)
    hm = arh[None, :] < H[:, None]
    hi = torch.where(hm, ho[:, None] + arh[None, :], torch.zeros_like(arh)[None, :])
    b = dict(cm=cm, ci=ci, hm=hm, fb=fb_t)
    tab = g['tab']
    ce = g['c_eidx'][ci]
    ce = torch.where(ce < 0, torch.full_like(ce, tab.shape[0] - 1), ce)
    he = g['h_eidx'][hi]
    he = torch.where(he < 0, torch.full_like(he, tab.shape[0] - 1), he)
    b['cemb'] = tab[ce]
    b['hemb'] = tab[he]
    b['ccat'] = g['c_cat'][ci].long()
    b['cf'] = g['c_f'][ci]
    b['hcat'] = g['h_cat'][hi].long()
    b['het'] = g['h_et'][hi].long()
    b['hes'] = g['h_es'][hi].long()
    b['uemb'] = g['uemb'][fb_t]
    if train:
        tg = g['c_tgt_eff'] if 'c_tgt_eff' in g else g['c_tgt']
        b['tgt'] = torch.where(cm, tg[ci].float(), torch.zeros(1, device=dev))
        b['posb'] = g['posb'][ci].long()
        b['endb'] = g['endb'][ci].long()
    return b


class Net(nn.Module):
    def __init__(s, d, heads):
        super().__init__()
        s.item_proj = nn.Linear(128, d)
        s.cat = nn.Embedding(64, d)
        s.et = nn.Embedding(16, d)
        s.es = nn.Embedding(32, d)
        s.rec = nn.Embedding(257, d)
        s.fm = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        s.u_proj = nn.Linear(128, d)
        s.hln = nn.LayerNorm(d)
        s.cln = nn.LayerNorm(d)
        s.null = nn.Parameter(torch.zeros(1, 1, d))
        s.att = nn.MultiheadAttention(d, heads, batch_first=True)
        s.sim_mlp = nn.Sequential(nn.Linear(12, d), nn.GELU())
        s.head = nn.Sequential(nn.Linear(7 * d, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))
        s.posb = nn.Embedding(64, 1)
        s.endb = nn.Embedding(32, 1)
        nn.init.zeros_(s.posb.weight)
        nn.init.zeros_(s.endb.weight)

    def forward(s, b):
        cm, hm = b['cm'], b['hm']
        ce = b['cemb'].float() / 256.0
        he = b['hemb'].float() / 256.0
        u = b['uemb'].float() / 256.0
        # explicit cosine sims
        cn = Fn.normalize(ce, dim=-1)
        hn = Fn.normalize(he, dim=-1)
        un = Fn.normalize(u, dim=-1)
        S = torch.einsum('bld,bhd->blh', cn, hn)
        hmf = hm[:, None, :].float()
        Hn = hm.sum(1).clamp(min=1).float()[:, None]
        smax = torch.where(hm[:, None, :], S, torch.full_like(S, -2.0)).max(-1).values
        smean = (S * hmf).sum(-1) / Hn
        m10 = hm.clone()
        m10[:, 10:] = False
        s10 = (S * m10[:, None, :].float()).sum(-1) / m10.sum(1).clamp(min=1).float()[:, None]
        s1 = S[:, :, 0] * hm[:, :1].float()
        same = (b['ccat'][:, :, None] == b['hcat'][:, None, :]) & hm[:, None, :]
        csh = same.float().sum(-1) / Hn
        c10 = (same & m10[:, None, :]).float().sum(-1) / 10.0
        nv = (b['het'] != 1) & hm
        snv = torch.where(nv[:, None, :], S, torch.full_like(S, -2.0)).max(-1).values
        ucos = torch.einsum('bld,bd->bl', cn, un)
        anyh = (hm.sum(1) > 0).float()[:, None].expand_as(smax)
        k5 = min(5, S.shape[-1])
        top5 = torch.where(hm[:, None, :], S, torch.full_like(S, -2.0)).topk(k5, -1).values.mean(-1)
        sims = torch.stack([smax, smean, s10, s1, csh, c10, snv, ucos, anyh, top5, smax - smean, s10 - smean], -1)
        # tokens
        ctok = s.item_proj(ce) + s.cat(b['ccat'])
        f = b['cf'].float()
        ctok = s.cln(ctok + s.fm(torch.cat([f, (f == 0).float()], -1)))
        Hm = he.shape[1]
        rec = torch.arange(Hm, device=ce.device).clamp(max=256)
        htok = s.hln(s.item_proj(he) + s.cat(b['hcat']) + s.et(b['het']) + s.es(b['hes']) + s.rec(rec)[None])
        B = htok.shape[0]
        keys = torch.cat([s.null.expand(B, 1, -1), htok], 1)
        kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=ce.device), ~hm], 1)
        ctx, _ = s.att(ctok, keys, keys, key_padding_mask=kpm, need_weights=False)
        uu = s.u_proj(u)[:, None, :].expand_as(ctok)
        hmean = (htok * hm[:, :, None].float()).sum(1) / Hn
        hmean = hmean[:, None, :].expand_as(ctok)
        z = torch.cat([ctok, ctx, ctok * ctx, ctok * uu, ctok * hmean, uu, s.sim_mlp(sims)], -1)
        return s.head(z).squeeze(-1)


model = Net(args.d, args.heads).to(dev)
P('params', sum(p.numel() for p in model.parameters()))
rng = np.random.default_rng(args.seed)
all_feeds = np.arange(tr['F'])
if args.max_feeds:
    all_feeds = rng.choice(all_feeds, args.max_feeds, replace=False)
ep_batches = make_batches(tr, all_feeds, True, rng)
steps_per_ep = len(ep_batches)
total = int(steps_per_ep * args.epochs)
P('steps/epoch', steps_per_ep, 'total', total)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
warm = 300
sched = torch.optim.lr_scheduler.LambdaLR(
    opt,
    lambda st: min(1.0, (st + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(st, total) / max(total, 1)))),
)

vfeeds = np.arange(va['F'])
tfeeds = np.arange(te['F'])
vb = make_batches(va, vfeeds, False, rng)
tb = make_batches(te, tfeeds, False, rng)
vd = load('val', ['c_off', 'c_tgt', 'ts'], mmap=False)
vday = (((vd['ts'].astype(np.int64) + 3 * 3600) // 86400) != ((vd['ts'].min() + 3 * 3600) // 86400)).astype(int)


def predict(g, batches):
    model.eval()
    out = torch.zeros(int(g['c_off'][-1]), device=dev)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for fb in batches:
            b = gather(g, fb, False)
            s = model(b).float()
            out[b['ci'][b['cm']]] = s[b['cm']]
    model.train()
    return out.cpu().numpy()


def evaluate(tagx):
    sv = predict(va, vb)
    per = ndcg_feeds(sv, vd['c_tgt'], vd['c_off'], return_per_feed=True)
    P(
        f'[eval {tagx}] val NDCG {np.nanmean(per):.5f} d1 {np.nanmean(per[vday == 0]):.5f} d2 {np.nanmean(per[vday == 1]):.5f}  t={time.time() - t0:.0f}s'
    )
    return sv, float(np.nanmean(per))


step = 0
best = -1
model.train()
ema = None
ep = 0
while step < total:
    if ep > 0:
        ep_batches = make_batches(tr, all_feeds, True, rng)
    for fb in ep_batches:
        if step >= total:
            break
        b = gather(tr, fb, True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            s = model(b).float()
        if args.nuis:
            s = s + model.posb(b['posb']).squeeze(-1) + model.endb(b['endb']).squeeze(-1)
        s = s.masked_fill(~b['cm'], -1e4)
        lp = torch.log_softmax(s, 1)
        tg = b['tgt']
        nc = tg.sum(1)
        ok = nc > 0
        loss = (-(lp * tg).sum(1)[ok] / nc[ok]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        ema = loss.item() if ema is None else 0.99 * ema + 0.01 * loss.item()
        if step % 200 == 0:
            P(
                f'step {step}/{total} loss {ema:.4f} lr {sched.get_last_lr()[0]:.2e} t={time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() // 2**20}MiB'
            )
        if step % args.eval_every == 0:
            sv, sc = evaluate(f's{step}')
            torch.save(model.state_dict(), f'{OUT}/model.pt')
            np.save(f'{OUT}/val_last.npy', sv.astype(np.float32))
            np.save(f'{OUT}/test_last.npy', predict(te, tb).astype(np.float32))
            json.dump(dict(step=step, val=sc), open(f'{OUT}/last.json', 'w'))
    ep += 1
sv, sc = evaluate('final')
st = predict(te, tb)
np.save(f'{OUT}/val.npy', sv.astype(np.float32))
np.save(f'{OUT}/test.npy', st.astype(np.float32))
torch.save(model.state_dict(), f'{OUT}/model.pt')
json.dump(dict(args=vars(args), val=sc, steps=step), open(f'{OUT}/meta.json', 'w'))
P('done', round(time.time() - t0, 1))
