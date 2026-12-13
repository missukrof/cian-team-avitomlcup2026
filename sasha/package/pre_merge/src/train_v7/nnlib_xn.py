# shared NN library (extracted from nn_v7.py); set nnlib.args / nnlib.dev before use
import os, sys, time, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, EMB, EMB_N, ndcg_feeds, feed_index

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class _A:
    pass


args = _A()
args.tok = 49152
args.maxb = 768
args.hmax = 256
args.xneg = 0
args.xneg_f2 = 0
_DEF_DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
STORE = {'data': _DEF_DEV, 'tab': _DEF_DEV}  # where arrays / embedding table live ("cuda" or "cpu")
XF = {'on': False, 'dir': os.environ.get('CUP7_XF', './tmp/cup7/xf')}
IS = {'on': False, 'dir': os.environ.get('CUP7_IS', './tmp/cup7/istat')}
FXN = {'on': False, 'dir': os.environ.get('CUP7_FXN', './tmp/cup7/fx')}
HS = {
    'on': 0,
    'dir': os.environ.get('CUP7_HS', './tmp/cup7/hstat'),
    'dir2': os.environ.get('CUP7_HS2', './tmp/cup7/hstat2'),
}


def T(x, dt=None):
    if STORE['data'] == 'mmap':  # zero-copy view of a memmap (shared page cache, e.g. /dev/shm)
        if dt is None or torch.from_numpy(np.empty(0, x.dtype)).dtype == dt:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                return torch.from_numpy(x)
        return torch.from_numpy(np.array(x)).to(dt)
    x = np.asarray(x)
    t = torch.from_numpy(np.array(x))
    if dt is not None:
        t = t.to(dt)
    return t.to(STORE['data'])


def load_part(part, with_ids=False):
    d = load(part, mmap=True)
    g = {}
    if with_ids:
        g['c_item'] = T(d['c_item'])
        g['h_item'] = T(d['h_item'])
    g['c_off'] = T(d['c_off'], torch.int64)
    g['h_off'] = T(d['h_off'], torch.int64)
    mm = STORE['data'] == 'mmap'
    g['c_eidx'] = T(d['c_eidx'])
    g['c_cat'] = T(d['c_cat']) if mm else T(d['c_cat'].astype(np.uint8))
    g['c_f'] = T(d['c_f']) if mm else T(d['c_f'], torch.float16)
    g['h_eidx'] = T(d['h_eidx'])
    g['h_cat'] = T(d['h_cat']) if mm else T(d['h_cat'].astype(np.uint8))
    g['h_et'] = T(d['h_et']) if mm else T(d['h_et'].astype(np.uint8))
    g['h_es'] = T(d['h_es']) if mm else T(d['h_es'].astype(np.uint8))
    g['uemb'] = T(d['uemb'])
    if XF['on']:
        xf = np.load(f'{XF["dir"]}/{part}_xf.npy', mmap_mode='r')
        g['xf'] = T(xf) if STORE['data'] == 'mmap' else T(xf, torch.float16)
    if HS['on']:
        hsa = np.load(f'{HS["dir2"] if int(HS["on"]) == 2 else HS["dir"]}/{part}_hstat.npy', mmap_mode='r')
        g['hstat'] = T(hsa) if STORE['data'] == 'mmap' else T(hsa, torch.float16)
    if FXN['on']:
        fxa = np.load(f'{FXN["dir"]}/{part}_fx.npy', mmap_mode='r')
        g['fxn'] = T(fxa) if STORE['data'] == 'mmap' else T(fxa, torch.float16)
    if IS['on']:
        ist = np.load(f'{IS["dir"]}/{part}_istat.npy', mmap_mode='r')
        g['istat'] = T(ist) if STORE['data'] == 'mmap' else T(ist, torch.float16)
    if 'c_tgt' in d:
        g['c_tgt'] = T(d['c_tgt'])
    if 'c_pos' in d:
        g['c_pos'] = T(d['c_pos'])
    g['F'] = len(d['c_off']) - 1
    g['L'] = torch.diff(g['c_off'])
    g['H'] = torch.diff(g['h_off'])
    # embedding table
    mmt = np.memmap(EMB[part], np.int8, 'r', shape=(EMB_N[part], 128))
    if STORE['tab'] == 'mmap':
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            g['tab'] = torch.from_numpy(mmt)  # no zero row: idx -1 is clamped to 0 and masked by eidx<0 later
        g['tab_zero_last'] = False
        return g
    mm = mmt
    tab = torch.empty((EMB_N[part] + 1, 128), dtype=torch.int8, device=STORE['tab'])
    ch = 4_000_000
    NE = EMB_N[part]
    for i in range(0, NE, ch):
        j = min(i + ch, NE)
        tab[i:j] = torch.from_numpy(np.array(mm[i:j])).to(STORE['tab'])
    tab[-1] = 0  # idx -1 -> last row (zeros)
    g['tab'] = tab
    return g


def build_xpool(g, part='train'):
    """rows grouped by (MSK day, category) for swapped negatives: g['xpool'] row ids, g['xoff'] group offsets, g['fday'] day per feed"""
    d = load(part, ['ts', 'c_cat', 'c_off'], mmap=True)
    ts = np.asarray(d['ts']).astype(np.int64)
    day = (ts + 3 * 3600) // 86400
    day -= day.min()
    ND = int(day.max()) + 1
    Lnp = np.diff(np.asarray(d['c_off']))
    key = np.repeat((day * 64).astype(np.int16), Lnp) + np.asarray(d['c_cat']).astype(np.int16)
    order = np.argsort(key, kind='stable').astype(np.int32)
    xoff = np.r_[0, np.cumsum(np.bincount(key, minlength=ND * 64 + 1))].astype(np.int64)
    sd = g['c_off'].device
    g['xpool'] = torch.from_numpy(order).to(sd)
    g['xoff'] = torch.from_numpy(xoff).to(sd)
    g['fday'] = torch.from_numpy(day.astype(np.int16)).to(sd)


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
    sd = g['c_off'].device
    fb_t = torch.as_tensor(fb, device=sd)
    co = g['c_off'][fb_t]
    L = g['L'][fb_t]
    Lm = int(L.max())
    ar = torch.arange(Lm, device=sd)
    cm = ar[None, :] < L[:, None]
    ci = torch.where(cm, co[:, None] + ar[None, :], torch.zeros_like(ar)[None, :])
    K = int(getattr(args, 'xneg', 0)) if (train and 'xpool' in g) else 0
    if K > 0:
        # "swapped" negatives: K items of the same category shown the same day in OTHER feeds (item-level inputs from the source row,
        # personal f1..f3 from a random real candidate of this feed = donor)
        Bn = len(fb_t)
        dpos = torch.minimum((torch.rand(Bn, K, device=sd) * L[:, None]).long(), L[:, None] - 1)
        di = co[:, None] + dpos
        gk = g['fday'][fb_t].long()[:, None] * 64 + g['c_cat'][di].long()
        lo = g['xoff'][gk]
        nn_ = g['xoff'][gk + 1] - lo
        xi = g['xpool'][lo + torch.minimum((torch.rand(Bn, K, device=sd) * nn_).long(), nn_ - 1)].long()
        xe = g['c_eidx'][xi].long()
        dup = ((xe[:, :, None] == g['c_eidx'][ci].long()[:, None, :]) & cm[:, None, :]).any(-1)
        xm = ~dup
        ci = torch.cat([ci, xi], 1)
        cm = torch.cat([cm, xm], 1)
    ho = g['h_off'][fb_t]
    H = g['H'][fb_t].clamp(max=args.hmax)
    Hm = max(int(H.max()), 1)
    arh = torch.arange(Hm, device=sd)
    hm = arh[None, :] < H[:, None]
    hi = torch.where(hm, ho[:, None] + arh[None, :], torch.zeros_like(arh)[None, :])
    tab = g['tab']
    td = tab.device
    zl = g.get('tab_zero_last', True)
    ce0 = g['c_eidx'][ci].long()
    he0 = g['h_eidx'][hi].long()
    if zl:
        ce = torch.where(ce0 < 0, torch.full_like(ce0, tab.shape[0] - 1), ce0)
        he = torch.where(he0 < 0, torch.full_like(he0, tab.shape[0] - 1), he0)
    else:
        ce = ce0.clamp(min=0)
        he = he0.clamp(min=0)
    b = dict(cm=cm, ci=ci, hm=hm, fb=fb_t)
    b['ccat'] = g['c_cat'][ci].long()
    b['cf'] = g['c_f'][ci]
    b['hcat'] = g['h_cat'][hi].long()
    b['het'] = g['h_et'][hi].long()
    b['hes'] = g['h_es'][hi].long()
    b['uemb'] = g['uemb'][fb_t]
    if 'xf' in g:
        b['xf'] = g['xf'][ci]
    if 'istat' in g:
        b['istat'] = g['istat'][ci]
    if 'fxn' in g:
        b['fx'] = g['fxn'][ci]
    if K > 0:
        xsw = torch.zeros_like(cm)
        xsw[:, Lm:] = xm
        b['xsw'] = xsw
        b['cf'][:, Lm:, :3] = g['c_f'][di][:, :, :3]
        if (
            int(getattr(args, 'xneg_f2', 0)) == 1
        ):  # personal f2 unknown for a swapped item -> zero (the net has an is-zero flag)
            b['cf'][:, Lm:, 1] = 0
        if 'fxn' in g:
            b['fx'][:, Lm:, :11] = 0
            b['fx'][:, Lm:, 11:] = -1
        if 'xf' in g:
            b['xf'][:, Lm:, 10:12] = g['xf'][di][:, :, 10:12]
    if 'hstat' in g:
        b['hstat'] = g['hstat'][ci]
    if 'idmap' in g:
        nid = g['n_ids']
        cx = g['idmap'][g['c_item'][ci].long()].long()
        hx = g['idmap'][g['h_item'][hi].long()].long()
        b['cidx'] = torch.where(cx < 0, torch.full_like(cx, nid), cx)
        b['hidx'] = torch.where(hx < 0, torch.full_like(hx, nid), hx)
    if train and 'rk' in g:
        b['rk'] = g['rk'][ci].long()
        if K > 0:
            b['rk'][:, Lm:] = 32000
    if train:
        tg = g['c_tgt_eff'] if 'c_tgt_eff' in g else g['c_tgt']
        b['tgt'] = torch.where(cm, tg[ci].float(), torch.zeros(1, device=sd))
        if K > 0:
            b['tgt'][:, Lm:] = 0
        b['posb'] = g['posb'][ci].long()
        b['endb'] = g['endb'][ci].long()
    if sd.type != 'cuda':
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
    cemb = tab[ce.to(td)]
    hemb = tab[he.to(td)]
    if not zl:
        cemb = cemb * (ce0 >= 0).to(td)[..., None].to(cemb.dtype)
        hemb = hemb * (he0 >= 0).to(td)[..., None].to(hemb.dtype)
    b['cemb'] = cemb.to(dev)
    b['hemb'] = hemb.to(dev)
    return b


def prefetch(g, batches, train, depth=3):
    """yield gather() results computed in a background thread"""
    import threading, queue

    q = queue.Queue(maxsize=depth)

    def work():
        for fb in batches:
            q.put((fb, gather(g, fb, train)))
        q.put(None)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    while True:
        it = q.get()
        if it is None:
            break
        yield it


class Net(nn.Module):
    def __init__(
        s, d, heads, n_ids=0, d_id=24, cset=0, hself=0, xf=0, dom=0, istat=0, aux=0, drop=0.0, fx=0, sims2=0, ca2=0
    ):
        super().__init__()
        s.fx = fx
        s.sims2 = sims2
        s.ca2 = ca2
        if sims2:
            s.sim2_mlp = nn.Sequential(nn.Linear(14, d), nn.GELU())
        if ca2:
            s.ca2_ln = nn.LayerNorm(d)
            s.ca2_att = nn.MultiheadAttention(d, heads, batch_first=True, dropout=drop)
            s.ca2_ffln = nn.LayerNorm(d)
            s.ca2_ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        if fx:
            s.fxm = nn.Sequential(nn.Linear(fx, d), nn.GELU(), nn.Linear(d, d))
        s.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()
        s.xf = xf
        s.dom = dom
        s.istat = istat
        if istat:
            s.ism = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
        if dom:
            s.dom_emb = nn.Embedding(2, d)
            nn.init.zeros_(s.dom_emb.weight)
        if xf:
            s.xfm = nn.Sequential(nn.Linear(13, d), nn.GELU(), nn.Linear(d, d))
        s.n_ids = n_ids
        s.cset = cset
        s.hself = hself
        if hself:
            s.henc = nn.TransformerEncoderLayer(
                d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True, norm_first=True
            )
        if cset:
            s.catt = nn.MultiheadAttention(d, heads, batch_first=True)
            s.cset_ln = nn.LayerNorm(d)
        if cset >= 2:
            s.cblocks = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True, norm_first=True
                    )
                    for _ in range(cset - 1)
                ]
            )
        if n_ids > 0:
            s.iemb = nn.Embedding(n_ids + 1, d_id)
            nn.init.normal_(s.iemb.weight, std=0.02)
            with torch.no_grad():
                s.iemb.weight[n_ids] = 0
            s.iproj = nn.Linear(d_id, d)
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
        s.att = nn.MultiheadAttention(d, heads, batch_first=True, dropout=drop)
        s.sim_mlp = nn.Sequential(nn.Linear(12, d), nn.GELU())
        s.head = nn.Sequential(
            nn.Linear(7 * d, 256),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(128, 1),
        )
        s.posb = nn.Embedding(64, 1)
        s.endb = nn.Embedding(32, 1)
        nn.init.zeros_(s.posb.weight)
        nn.init.zeros_(s.endb.weight)
        if aux:
            s.aux_head = nn.Sequential(nn.Linear(7 * d, 128), nn.GELU(), nn.Linear(128, 1))
        s.last_z = None

    def forward(s, b):
        cm, hm = b['cm'], b['hm']
        ce = b['cemb'].float() / 256.0
        he = b['hemb'].float() / 256.0
        u = b['uemb'].float() / 256.0
        # explicit cosine sims (always fp32: bf16/fp16 rounding destroys fine similarity differences)
        with torch.autocast('cuda', enabled=False):
            cn = Fn.normalize(ce, dim=-1)
            hn = Fn.normalize(he, dim=-1)
            un = Fn.normalize(u, dim=-1)
            S = torch.einsum('bld,bhd->blh', cn, hn)
            ucos = torch.einsum('bld,bd->bl', cn, un)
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
        anyh = (hm.sum(1) > 0).float()[:, None].expand_as(smax)
        k5 = min(5, S.shape[-1])
        top5 = torch.where(hm[:, None, :], S, torch.full_like(S, -2.0)).topk(k5, -1).values.mean(-1)
        sims = torch.stack(
            [smax, smean, s10, s1, csh, c10, snv, ucos, anyh, top5, smax - smean, s10 - smean], -1
        ).float()
        if s.sims2:
            with torch.autocast('cuda', enabled=False):
                Hm_ = S.shape[-1]
                ar_ = torch.arange(Hm_, device=S.device, dtype=torch.float32)
                negS = torch.full_like(S, -2.0)
                feats2 = []
                for hl in (3.0, 10.0, 30.0):
                    w = (0.5 ** (ar_ / hl))[None, None, :] * hmf
                    feats2.append((S * w).sum(-1) / w.sum(-1).clamp(min=1e-6))
                m3 = hm.clone()
                m3[:, 3:] = False
                feats2.append(torch.where(m3[:, None, :], S, negS).max(-1).values)  # max over last 3
                k3 = min(3, Hm_)
                feats2.append(torch.where(hm[:, None, :], S, negS).topk(k3, -1).values.mean(-1))
                feats2.append(torch.where(same, S, negS).max(-1).values)  # max over same-category history
                feats2.append(((S > 0.9) & hm[:, None, :]).float().sum(-1) / 10.0)  # near-duplicates in history
                feats2.append(((S > 0.95) & hm[:, None, :]).float().sum(-1) / 10.0)
                for ets in ((2,), (3,), (4,), (5, 6), (7, 8, 9, 10)):
                    me = torch.zeros_like(hm)
                    for e_ in ets:
                        me = me | (b['het'] == e_)
                    me = me & hm
                    feats2.append(torch.where(me[:, None, :], S, negS).max(-1).values)
                fi_rank = torch.zeros_like(ucos)
                feats2.append(fi_rank)
                sims2 = torch.stack(feats2, -1).float()
        # tokens
        ctok = s.item_proj(ce) + s.cat(b['ccat'])
        if s.n_ids > 0 and 'cidx' in b:
            ctok = ctok + s.iproj(s.iemb(b['cidx']))
        f = b['cf'].float()
        if s.xf and 'xf' in b:
            x = b['xf'].float()
            cnt = torch.log1p(x[..., :8].clamp(min=0))
            nx = torch.where(x[..., 8:10] > 50, torch.full_like(x[..., 8:10], -1.0), x[..., 8:10])
            anyn = (x[..., 8:9] < 50).float()
            xin = torch.cat([cnt, nx, x[..., 10:12] / 72.0, anyn], -1)
            ctok = ctok + s.xfm(xin)
        if s.istat and 'istat' in b:
            ctok = ctok + s.ism(b['istat'].float())
        if s.fx and 'fx' in b:
            ctok = ctok + s.fxm(b['fx'].float())
        if s.dom:
            ctok = ctok + s.dom_emb.weight[b.get('domain', 1)][None, None, :]
        ctok = s.cln(ctok + s.fm(torch.cat([f, (f == 0).float()], -1)))
        Hm = he.shape[1]
        rec = torch.arange(Hm, device=ce.device).clamp(max=256)
        hpre = s.item_proj(he) + s.cat(b['hcat']) + s.et(b['het']) + s.es(b['hes']) + s.rec(rec)[None]
        if s.n_ids > 0 and 'hidx' in b:
            hpre = hpre + s.iproj(s.iemb(b['hidx']))
        htok = s.hln(hpre)
        B = htok.shape[0]
        if s.hself:
            allpad = ~hm.any(1)
            hmask = hm.clone()
            hmask[allpad, 0] = True
            htok = s.henc(htok, src_key_padding_mask=~hmask)
        keys = torch.cat([s.null.expand(B, 1, -1), htok], 1)
        kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=ce.device), ~hm], 1)
        ctx, _ = s.att(ctok, keys, keys, key_padding_mask=kpm, need_weights=False)
        uu = s.u_proj(u)[:, None, :].expand_as(ctok)
        hmean = (htok * hm[:, :, None].float()).sum(1) / Hn
        hmean = hmean[:, None, :].expand_as(ctok)
        if s.cset:
            q = s.cset_ln(ctok + ctx)
            cc, _ = s.catt(q, q, q, key_padding_mask=~cm, need_weights=False)
            ctx = ctx + cc
            if s.cset >= 2:
                hcur = ctok + ctx
                for blk in s.cblocks:
                    hcur = blk(hcur, src_key_padding_mask=~cm)
                ctx = hcur - ctok
        if s.ca2:
            q2 = s.ca2_ln(ctok + ctx)
            c2, _ = s.ca2_att(q2, keys, keys, key_padding_mask=kpm, need_weights=False)
            ctx = ctx + c2
            ctx = ctx + s.ca2_ff(s.ca2_ffln(ctok + ctx))
        simf = s.sim_mlp(sims)
        if s.sims2:
            simf = simf + s.sim2_mlp(sims2)
        z = s.drop(torch.cat([ctok, ctx, ctok * ctx, ctok * uu, ctok * hmean, uu, simf], -1))
        s.last_z = z
        return s.head(z).squeeze(-1)


def explicit_sims(b):
    """fp32 similarity features between candidates and history / user: (B, L, 12)"""
    cm, hm = b['cm'], b['hm']
    with torch.autocast('cuda', enabled=False):
        ce = b['cemb'].float()
        he = b['hemb'].float()
        u = b['uemb'].float()
        cn = Fn.normalize(ce, dim=-1)
        hn = Fn.normalize(he, dim=-1)
        un = Fn.normalize(u, dim=-1)
        S = torch.einsum('bld,bhd->blh', cn, hn)
        ucos = torch.einsum('bld,bd->bl', cn, un)
        hmf = hm[:, None, :].float()
        Hn = hm.sum(1).clamp(min=1).float()[:, None]
        neg = torch.full_like(S, -2.0)
        Sm = torch.where(hm[:, None, :], S, neg)
        smax = Sm.max(-1).values
        smean = (S * hmf).sum(-1) / Hn
        m10 = hm.clone()
        m10[:, 10:] = False
        s10 = (S * m10[:, None, :].float()).sum(-1) / m10.sum(1).clamp(min=1).float()[:, None]
        s1 = S[:, :, 0] * hm[:, :1].float()
        same = (b['ccat'][:, :, None] == b['hcat'][:, None, :]) & hm[:, None, :]
        csh = same.float().sum(-1) / Hn
        c10 = (same & m10[:, None, :]).float().sum(-1) / 10.0
        nv = (b['het'] != 1) & hm
        snv = torch.where(nv[:, None, :], S, neg).max(-1).values
        anyh = (hm.sum(1) > 0).float()[:, None].expand_as(smax)
        k5 = min(5, S.shape[-1])
        top5 = Sm.topk(k5, -1).values.mean(-1)
        sims = torch.stack([smax, smean, s10, s1, csh, c10, snv, ucos, anyh, top5, smax - smean, s10 - smean], -1)
    return sims


class LScale(nn.Module):
    def __init__(s, d, init):
        super().__init__()
        s.g = nn.Parameter(torch.full((d,), init))

    def forward(s, x):
        return x * s.g


class EncLayer(nn.Module):
    """pre-norm transformer encoder block with dropout and LayerScale (keeps residual small: fp16-safe)"""

    def __init__(s, d, heads, ffn, drop, ls):
        super().__init__()
        s.ln1 = nn.LayerNorm(d)
        s.sa = nn.MultiheadAttention(d, heads, batch_first=True, dropout=drop)
        s.ln2 = nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, ffn * d), nn.GELU(), nn.Dropout(drop), nn.Linear(ffn * d, d))
        s.dr = nn.Dropout(drop)
        s.g1 = LScale(d, ls)
        s.g2 = LScale(d, ls)

    def forward(s, x, pad):
        h = s.ln1(x)
        x = x + s.dr(s.g1(s.sa(h, h, h, key_padding_mask=pad, need_weights=False)[0]))
        return x + s.dr(s.g2(s.ff(s.ln2(x))))


class DecLayer(nn.Module):
    """candidate decoder block: self-attention over candidates of the feed, cross-attention to history, FFN (pre-norm)"""

    def __init__(s, d, heads, ffn, drop=0.0, ls=1.0):
        super().__init__()
        s.ln1 = nn.LayerNorm(d)
        s.sa = nn.MultiheadAttention(d, heads, batch_first=True, dropout=drop)
        s.ln2 = nn.LayerNorm(d)
        s.ca = nn.MultiheadAttention(d, heads, batch_first=True, dropout=drop)
        s.ln3 = nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, ffn * d), nn.GELU(), nn.Dropout(drop), nn.Linear(ffn * d, d))
        s.dr = nn.Dropout(drop)
        s.g1 = LScale(d, ls)
        s.g2 = LScale(d, ls)
        s.g3 = LScale(d, ls)

    def forward(s, x, cpad, mem, mpad):
        h = s.ln1(x)
        x = x + s.dr(s.g1(s.sa(h, h, h, key_padding_mask=cpad, need_weights=False)[0]))
        h = s.ln2(x)
        x = x + s.dr(s.g2(s.ca(h, mem, mem, key_padding_mask=mpad, need_weights=False)[0]))
        return x + s.dr(s.g3(s.ff(s.ln3(x))))


class Net2(nn.Module):
    """v8: history transformer encoder + candidate set decoder (self-attn over candidates + cross-attn to history)."""

    def __init__(
        s,
        d=256,
        heads=8,
        nh=2,
        nc=2,
        ffn=2,
        istat=0,
        xf=0,
        drop=0.0,
        ls=1.0,
        fx=0,
        headx=0,
        n_ids=0,
        d_id=32,
        ctx=0,
        ordh=0,
        hstat=0,
        frec=0,
        ssl=0,
        popaux=0,
        xh=0,
        **kw,
    ):
        super().__init__()
        s.popaux = popaux
        if (
            popaux
        ):  # content -> popularity (dense aux); predicted stats are fed back as inputs (imputation for cold items)
            s.pop_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))
            s.pop_in = nn.Linear(4, d)
        s.last_pop = None
        s.ssl = ssl
        if ssl:
            s.hmask_tok = nn.Parameter(torch.zeros(1, 1, d))
            nn.init.normal_(s.hmask_tok, std=0.02)
            s.ssl_item = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 128))
            s.ssl_cat = nn.Linear(d, 64)
        s.last_mem = None
        s.hstat = hstat
        s.frec = frec
        if frec:
            s.fmask = nn.Parameter(torch.zeros(1, 1, d))
            s.fhead = nn.Sequential(nn.Linear((7 if headx else 3) * d, 128), nn.GELU(), nn.Linear(128, 5))
        if hstat:
            s.hsm = nn.Sequential(nn.Linear(8 if hstat == 2 else 3, d), nn.GELU(), nn.Linear(d, d))
        s.istat = istat
        s.xf = xf
        s.fx = fx
        s.headx = headx
        s.n_ids = n_ids
        s.ctx = ctx
        s.ordh = ordh
        if ctx:
            s.ctxm = nn.Sequential(nn.Linear(9, d), nn.GELU(), nn.Linear(d, d))
        if ordh:
            s.ohead = nn.Sequential(nn.Linear((7 if headx else 3) * d, 256), nn.GELU(), nn.Linear(256, 1))
        if xh:
            s.xhead = nn.Sequential(
                nn.Linear((7 if headx else 3) * d, 256), nn.GELU(), nn.Linear(256, 1)
            )  # real (prod top) vs swapped
        s.last_feat = None
        if n_ids > 0:
            s.iemb = nn.Embedding(n_ids + 1, d_id)
            nn.init.normal_(s.iemb.weight, std=0.02)
            with torch.no_grad():
                s.iemb.weight[n_ids] = 0
            s.iproj = nn.Linear(d_id, d)
        if fx:
            s.fxm = nn.Sequential(nn.Linear(fx, d), nn.GELU(), nn.Linear(d, d))
        s.in_drop = nn.Dropout(drop)
        s.item_proj = nn.Linear(128, d)
        s.cat = nn.Embedding(64, d)
        s.et = nn.Embedding(16, d)
        s.es = nn.Embedding(32, d)
        s.rec = nn.Embedding(257, d)
        s.fm = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        if istat:
            s.ism = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
        if xf:
            s.xfm = nn.Sequential(nn.Linear(13, d), nn.GELU(), nn.Linear(d, d))
        s.u_proj = nn.Linear(128, d)
        s.sim_in = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        s.null = nn.Parameter(torch.zeros(1, 1, d))
        s.hln = nn.LayerNorm(d)
        s.cln = nn.LayerNorm(d)
        s.oln = nn.LayerNorm(d)
        s.henc = nn.ModuleList([EncLayer(d, heads, ffn, drop, ls) for _ in range(nh)])
        s.dec = nn.ModuleList([DecLayer(d, heads, ffn, drop, ls) for _ in range(nc)])
        s.head = nn.Sequential(nn.Linear((7 if headx else 3) * d, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 1))
        s.posb = nn.Embedding(64, 1)
        s.endb = nn.Embedding(32, 1)
        nn.init.zeros_(s.posb.weight)
        nn.init.zeros_(s.endb.weight)

    def forward(s, b):
        cm, hm = b['cm'], b['hm']
        sims = explicit_sims(b)
        ce = b['cemb'].float() / 256.0
        he = b['hemb'].float() / 256.0
        u = b['uemb'].float() / 256.0
        f = b['cf'].float()
        uu = s.u_proj(u)[:, None, :]
        sf = s.sim_in(sims)
        if s.frec and 'fmask' in b:
            fm_ = b['fmask'][..., None].float()
            fin = f * (1 - fm_)
            c = (
                s.item_proj(ce)
                + s.cat(b['ccat'])
                + s.fm(torch.cat([fin, (fin == 0).float()], -1))
                + sf
                + uu
                + s.fmask * fm_
            )
        else:
            c = s.item_proj(ce) + s.cat(b['ccat']) + s.fm(torch.cat([f, (f == 0).float()], -1)) + sf + uu
        if s.n_ids > 0 and 'cidx' in b:
            c = c + s.iproj(s.iemb(b['cidx']))
        if s.istat and 'istat' in b:
            c = c + s.ism(b['istat'].float())
        if s.xf and 'xf' in b:
            x = b['xf'].float()
            cnt = torch.log1p(x[..., :8].clamp(min=0))
            nx = torch.where(x[..., 8:10] > 50, torch.full_like(x[..., 8:10], -1.0), x[..., 8:10])
            c = c + s.xfm(torch.cat([cnt, nx, x[..., 10:12] / 72.0, (x[..., 8:9] < 50).float()], -1))
        if s.fx and 'fx' in b:
            c = c + s.fxm(b['fx'].float())
        if s.hstat and 'hstat' in b:
            c = c + s.hsm(b['hstat'].float())
        if s.popaux:
            ph = s.pop_mlp(s.item_proj(ce) + s.cat(b['ccat']))
            s.last_pop = ph
            c = c + s.pop_in(ph)
        if s.ctx:
            with torch.autocast('cuda', enabled=False):
                cmf = cm.float()
                Lf = cmf.sum(1, keepdim=True).clamp(min=1)
                samec = ((b['ccat'][:, :, None] == b['ccat'][:, None, :]) & cm[:, None, :]).float().sum(-1)
                ncat = (cmf / samec.clamp(min=1)).sum(1, keepdim=True)
                ff = f.float()
                feats = [samec / Lf, torch.log1p(samec) / 4, (ncat / 20).expand_as(samec)]
                for j in (0, 2, 4):
                    x = ff[..., j]
                    mu = (x * cmf).sum(1, keepdim=True) / Lf
                    r = x.masked_fill(~cm, float('inf')).argsort(1).argsort(1).float() / (Lf - 1).clamp(min=1)
                    feats += [r, x - mu]
                ctxf = torch.stack(feats, -1) * cmf[..., None]
            c = c + s.ctxm(ctxf)
        c = s.in_drop(s.cln(c))
        c0 = c
        Hm = he.shape[1]
        rec = torch.arange(Hm, device=ce.device).clamp(max=256)
        if s.ssl and 'hmsk' in b:
            hk = b['hmsk'][..., None].float()
            hp_ = (
                (s.item_proj(he) + s.cat(b['hcat'])) * (1 - hk)
                + s.hmask_tok * hk
                + s.et(b['het'])
                + s.es(b['hes'])
                + s.rec(rec)[None]
                + uu
            )
        else:
            hp_ = s.item_proj(he) + s.cat(b['hcat']) + s.et(b['het']) + s.es(b['hes']) + s.rec(rec)[None] + uu
        if s.n_ids > 0 and 'hidx' in b:
            hp_ = hp_ + s.iproj(s.iemb(b['hidx']))
        h = s.hln(hp_)
        B = h.shape[0]
        mem = torch.cat([s.null.expand(B, 1, -1), h], 1)
        mpad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=ce.device), ~hm], 1)
        for lyr in s.henc:
            mem = lyr(mem, mpad)
        s.last_mem = mem
        cpad = ~cm
        for lyr in s.dec:
            c = lyr(c, cpad, mem, mpad)
        o = s.oln(c)
        if s.headx:
            hmean = (mem[:, 1:] * hm[:, :, None].float()).sum(1) / hm.sum(1, keepdim=True).clamp(min=1).float()
            hmean = hmean[:, None, :].expand_as(o)
            feat = torch.cat([o, c0, o * c0, o * uu.expand_as(o), c0 * hmean, o * hmean, sf], -1)
        else:
            feat = torch.cat([o, o * uu, sf], -1)
        s.last_feat = feat
        return s.head(feat).squeeze(-1)
