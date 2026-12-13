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
CF = {'on': False, 'dir': os.environ.get('CUP7_CF', './tmp/cup7/cf'), 'n': 18}
CN2 = {
    'on': False,
    'dir': os.environ.get('CUP7_CN2', './tmp/cup7/cnt2'),
}  # item counters by user halves (feat_cnt2.py): train - one set, val/test - two sets (a, b)
TCH = {
    'on': False,
    'path': os.environ.get('CUP7_TCH', './tmp/cup7/teacher/train_teacher.npy'),
}  # distillation: mean per-feed-centred logits of the teacher nets on the train rows
PRND = {
    'on': False,
    'path': os.environ.get('CUP7_PRND', './tmp/cup7/prand/train_prand.npy'),
}  # per train feed: probability that the feed was shown in random order
FXG = {
    'on': False
}  # per-feed geometry of the other-showings block (feat_fx_anch.py): 8 visible shares of the future / past offset buckets, file <CUP7_FXN>/<part>_fxg.npy
HP = {
    'on': False,
    'dir': os.environ.get('CUP7_HP', './tmp/cup7/hpop'),
}  # popularity of history items (feat_hpop.py), table by embedding index
A5 = {
    'on': False,
    'dir': os.environ.get('CUP7_A5', './tmp/cup7/auxf5'),
}  # auxiliary target "f5 rises by the next appearance" (feat_auxf5.py), train only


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
    if CF['on']:
        cfa = np.load(f'{CF["dir"]}/{part}_cf.npy', mmap_mode='r')
        g['cfk'] = T(cfa) if STORE['data'] == 'mmap' else T(cfa, torch.float16)
    if IS['on']:
        ist = np.load(f'{IS["dir"]}/{part}_istat.npy', mmap_mode='r')
        g['istat'] = T(ist) if STORE['data'] == 'mmap' else T(ist, torch.float16)
    if CN2['on']:
        _ld = lambda nm: (lambda x: T(x) if STORE['data'] == 'mmap' else T(x, torch.float16))(
            np.load(f'{CN2["dir"]}/{nm}.npy', mmap_mode='r')
        )
        if part == 'train':
            g['cnt2'] = _ld('train_cnt2')
        else:
            g['cnt2'] = _ld(f'{part}_cnt2a')
            g['cnt2b'] = _ld(f'{part}_cnt2b')
    if HP['on']:
        hpa = np.load(f'{HP["dir"]}/{part}_hpop.npy', mmap_mode='r')
        g['hpop'] = T(hpa) if STORE['data'] == 'mmap' else T(hpa, torch.float16)
    if TCH['on'] and part == 'train':
        g['tch'] = T(np.load(TCH['path'], mmap_mode='r'))
    if PRND['on'] and part == 'train':
        g['prand'] = T(np.load(PRND['path']).astype(np.float32))
    if FXG['on']:
        g['fxg'] = T(np.load(f'{FXN["dir"]}/{part}_fxg.npy').astype(np.float32))
    if A5['on'] and part == 'train':
        if int(A5['on']) & 1:
            g['a5c'] = T(np.load(f'{A5["dir"]}/train_a5c.npy', mmap_mode='r'))
            g['a5g'] = T(np.load(f'{A5["dir"]}/train_a5g.npy', mmap_mode='r'))
        if int(A5['on']) & 2:
            g['a6y'] = T(np.load(f'{A5["dir"]}/train_a6y.npy', mmap_mode='r'))
            g['a6w'] = T(np.load(f'{A5["dir"]}/train_a6w.npy', mmap_mode='r'))
        if int(A5['on']) & 8:
            g['a9y'] = T(np.load(f'{A5["dir"]}/train_a9y.npy', mmap_mode='r'))
            g['a9w'] = T(np.load(f'{A5["dir"]}/train_a9w.npy', mmap_mode='r'))
        if int(A5['on']) & 4:
            g['a7c'] = T(np.load(f'{A5["dir"]}/train_a7c.npy', mmap_mode='r'))
            g['a7g'] = T(np.load(f'{A5["dir"]}/train_a7g.npy', mmap_mode='r'))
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
    if 'c_perm' in g:  # pseudo-feeds: rows of a feed are taken through an indirection (subset inference)
        ci = torch.where(cm, g['c_perm'][ci], torch.zeros_like(ci))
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
    if 'cnt2' in g:
        b['cnt2'] = g['cnt2'][ci]
        if 'cnt2b' in g:
            b['cnt2b'] = g['cnt2b'][ci]
    if 'cfk' in g:
        b['cfk'] = g['cfk'][ci]
        if K > 0:
            b['cfk'][:, Lm:] = 0
    if 'hpop' in g:
        b['hpop'] = g['hpop'][torch.where(he0 < 0, torch.full_like(he0, g['hpop'].shape[0] - 1), he0)]
    if train and 'tch' in g:
        b['tch'] = g['tch'][ci]
    if train and 'prand' in g:
        b['prand'] = g['prand'][fb_t]
    if 'fxg' in g:
        b['fxg'] = g['fxg'][fb_t]
    if train and 'a5c' in g:
        b['a5c'] = g['a5c'][ci].long()
        b['a5g'] = g['a5g'][ci]
        if K > 0:
            b['a5c'][:, Lm:] = 0
    if train and 'a7c' in g:
        b['a7c'] = g['a7c'][ci].long()
        b['a7g'] = g['a7g'][ci]
        if K > 0:
            b['a7c'][:, Lm:] = 0
    if train and 'a9y' in g:
        b['a9y'] = g['a9y'][ci]
        b['a9w'] = g['a9w'][ci]
        if K > 0:
            b['a9w'][:, Lm:] = 0
    if train and 'a6y' in g:
        b['a6y'] = g['a6y'][ci]
        b['a6w'] = g['a6w'][ci]
        if K > 0:
            b['a6w'][:, Lm:] = 0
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
        if 'posb' in g:
            b['posb'] = g['posb'][ci].long()
            b['endb'] = g['endb'][
                ci
            ].long()  # nuisance buckets exist for train only (val fine-tune gathers val with train=True)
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
        s,
        d,
        heads,
        n_ids=0,
        d_id=24,
        cset=0,
        hself=0,
        xf=0,
        dom=0,
        istat=0,
        aux=0,
        drop=0.0,
        fx=0,
        sims2=0,
        ca2=0,
        cf=0,
        cf_zero=0,
        hstat=0,
        ordh=0,
        xf_zero=0,
        a5=0,
        a6=0,
        a7=0,
        a9=0,
        sp=0,
        sp_x=0,
    ):
        super().__init__()
        s.cf = cf
        s.hstat = hstat
        s.last_feat = None
        s.sp = int(sp)
        s.sp_r = 32
        s.sp_x = int(sp_x)
        s.sp_heads = heads  # learnable similarity projections candidate <-> history event (see Net2)
        if s.sp:
            s.sp_c = nn.Linear(128, s.sp * s.sp_r, bias=False)
            s.sp_h = nn.Linear(128, s.sp * s.sp_r, bias=False)
            s.sp_mix = nn.Linear(s.sp, heads, bias=False)
            nn.init.zeros_(s.sp_mix.weight)
            s.sp_feat = nn.Sequential(nn.Linear((6 if s.sp_x else 3) * s.sp, d), nn.GELU())
        if hstat:
            s.hsm = nn.Sequential(nn.Linear(8 if hstat == 2 else 3, d), nn.GELU(), nn.Linear(d, d))
        if ordh:
            s.ohead = nn.Sequential(nn.Linear(7 * d, 256), nn.GELU(), nn.Linear(256, 1))
        if a5:
            s.a5head = nn.Sequential(
                nn.Linear(7 * d + 1, 256), nn.GELU(), nn.Linear(256, 3)
            )  # f5 down / same / up at the next appearance, given the gap
        if a6:
            s.a6head = nn.Sequential(nn.Linear(7 * d, 256), nn.GELU(), nn.Linear(256, 1))
        if a7:
            s.a7head = nn.Sequential(nn.Linear(7 * d + 1, 256), nn.GELU(), nn.Linear(256, 3))
        if a9:
            s.a9head = nn.Sequential(nn.Linear(7 * d, 256), nn.GELU(), nn.Linear(256, 1))
        if cf:
            s.cfm = nn.Sequential(nn.Linear(cf, d), nn.GELU(), nn.Linear(d, d))
            if cf_zero:
                nn.init.zeros_(s.cfm[2].weight)
                nn.init.zeros_(s.cfm[2].bias)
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
            if xf_zero:
                nn.init.zeros_(s.xfm[2].weight)
                nn.init.zeros_(s.xfm[2].bias)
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
        cfe = s.cfm(b['cfk'].float()) if (s.cf and 'cfk' in b) else None
        if cfe is not None:
            ctok = ctok + cfe
        if s.hstat and 'hstat' in b:
            ctok = ctok + s.hsm(b['hstat'].float())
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
        spsum = None
        if s.sp:
            Bq, Cq, Hq = ce.shape[0], ce.shape[1], he.shape[1]
            xc_ = s.sp_c(ce).view(Bq, Cq, s.sp, s.sp_r).float()
            xh_ = s.sp_h(he).view(Bq, Hq, s.sp, s.sp_r).float()
            pc = xc_ / (xc_.norm(dim=-1, keepdim=True) + 1e-2) * (ce != 0).any(-1)[:, :, None, None].float()
            ph = xh_ / (xh_.norm(dim=-1, keepdim=True) + 1e-2) * (he != 0).any(-1)[:, :, None, None].float()
            spb = torch.einsum('bckr,bhkr->bchk', pc, ph)
            hmk = hm[:, None, :, None]
            spsum = (
                torch.cat(
                    [
                        spb.masked_fill(~hmk, -2.0).max(2).values,
                        (spb * hmk.float()).sum(2) / Hn[:, :, None],
                        (spb * m10[:, None, :, None].float()).sum(2) / m10.sum(1).clamp(min=1).float()[:, None, None],
                    ],
                    -1,
                )
                * (hm.sum(1) > 0).float()[:, None, None]
            )
            if s.sp_x:
                nv_ = nv[:, None, :, None]
                same_ = same[..., None]
                spsum = torch.cat(
                    [
                        spsum,
                        spb.masked_fill(~nv_, -2.0).max(2).values,
                        (spb * nv_.float()).sum(2) / nv_.float().sum(2).clamp(min=1),
                        spb.masked_fill(~same_, -2.0).max(2).values,
                    ],
                    -1,
                )
            bl = s.sp_mix(spb)
            am = (
                torch.cat([torch.zeros_like(bl[:, :, :1]), bl], 2)
                .permute(0, 3, 1, 2)
                .reshape(-1, bl.shape[1], bl.shape[2] + 1)
            )
            am = am.masked_fill(kpm.repeat_interleave(s.sp_heads, 0)[:, None, :], float('-inf')).to(ctok.dtype)
            ctx, _ = s.att(ctok, keys, keys, attn_mask=am, need_weights=False)
        else:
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
        if cfe is not None:
            simf = simf + cfe
        if spsum is not None:
            simf = simf + s.sp_feat(spsum.float())
        if s.sims2:
            simf = simf + s.sim2_mlp(sims2)
        z = s.drop(torch.cat([ctok, ctx, ctok * ctx, ctok * uu, ctok * hmean, uu, simf], -1))
        s.last_z = z
        s.last_feat = z
        return s.head(z).squeeze(-1)


class Muon(torch.optim.Optimizer):
    """Muon: momentum orthogonalised by Newton-Schulz, for 2-D hidden matrices.  Re-implementation of torch.optim.Muon (PyTorch >= 2.9; gpu2 has 2.4) with
    adjust_lr_fn='match_rms_adamw': buf = m*buf + (1-m)*g; u = (1-m)*g + m*buf (Nesterov); O = NS5(u) with (3.4445, -4.7750, 2.0315) after division by the Frobenius norm;
    W *= 1 - lr*wd; W -= lr * 0.2 * sqrt(max(rows, cols)) * O.  A parameter with attribute _muon_chunks = k is treated as k stacked matrices (q/k/v of nn.MultiheadAttention).
    Muon for the hidden matrices + AdamW for the rest, constant LR with a cooldown."""

    def __init__(s, params, lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5, eps=1e-7):
        super().__init__(
            params,
            dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, eps=eps),
        )

    @staticmethod
    def _ns(G, steps, eps):
        a, b, c = 3.4445, -4.7750, 2.0315
        X = G.float()
        tr = X.shape[0] > X.shape[1]
        if tr:
            X = X.T
        X = X / X.norm().clamp(min=eps)
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        return X.T if tr else X

    @torch.no_grad()
    def step(s, closure=None):
        for g in s.param_groups:
            for p in g['params']:
                if p.grad is None:
                    continue
                st = s.state[p]
                if 'buf' not in st:
                    st['buf'] = torch.zeros_like(p.grad)
                buf = st['buf']
                buf.lerp_(p.grad, 1 - g['momentum'])
                U = p.grad.lerp(buf, g['momentum']) if g['nesterov'] else buf
                k = int(getattr(p, '_muon_chunks', 1))
                if k > 1:
                    O = torch.cat([s._ns(u, g['ns_steps'], g['eps']) for u in U.chunk(k, 0)], 0)
                    shp = (p.shape[0] // k, p.shape[1])
                else:
                    O = s._ns(U, g['ns_steps'], g['eps'])
                    shp = tuple(p.shape)
                p.mul_(1 - g['lr'] * g['weight_decay'])
                p.add_(O.to(p.dtype), alpha=-g['lr'] * 0.2 * math.sqrt(max(shp)))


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

    def forward(s, x, cpad, mem, mpad, bias=None, cbias=None):
        h = s.ln1(x)
        if cbias is None:
            a0_ = s.sa(h, h, h, key_padding_mask=cpad, need_weights=False)[0]
        else:  # cbias: (B * heads, C, C) added to the logits of the candidate self-attention; padded candidates are folded into it
            a0_ = s.sa(
                h,
                h,
                h,
                attn_mask=cbias.masked_fill(
                    cpad.repeat_interleave(cbias.shape[0] // cpad.shape[0], 0)[:, None, :], float('-inf')
                ).to(h.dtype),
                need_weights=False,
            )[0]
        x = x + s.dr(s.g1(a0_))
        h = s.ln2(x)
        if bias is None:
            a_ = s.ca(h, mem, mem, key_padding_mask=mpad, need_weights=False)[0]
        else:  # bias: (B * heads, C, M) added to the attention logits; padded history is folded into it
            a_ = s.ca(
                h,
                mem,
                mem,
                attn_mask=bias.masked_fill(
                    mpad.repeat_interleave(bias.shape[0] // mpad.shape[0], 0)[:, None, :], float('-inf')
                ).to(h.dtype),
                need_weights=False,
            )[0]
        x = x + s.dr(s.g2(a_))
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
        cf=0,
        cf_zero=0,
        xf_zero=0,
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
        s.cf = cf
        if cf:  # collaborative (user-kNN over histories) features of the candidate
            s.cfm = nn.Sequential(nn.Linear(cf, d), nn.GELU(), nn.Linear(d, d))
            if cf_zero:
                nn.init.zeros_(s.cfm[2].weight)
                nn.init.zeros_(s.cfm[2].bias)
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
        s.hpop = int(kw.get('hpop', 0))
        s.sp = int(kw.get('sp', 0))
        s.sp_r = 32  # K learnable projections of the raw content embeddings: similarity "candidate <-> history event" in K subspaces
        if (
            s.sp
        ):  # -> additive bias of the cross-attention (per decoder layer and head) + summaries as candidate features
            s.sp_mlp = int(
                kw.get('sp_mlp', 0)
            )  # shared nonlinear tower under the projections: the learned metric is no longer a linear map of the raw vector
            if s.sp_mlp:
                s.sp_t = nn.Sequential(nn.Linear(128, s.sp_mlp), nn.GELU())
                s.sp_c = nn.Linear(s.sp_mlp, s.sp * s.sp_r, bias=False)
                s.sp_h = nn.Linear(s.sp_mlp, s.sp * s.sp_r, bias=False)
            else:
                s.sp_c = nn.Linear(128, s.sp * s.sp_r, bias=False)
                s.sp_h = nn.Linear(128, s.sp * s.sp_r, bias=False)
            s.sp_mix = nn.ModuleList([nn.Linear(s.sp, heads, bias=False) for _ in range(nc)])
            for m_ in s.sp_mix:
                nn.init.zeros_(
                    m_.weight
                )  # the attention bias starts at zero: the net starts as the one without projections
            s.sp_cu = int(
                kw.get('sp_cu', 0)
            )  # candidate <-> user-vector similarity in K learned projections (raw and centred within the feed) as candidate features
            if s.sp_cu:
                s.sp_uc = nn.Linear(128, s.sp_cu * s.sp_r, bias=False)
                s.sp_uu = nn.Linear(128, s.sp_cu * s.sp_r, bias=False)
                s.sp_cuf = nn.Sequential(nn.Linear(2 * s.sp_cu, d), nn.GELU(), nn.Linear(d, d))
            s.sp_sh = int(
                kw.get('sp_sh', 0)
            )  # one shared projection for the candidate and the history event (cosine in the same space)
            s.sp_z = int(
                kw.get('sp_z', 0)
            )  # summaries also centred and scaled within the feed (over its valid candidates)
            s.sp_bx = int(
                kw.get('sp_bx', 0)
            )  # bias input = K learned cosines + raw cosine, same-category flag and their product; output scaled by 4
            if s.sp_bx:
                s.sp_mix = nn.ModuleList([nn.Linear(s.sp + 3, heads, bias=False) for _ in range(nc)])
                for m_ in s.sp_mix:
                    nn.init.zeros_(m_.weight)
            s.sp_cc = int(
                kw.get('sp_cc', 0)
            )  # candidate <-> candidate similarity in its own learned projections: summaries (closest other candidate, mean) + bias of the candidate self-attention
            if s.sp_cc:
                s.sp_q = nn.Linear(128, s.sp_cc * s.sp_r, bias=False)
                s.sp_ccf = nn.Sequential(nn.Linear(2 * s.sp_cc, d), nn.GELU(), nn.Linear(d, d))
                s.sp_ccmix = nn.ModuleList([nn.Linear(s.sp_cc, heads, bias=False) for _ in range(nc)])
                for m_ in s.sp_ccmix:
                    nn.init.zeros_(m_.weight)
            s.sp_gate = int(
                kw.get('sp_gate', 0)
            )  # event-conditioned similarity weights: the encoded history event (type, recency, content) rescales its own similarities per head
            if s.sp_gate:
                s.sp_g = nn.ModuleList([nn.Linear(d, s.sp * heads) for _ in range(nc)])
                for m_ in s.sp_g:
                    nn.init.zeros_(m_.weight)
                    nn.init.zeros_(m_.bias)
            s.sp_x = int(
                kw.get('sp_x', 0)
            )  # extra summaries: non-view events (max, mean) and events of the candidate's own category (max)
            s.sp_cnt = int(
                kw.get('sp_cnt', 0)
            )  # soft count of history events closer than a learnable threshold (per projection)
            s.sp_nobias = int(kw.get('sp_nobias', 0))
            s.sp_nofeat = int(kw.get('sp_nofeat', 0))  # ablations: summaries only / attention bias only
            if s.sp_cnt:
                s.sp_ca = nn.Parameter(torch.full((s.sp,), 8.0))
                s.sp_ct = nn.Parameter(torch.full((s.sp,), 0.5))
            s.sp_feat = nn.Sequential(
                nn.Linear(((6 if s.sp_x else 3) + s.sp_cnt) * s.sp * (2 if s.sp_z else 1), d),
                nn.GELU(),
                nn.Linear(d, d),
            )
        if s.hpop:
            s.hpm = nn.Sequential(
                nn.Linear(2 * s.hpop, d), nn.GELU(), nn.Linear(d, d)
            )  # popularity of the history item (+ is-zero flags)
        if kw.get('a7', 0):
            s.a7head = nn.Sequential(
                nn.Linear((7 if headx else 3) * d + 1, 256), nn.GELU(), nn.Linear(256, 3)
            )  # personal category score f3 lower / same / higher in the user's next feed
        if kw.get('a9', 0):
            s.a9head = nn.Sequential(
                nn.Linear((7 if headx else 3) * d, 256), nn.GELU(), nn.Linear(256, 1)
            )  # cos(candidate, shift of the user embedding to the next feed)
        if kw.get('a6', 0):
            s.a6head = nn.Sequential(
                nn.Linear((7 if headx else 3) * d, 256), nn.GELU(), nn.Linear(256, 1)
            )  # click rate of the item in other feeds in the next 6 h
        if kw.get('a5', 0):
            s.a5head = nn.Sequential(
                nn.Linear((7 if headx else 3) * d + 1, 256), nn.GELU(), nn.Linear(256, 3)
            )  # f5 down / same / up at the next appearance, given the gap
        if n_ids > 0:
            s.iemb = nn.Embedding(n_ids + 1, d_id)
            nn.init.normal_(s.iemb.weight, std=0.02)
            with torch.no_grad():
                s.iemb.weight[n_ids] = 0
            s.iproj = nn.Linear(d_id, d)
        s.fxg = int(kw.get('fxg', 0))  # geometry of the other-showings block (8 per-feed numbers) joins the block input
        if fx:
            s.fxm = nn.Sequential(nn.Linear(fx + (8 if s.fxg else 0), d), nn.GELU(), nn.Linear(d, d))
        s.in_drop = nn.Dropout(drop)
        s.item_proj = (
            nn.Sequential(nn.Linear(128, d), nn.GELU(), nn.Linear(d, d))
            if int(kw.get('itower', 0))
            else nn.Linear(128, d)
        )  # itower: nonlinear item tower
        s.cat = nn.Embedding(64, d)
        s.et = nn.Embedding(16, d)
        s.es = nn.Embedding(32, d)
        s.rec = nn.Embedding(257, d)
        s.fm = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        s.dom = int(
            kw.get('dom', 0)
        )  # domain embedding: production-ordered feed vs feed shown in random order (train: mixed by p_random of the feed; val/test: random)
        if s.dom:
            s.dom_e = nn.Embedding(2, d)
            nn.init.zeros_(s.dom_e.weight)
        s.finx = int(
            kw.get('finx', 0)
        )  # extra candidate inputs: f1-f5 centred within the feed, their harmonics sin/cos(2*pi*k*f), k = 1, 2, 4, and log(number of candidates)
        if s.finx:
            s.fxm2 = nn.Sequential(nn.Linear(36, d), nn.GELU(), nn.Linear(d, d))
        s.umem = int(kw.get('umem', 0))  # the user vector as a separate token of the encoder memory
        if s.umem:
            s.umem_proj = nn.Linear(128, d)
        s.cnt2 = int(
            kw.get('cnt2', 0)
        )  # 6 item counters by user halves: fed scaled and centred within the feed (12 inputs)
        if s.cnt2:
            s.cn2 = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        if istat:
            s.ism = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
        if xf:
            s.xfm = nn.Sequential(nn.Linear(13, d), nn.GELU(), nn.Linear(d, d))
            if xf_zero:
                nn.init.zeros_(s.xfm[2].weight)
                nn.init.zeros_(s.xfm[2].bias)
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
            fxin_ = b['fx'].float()
            if s.fxg:
                fxin_ = torch.cat([fxin_, b['fxg'].float()[:, None, :].expand(-1, fxin_.shape[1], -1)], -1)
            c = c + s.fxm(fxin_)
        if s.hstat and 'hstat' in b:
            c = c + s.hsm(b['hstat'].float())
        if s.finx:
            ff_ = f.float()
            cmq_ = cm.float()[..., None]
            nq_ = cmq_.sum(1, keepdim=True).clamp(min=1)
            muq_ = (ff_ * cmq_).sum(1, keepdim=True) / nq_
            sdq_ = (((ff_ - muq_) ** 2 * cmq_).sum(1, keepdim=True) / nq_ + 1e-4).sqrt()
            ang_ = 2 * math.pi * ff_[..., None] * torch.tensor([1.0, 2.0, 4.0], device=ff_.device)
            c = c + s.fxm2(
                torch.cat(
                    [
                        (ff_ - muq_) / sdq_ * cmq_,
                        torch.sin(ang_).flatten(2),
                        torch.cos(ang_).flatten(2),
                        (torch.log1p(nq_) / 5.0).expand(-1, ff_.shape[1], -1),
                    ],
                    -1,
                )
            )
        if s.cnt2 and 'cnt2' in b:
            xk_ = b['cnt2'].float()
            cmk_ = cm.float()[..., None]
            nk_ = cmk_.sum(1, keepdim=True).clamp(min=1)
            muk_ = (xk_ * cmk_).sum(1, keepdim=True) / nk_
            sdk_ = (((xk_ - muk_) ** 2 * cmk_).sum(1, keepdim=True) / nk_ + 1e-4).sqrt()
            c = c + s.cn2(torch.cat([xk_ / 3.0 - 1.0, (xk_ - muk_) / sdk_ * cmk_], -1))
        if s.cf and 'cfk' in b:
            c = c + s.cfm(b['cfk'].float())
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
        spb = None
        scc = None
        spbx = None
        if s.sp:
            Bq, Cq, Hq = ce.shape[0], ce.shape[1], he.shape[1]
            # rows with an all-zero embedding (padding, items without a vector) project to exactly zero: F.normalize there multiplies the gradient by 1/eps = 1e12,
            # which overflows in fp16 and turns the weight gradient into NaN (inf * 0) -> the scaler skips the step.  Hence the soft norm and the explicit zero-row mask.
            ph_ = s.sp_c if s.sp_sh else s.sp_h
            if s.sp_mlp:
                xc_ = s.sp_c(s.sp_t(ce)).view(Bq, Cq, s.sp, s.sp_r).float()
                xh_ = ph_(s.sp_t(he)).view(Bq, Hq, s.sp, s.sp_r).float()
            else:
                xc_ = s.sp_c(ce).view(Bq, Cq, s.sp, s.sp_r).float()
                xh_ = ph_(he).view(Bq, Hq, s.sp, s.sp_r).float()
            pc = xc_ / (xc_.norm(dim=-1, keepdim=True) + 1e-2) * (ce != 0).any(-1)[:, :, None, None].float()
            ph = xh_ / (xh_.norm(dim=-1, keepdim=True) + 1e-2) * (he != 0).any(-1)[:, :, None, None].float()
            spb = torch.einsum('bckr,bhkr->bchk', pc, ph)  # (B, C, H, K) cosines in the learned subspaces
            hmk = hm[:, None, :, None]
            Hn_ = hm.sum(1).clamp(min=1).float()[:, None, None]
            m10 = hm.clone()
            m10[:, 10:] = False
            spsum = (
                torch.cat(
                    [
                        spb.masked_fill(~hmk, -2.0).max(2).values,
                        (spb * hmk.float()).sum(2) / Hn_,
                        (spb * m10[:, None, :, None].float()).sum(2) / m10.sum(1).clamp(min=1).float()[:, None, None],
                    ],
                    -1,
                )
                * (hm.sum(1) > 0).float()[:, None, None]
            )
            if s.sp_x:
                nv_ = ((b['het'] != 1) & hm)[:, None, :, None]
                same_ = ((b['ccat'][:, :, None] == b['hcat'][:, None, :]) & hm[:, None, :])[..., None]
                spsum = torch.cat(
                    [
                        spsum,
                        spb.masked_fill(~nv_, -2.0).max(2).values,
                        (spb * nv_.float()).sum(2) / nv_.float().sum(2).clamp(min=1),
                        spb.masked_fill(~same_, -2.0).max(2).values,
                    ],
                    -1,
                )
            if s.sp_cnt:
                spsum = torch.cat(
                    [
                        spsum,
                        torch.log1p(
                            (torch.sigmoid(s.sp_ca.float() * (spb.float() - s.sp_ct.float())) * hmk.float()).sum(2)
                        ),
                    ],
                    -1,
                )
            if s.sp_z:
                cmf_ = cm.float()[..., None]
                ncv_ = cmf_.sum(1, keepdim=True).clamp(min=1)
                sf_ = spsum.float()
                mu_ = (sf_ * cmf_).sum(1, keepdim=True) / ncv_
                sd_ = (
                    ((sf_ - mu_) ** 2 * cmf_).sum(1, keepdim=True) / ncv_ + 1e-4
                ).sqrt()  # + eps inside the root: sqrt'(0) = inf turns the gradient into NaN for feeds with a constant summary
                spsum = torch.cat([sf_, (sf_ - mu_) / sd_ * cmf_], -1)
            spbx = None
            if s.sp_bx:
                with torch.autocast('cuda', enabled=False):
                    S_ = torch.einsum(
                        'bcd,bhd->bch', Fn.normalize(ce.float(), dim=-1), Fn.normalize(he.float(), dim=-1)
                    )
                same_f = ((b['ccat'][:, :, None] == b['hcat'][:, None, :]) & hm[:, None, :]).float()
                spbx = torch.cat(
                    [spb.float(), S_[..., None], same_f[..., None], (S_ * same_f)[..., None]], -1
                )  # (B, C, H, K + 3)
            if not s.sp_nofeat:
                c = c + s.sp_feat(spsum.float())
            if s.sp_cu:
                xa_ = s.sp_uc(ce).view(Bq, Cq, s.sp_cu, s.sp_r).float()
                xu_ = s.sp_uu(u).view(Bq, 1, s.sp_cu, s.sp_r).float()
                pa_ = xa_ / (xa_.norm(dim=-1, keepdim=True) + 1e-2) * (ce != 0).any(-1)[:, :, None, None].float()
                pu_ = xu_ / (xu_.norm(dim=-1, keepdim=True) + 1e-2) * (u != 0).any(-1)[:, None, None, None].float()
                cu_ = (pa_ * pu_).sum(-1)  # (B, C, K) cosines candidate <-> user vector
                cmu_ = cm.float()[..., None]
                ncu_ = cmu_.sum(1, keepdim=True).clamp(min=1)
                muu_ = (cu_ * cmu_).sum(1, keepdim=True) / ncu_
                sdu_ = (((cu_ - muu_) ** 2 * cmu_).sum(1, keepdim=True) / ncu_ + 1e-4).sqrt()
                c = c + s.sp_cuf(torch.cat([cu_, (cu_ - muu_) / sdu_ * cmu_], -1))
            if s.sp_cc:
                xq_ = s.sp_q(ce).view(Bq, Cq, s.sp_cc, s.sp_r).float()
                pq = xq_ / (xq_.norm(dim=-1, keepdim=True) + 1e-2) * (ce != 0).any(-1)[:, :, None, None].float()
                scc = torch.einsum('bikr,bjkr->bijk', pq, pq)  # (B, C, C, K) cosines between the candidates of the feed
                okj = (cm[:, None, :] & ~torch.eye(Cq, dtype=torch.bool, device=ce.device)[None])[
                    ..., None
                ]  # valid OTHER candidates
                ccsum = (
                    torch.cat(
                        [
                            scc.masked_fill(~okj, -2.0).max(2).values,
                            (scc * okj.float()).sum(2) / okj.float().sum(2).clamp(min=1),
                        ],
                        -1,
                    )
                    * (cm.sum(1) > 1).float()[:, None, None]
                )
                c = c + s.sp_ccf(ccsum.float())
        dvec = None
        if s.dom:
            pr_ = b['prand'].float() if 'prand' in b else torch.ones(c.shape[0], device=c.device)
            dvec = ((1 - pr_)[:, None] * s.dom_e.weight[0][None] + pr_[:, None] * s.dom_e.weight[1][None])[:, None, :]
            c = c + dvec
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
        if s.hpop and 'hpop' in b:
            hpv = b['hpop'].float()
            hp_ = hp_ + s.hpm(torch.cat([hpv, (hpv == 0).float()], -1))
        h = s.hln(hp_)
        B = h.shape[0]
        m0 = 2 if s.umem else 1  # leading memory slots that are not history events: the null token (and the user token)
        mem = torch.cat([s.null.expand(B, 1, -1)] + ([s.umem_proj(u)[:, None, :]] if s.umem else []) + [h], 1)
        mpad = torch.cat([torch.zeros(B, m0, dtype=torch.bool, device=ce.device), ~hm], 1)
        for lyr in s.henc:
            mem = lyr(mem, mpad)
        s.last_mem = mem
        cpad = ~cm
        for li, lyr in enumerate(s.dec):
            bias = None
            if spb is not None and not s.sp_nobias:
                bl = (
                    4.0 * s.sp_mix[li](spbx.to(mem.dtype)) if spbx is not None else s.sp_mix[li](spb)
                )  # (B, C, H, heads)
                if s.sp_gate:
                    bl = bl + torch.einsum(
                        'bchk,bhkn->bchn',
                        spb.to(mem.dtype),
                        s.sp_g[li](mem[:, m0:]).view(mem.shape[0], -1, s.sp, bl.shape[-1]),
                    )
                bias = (
                    torch.cat([torch.zeros_like(bl[:, :, :m0]), bl], 2)
                    .permute(0, 3, 1, 2)
                    .reshape(-1, bl.shape[1], bl.shape[2] + m0)
                )  # + the null (and user) memory slots
            cb = None
            if scc is not None:
                cb = (
                    s.sp_ccmix[li](scc).permute(0, 3, 1, 2).reshape(-1, scc.shape[1], scc.shape[2])
                )  # (B * heads, C, C)
            c = lyr(c, cpad, mem, mpad, bias, cb)
        if dvec is not None:
            c = c + dvec
        o = s.oln(c)
        if s.headx:
            hmean = (mem[:, m0:] * hm[:, :, None].float()).sum(1) / hm.sum(1, keepdim=True).clamp(min=1).float()
            hmean = hmean[:, None, :].expand_as(o)
            feat = torch.cat([o, c0, o * c0, o * uu.expand_as(o), c0 * hmean, o * hmean, sf], -1)
        else:
            feat = torch.cat([o, o * uu, sf], -1)
        s.last_feat = feat
        return s.head(feat).squeeze(-1)
