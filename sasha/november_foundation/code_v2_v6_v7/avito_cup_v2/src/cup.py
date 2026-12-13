"""Avito ML Cup 2026 — v2 solution: listwise transformers over candidates + user history.

One file: data access, batching, models (several archs), losses, train / fine-tune / predict.
"""

import os, sys, time, json, math, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

EMB_ROWS = 88785603
NAMES = [
    'feed_id',
    'ts',
    'user_id',
    'user_emb',
    'c_off',
    'h_off',
    'c_emb',
    'c_cat',
    'c_f',
    'c_target',
    'h_emb',
    'h_cat',
    'h_type',
    'h_src',
]
INRAM = {'feed_id', 'ts', 'user_id', 'c_off', 'h_off'}
XF = 0  # number of extra per-candidate features (c_x.npy: co-visitation) to load; set from --xf
FW = ''  # optional per-feed training weights (train/<FW>.npy), e.g. covariate-shift weights; set from --fw
FTYPE = (
    ''  # use the kind of the feed ({part}/aux_sd.npy from ftype.py: < 0.10 = shown in a random order); set from --ftype
)
FT_EVALB = False  # treat every val/test feed as a random-order one
POSB = False  # load the production position of train candidates (train/c_pos.npy); set from --posb / --posaux


# ----------------------------------------------------------------------------- data
def load_part(root, part):
    d = {}
    for n in NAMES:
        p = f'{root}/{part}/{n}.npy'
        if os.path.exists(p):
            d[n] = np.load(p) if n in INRAM else np.load(p, mmap_mode='r')
    if XF > 0:
        d['c_x'] = np.load(f'{root}/{part}/c_x.npy', mmap_mode='r')
    if FW and part == 'train':
        d['w'] = np.load(f'{root}/{part}/{FW}.npy')
    if POSB and part == 'train':
        d['c_pos'] = np.load(f'{root}/{part}/c_pos.npy', mmap_mode='r')
    if FTYPE:
        d['aux_sd'] = np.load(f'{root}/{part}/aux_sd.npy')
        if FT_EVALB and part != 'train':
            d['aux_sd'] = np.zeros_like(d['aux_sd'])
    return d


def open_emb(root):
    return np.memmap(f'{root}/emb_all.i8', np.int8, 'r', shape=(EMB_ROWS, 128))


def ragged_idx(starts, lens):
    tot = int(lens.sum())
    cum = np.zeros(len(lens), np.int64)
    np.cumsum(lens[:-1], out=cum[1:])
    return np.arange(tot, dtype=np.int64) + np.repeat(starts - cum, lens)


def make_batch(d, E, ix, hcap, gather=True):
    ix = np.sort(np.asarray(ix, np.int64))
    cs = d['c_off'][ix]
    M = d['c_off'][ix + 1] - cs
    hs = d['h_off'][ix]
    H = np.minimum(d['h_off'][ix + 1] - hs, hcap)
    Mm = int(M.max())
    Hm = max(int(H.max()), 1)
    cm = np.arange(Mm)[None] < M[:, None]
    hm = np.arange(Hm)[None] < H[:, None]
    ci = ragged_idx(cs, M)
    hi = ragged_idx(hs, H)

    def pad(a, idx, mask, dtype):
        v = np.asarray(a[idx])
        o = np.zeros(mask.shape + v.shape[1:], dtype)
        o[mask] = v
        return o

    b = {'ix': ix, 'cmask': cm, 'hmask': hm, 'ci': ci}
    b['c_cat'] = pad(d['c_cat'], ci, cm, np.int64)
    b['c_f'] = pad(d['c_f'], ci, cm, np.float32)
    if 'c_target' in d:
        b['y'] = pad(d['c_target'], ci, cm, np.float32)
    if 'c_x' in d:
        b['c_x'] = pad(d['c_x'], ci, cm, np.float32)[..., :XF]
    b['h_cat'] = pad(d['h_cat'], hi, hm, np.int64)
    b['h_type'] = pad(d['h_type'], hi, hm, np.int64)
    b['h_src'] = pad(d['h_src'], hi, hm, np.int64)
    ce = np.asarray(d['c_emb'][ci]).astype(np.int64)
    he = np.asarray(d['h_emb'][hi]).astype(np.int64)
    b['c_has'] = pad(ce >= 0, np.arange(len(ce)), cm, bool)
    b['h_has'] = pad(he >= 0, np.arange(len(he)), hm, bool)
    ce = np.maximum(ce, 0)
    he = np.maximum(he, 0)
    if gather:
        b['c_e'] = pad(E[ce], np.arange(len(ce)), cm, np.int8)
        b['h_e'] = pad(E[he], np.arange(len(he)), hm, np.int8)
    else:
        b['c_ei'] = pad(ce, np.arange(len(ce)), cm, np.int64)
        b['h_ei'] = pad(he, np.arange(len(he)), hm, np.int64)
    if 'w' in d:
        b['w'] = d['w'][ix].astype(np.float32)
    if 'c_pos' in d:  # train only: shown position (prod order), rank inside the logged feed, distance to its end
        pp = pad(d['c_pos'], ci, cm, np.int64)
        rk = np.where(cm, pp, 1 << 20).argsort(1, kind='stable').argsort(1)
        b['p_pos'] = np.clip(pp, 0, 299)
        b['p_rk'] = np.where(cm, np.minimum(rk, 255), 0)
        b['p_end'] = np.where(cm, np.minimum(M[:, None] - 1 - rk, 63), 0)
        b['p_m'] = np.broadcast_to(
            np.minimum((4 * np.log2(np.maximum(M, 1))).astype(np.int64), 39)[:, None], cm.shape
        ).copy()
    if 'aux_sd' in d:  # kind of the feed: 1 = random order (exploration group), 0 = production order
        b['ftype'] = (d['aux_sd'][ix] < 0.10).astype(np.int64)
    b['u_e'] = np.asarray(d['user_emb'][ix])
    b['hour'] = ((d['ts'][ix].astype(np.int64) + 3 * 3600) // 3600) % 24
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items()}


def make_batches(M_all, idx, bmax, budget, rng=None, chunk=64):
    idx = np.array(idx, np.int64)
    if rng is not None:
        rng.shuffle(idx)
        step = bmax * chunk
    else:
        step = len(idx)
    out = []
    for s in range(0, len(idx), step):
        sub = idx[s : s + step]
        sub = sub[np.argsort(M_all[sub], kind='stable')]
        Ms = M_all[sub]
        i = 0
        while i < len(sub):
            j = min(i + bmax, len(sub))
            while j > i + 1 and (j - i) * Ms[j - 1] > budget:
                j = i + max(1, min(j - i - 1, int(budget // Ms[j - 1])))
            out.append(sub[i:j])
            i = j
    if rng is not None:
        perm = rng.permutation(len(out))
        out = [out[p] for p in perm]
    return out


class BatchDS(torch.utils.data.Dataset):
    """batches: list of index arrays (for `part`) or of (part_name, index array) tuples; yover: {part: npy path with soft targets}"""

    def __init__(self, root, part, batches, hcap, gather, yover=None):
        self.root, self.part, self.batches, self.hcap, self.gather = root, part, batches, hcap, gather
        self.yover = yover or {}
        self.d = {}
        self.E = None

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        it = self.batches[i]
        part, ix = it if isinstance(it, tuple) else (self.part, it)
        if part not in self.d:
            d = load_part(self.root, part)
            if part in self.yover:
                d['c_target'] = np.load(self.yover[part], mmap_mode='r')
            self.d[part] = d
        if self.E is None and self.gather:
            self.E = open_emb(self.root)
        return make_batch(self.d[part], self.E, ix, self.hcap, self.gather)


def loader(root, part, batches, hcap, gather, workers, yover=None):
    ds = BatchDS(root, part, batches, hcap, gather, yover)
    return torch.utils.data.DataLoader(
        ds,
        batch_size=None,
        shuffle=False,
        num_workers=workers,
        prefetch_factor=4 if workers else None,
        persistent_workers=False,
        pin_memory=False,
    )


# ----------------------------------------------------------------------------- metric
def ndcg_flat(score, target, off):
    n = len(off) - 1
    M = np.diff(off)
    fid = np.repeat(np.arange(n), M)
    order = np.lexsort((-score, fid))
    t = target[order].astype(np.float64)
    rank = np.arange(len(score)) - off[:-1][fid]
    dcg = np.bincount(fid, t / np.log2(rank + 2), n)
    npos = np.bincount(fid, target, n).astype(np.int64)
    cd = np.concatenate([[0.0], np.cumsum(1 / np.log2(np.arange(2, M.max() + 2)))])
    idcg = cd[npos]
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


# ----------------------------------------------------------------------------- model
class MHA(nn.Module):
    def __init__(self, d, nh, drop):
        super().__init__()
        self.nh, self.drop = nh, drop
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(self, x, mem, mask=None, bias=None):
        B, T, _ = x.shape
        S = mem.shape[1]
        q = self.q(x).view(B, T, self.nh, -1).transpose(1, 2)
        k = self.k(mem).view(B, S, self.nh, -1).transpose(1, 2)
        v = self.v(mem).view(B, S, self.nh, -1).transpose(1, 2)
        am = None
        if bias is not None:
            am = bias.to(q.dtype)
            if mask is not None:
                am = am.masked_fill(~mask[:, None, None, :], float('-inf'))
        elif mask is not None:
            am = mask[:, None, None, :]
        if ATTN32:
            with torch.autocast('cuda', enabled=False):
                y = F.scaled_dot_product_attention(
                    q.float(),
                    k.float(),
                    v.float(),
                    attn_mask=am if am is None or am.dtype == torch.bool else am.float(),
                    dropout_p=self.drop if self.training else 0.0,
                )
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=am, dropout_p=self.drop if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class Layer(nn.Module):
    def __init__(self, d, nh, drop, sa=True, ca=False, ff=4):
        super().__init__()
        self.has_sa, self.has_ca = sa, ca
        if sa:
            self.n1 = nn.LayerNorm(d)
            self.sa = MHA(d, nh, drop)
        if ca:
            self.n2 = nn.LayerNorm(d)
            self.ca = MHA(d, nh, drop)
        self.n3 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Dropout(drop), nn.Linear(ff * d, d))
        self.dp = nn.Dropout(drop)

    def forward(self, x, xmask=None, mem=None, mmask=None, bias=None, sbias=None):
        if self.has_sa:
            h = self.n1(x)
            x = x + self.dp(self.sa(h, h, xmask, sbias))
        if self.has_ca:
            x = x + self.dp(self.ca(self.n2(x), mem, mmask, bias))
        return x + self.dp(self.ff(self.n3(x)))


class DSLayer(nn.Module):
    """DeepSets block: every candidate sees itself + mean/max pooled feed context (no attention)."""

    def __init__(self, d, drop):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.dp = nn.Dropout(drop)

    def forward(self, x, cm):
        h = self.n(x)
        m = cm[..., None]
        mean = (h * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)
        mx = h.masked_fill(~m, -1e4).max(1, keepdim=True).values
        ctx = torch.cat([h, mean.expand_as(h), mx.expand_as(h)], -1)
        return x + self.dp(self.ff(ctx))


NSIM = 20
ATTN32 = os.environ.get('ATTN32', '0') == '1'


def sim_feats(ce, he, hmask, htype, ccat, hcat):
    """ce [B,M,128], he [B,H,128] unit-norm float32. -> [B,M,NSIM]"""
    S = torch.einsum('bmd,bhd->bmh', ce, he)
    hm = hmask[:, None, :]
    Sm = S.masked_fill(~hm, -2.0)

    def mx(x):
        v = x.max(2).values
        return torch.where(v < -1.5, torch.zeros_like(v), v)

    fs = [mx(Sm), (S * hm).sum(2) / hmask.sum(1).clamp(min=1)[:, None].float()]
    for k in (3, 10, 30):
        fs.append(mx(Sm[:, :, :k]))
    for t in range(1, 11):
        m = (hmask & (htype == t))[:, None, :]
        fs.append(mx(S.masked_fill(~m, -2.0)))
    same = (ccat[:, :, None] == hcat[:, None, :]) & hm
    fs.append(same.float().sum(2) / hmask.sum(1).clamp(min=1)[:, None].float())
    fs.append(same[:, :, :10].float().mean(2))
    fs.append(mx(S.masked_fill(~same, -2.0)))
    # top-5 mean sim, sim-weighted recency
    k = min(5, S.shape[2])
    fs.append(Sm.topk(k, dim=2).values.clamp(min=-1).mean(2) * (hmask.sum(1) > 0)[:, None].float())
    am = Sm.argmax(2).float() / 256.0
    fs.append(am)
    return torch.stack(fs, -1)


NSIM2 = 19


def sim_feats2(S, hv, htype, hsrc):
    """richer raw-similarity features. S [B,M,H] cos, hv [B,H] valid history mask -> [B,M,NSIM2]"""
    hm = hv[:, None, :]
    Sm = S.masked_fill(~hm, -2.0)
    anyv = (hv.sum(1) > 0)[:, None].float()

    def mx(x):
        v = x.max(2).values
        return torch.where(v < -1.5, torch.zeros_like(v), v)

    K = min(10, S.shape[2])
    tv = Sm.topk(K, dim=2).values
    tv = torch.where(tv < -1.5, torch.zeros_like(tv), tv)
    if K < 10:
        tv = F.pad(tv, (0, 10 - K))
    fs = [tv[:, :, j] for j in range(10)]
    for thr in (0.5, 0.7, 0.85):
        fs.append(torch.log1p(((S > thr) & hm).float().sum(2)) / 3.0)
    for sidx in range(4):
        fs.append(mx(S.masked_fill(~(hv & (hsrc == sidx))[:, None, :], -2.0)))
    m = (hv & (htype == 1) & (hsrc == 1))[:, None, :]
    fs.append(mx(S.masked_fill(~m, -2.0)))
    fs.append((S * m).sum(2) / m.float().sum(2).clamp(min=1))
    return torch.stack(fs, -1)


class Ranker(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, nh, dp = cfg['d'], cfg['heads'], cfg['drop']
        self.arch = cfg['arch']
        self.item = nn.Linear(128, d)
        self.cat = nn.Embedding(56, d)
        self.typ = nn.Embedding(12, d)
        self.src = nn.Embedding(32, d)
        self.pos = nn.Embedding(256, d)
        self.hour = nn.Embedding(24, d)
        self.user = nn.Sequential(nn.Linear(128 + 2, d), nn.GELU(), nn.Linear(d, d))
        self.use_sim = cfg.get('sim', True)
        self.use_user = cfg.get('use_user', True)
        self.sim2 = cfg.get('sim2', False)
        self.topk = cfg.get('topk', 0)
        self.ccbias = cfg.get('ccbias', False)
        self.lmet = cfg.get('lmet', 0)
        nf = (
            5
            + 5
            + 5
            + 4
            + (NSIM if self.use_sim else 0)
            + (NSIM2 if self.sim2 else 0)
            + self.lmet * (NSIM + 1)
            + (self.lmet * 4 if cfg.get('lm_cc', False) else 0)
        )
        self.xf = cfg.get('xf', 0)
        nf += 2 * self.xf
        self.simz = cfg.get('simz', False)
        if self.simz:
            nf += 1 + (NSIM if self.use_sim else 0) + self.lmet * (NSIM + 1)
        self.lm_asym = cfg.get('lm_asym', False)
        self.lm_mlp = cfg.get('lm_mlp', False)
        self.lm_bias = cfg.get('lm_bias', False)
        self.lm_cc = cfg.get('lm_cc', False)
        if self.lmet and self.lm_cc:
            self.lcb = nn.Parameter(torch.zeros(cfg['cl'], nh, self.lmet))
        if self.lmet:
            self.LM = nn.Parameter(
                torch.eye(128)[None].repeat(self.lmet, 1, 1) + 0.01 * torch.randn(self.lmet, 128, 128)
            )
            if self.lm_asym:
                self.LMh = nn.Parameter(
                    torch.eye(128)[None].repeat(self.lmet, 1, 1) + 0.01 * torch.randn(self.lmet, 128, 128)
                )
                self.LMu = nn.Parameter(
                    torch.eye(128)[None].repeat(self.lmet, 1, 1) + 0.01 * torch.randn(self.lmet, 128, 128)
                )
            if self.lm_mlp:
                mk = lambda: nn.ModuleList(
                    [nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128)) for _ in range(self.lmet)]
                )
                self.mc, self.mh, self.mu = mk(), mk(), mk()
                for ml in (self.mc, self.mh, self.mu):
                    for m in ml:
                        nn.init.zeros_(m[2].weight)
                        nn.init.zeros_(m[2].bias)
        if self.topk:
            self.tk_sim = nn.Linear(4, d)
            self.tk_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            self.tk_w = nn.Linear(d, 1)
        self.num = nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Linear(d, d))
        self.cn = nn.LayerNorm(d)
        self.hn = nn.LayerNorm(d)
        self.role = nn.Embedding(3, d)
        nH, nC = cfg['hl'], cfg['cl']
        if self.arch in ('joint', 'cset'):
            self.layers = nn.ModuleList([Layer(d, nh, dp, sa=True) for _ in range(nC)])
        elif self.arch == 'deepset':
            self.layers = nn.ModuleList([DSLayer(d, dp) for _ in range(nC)])
        else:
            self.henc = nn.ModuleList([Layer(d, nh, dp, sa=True) for _ in range(nH)])
            self.cdec = nn.ModuleList([Layer(d, nh, dp, sa=cfg.get('cand_sa', True), ca=True) for _ in range(nC)])
            if self.arch == 'tower':
                K = cfg.get('k_int', 8)
                self.intq = nn.Parameter(torch.randn(1, K, d) * 0.02)
                self.pool = Layer(d, nh, dp, sa=False, ca=True)
        self.prof = cfg.get('prof', False)
        if self.prof:
            self.pp = nn.Linear(128 * 4, d)
        self.simbias = cfg.get('simbias', False)
        if self.simbias:
            self.sb = nn.Parameter(torch.zeros(nC, nh))
        if self.ccbias:
            self.cb = nn.Parameter(torch.zeros(nC, nh))
        if self.lmet and self.lm_bias:
            self.lb = nn.Parameter(torch.zeros(nC, nh, self.lmet))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        # position handling (train only; val/test feeds are shuffled and have no positions):
        #  posb: additive bias b(pos, rank, distance to feed end, M) added to the logits in the training loss only
        #  posaux: auxiliary head trained to reproduce the production order of the candidates (pairwise loss)
        self.posb = cfg.get('posb', '')
        self.posaux = cfg.get('posaux', 0.0)
        self.auxends = cfg.get('auxends', 0.0)
        self.auxw = cfg.get('auxw', '')
        self._aux = None
        if self.posb:
            k = 1
            self.pb_m = nn.Embedding(40, 32)
            if 'p' in self.posb:
                self.pb_pos = nn.Embedding(300, 32)
                self.pb_rk = nn.Embedding(256, 32)
                k += 2
            if 'e' in self.posb:
                self.pb_end = nn.Embedding(64, 32)
                k += 1
            self.pb_mlp = nn.Sequential(nn.Linear(32 * k, 128), nn.GELU(), nn.Linear(128, 1))
        if self.posaux:
            self.head2 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        # kind of the feed: 'in' = explicit input embedding, 'h2' = separate click head for random-order feeds,
        # 'auxA' = the prod-order auxiliary loss only on feeds shown in the production order
        self.ftype = cfg.get('ftype', '')
        if 'in' in self.ftype:
            self.ft = nn.Embedding(2, d)
            nn.init.normal_(self.ft.weight, std=0.02)
        if 'h2' in self.ftype:
            self.headB = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.E = None  # optional GPU embedding table (int8)

    def pos_bias(self, b):
        f = [self.pb_m(b['p_m'])]
        if 'p' in self.posb:
            f += [self.pb_pos(b['p_pos']), self.pb_rk(b['p_rk'])]
        if 'e' in self.posb:
            f += [self.pb_end(b['p_end'])]
        return self.pb_mlp(torch.cat(f, -1)).squeeze(-1)

    def forward(self, b):
        cm, hm = b['cmask'], b['hmask']
        ce8 = b['c_e'] if 'c_e' in b else self.E[b['c_ei']]
        he8 = b['h_e'] if 'h_e' in b else self.E[b['h_ei']]
        with torch.autocast('cuda', enabled=False):
            ce = ce8.float() / 256.0 * b['c_has'][..., None]
            he = he8.float() / 256.0 * b['h_has'][..., None]
            ue = b['u_e'].float() / 256.0
            if not self.use_user:
                ue = ue * 0
            f = b['c_f']
            cmf = cm[..., None].float()
            n = cmf.sum(1, keepdim=True)
            mu = (f * cmf).sum(1, keepdim=True) / n
            sd = (((f - mu) ** 2 * cmf).sum(1, keepdim=True) / n).sqrt()
            fz = (f - mu) / (sd + 0.05)
            # rank percentile within feed
            fr = ((f[:, :, None, :] > f[:, None, :, :]) & cm[:, None, :, None]).float().sum(2) / n
            cos_ui = torch.einsum('bmd,bd->bm', ce, ue)
            logM = torch.log(n.squeeze(-1)) / 5.0
            umiss = (b['u_e'].abs().sum(1) == 0).float()
            hlen = hm.sum(1).float() / 256.0
            feats = [
                f,
                fz.clamp(-5, 5),
                fr,
                cos_ui[..., None],
                b['c_has'][..., None].float(),
                logM.expand(-1, f.shape[1])[..., None],
                hlen[:, None, None].expand(-1, f.shape[1], 1),
            ]
            hv = hm & b['h_has']
            zsrc = [cos_ui[..., None]]
            if self.use_sim:
                feats.append(sim_feats(ce, he, hv, b['h_type'], b['c_cat'], b['h_cat']))
                zsrc.append(feats[-1])
            Sraw = None
            if self.sim2 or self.topk or self.simbias:
                Sraw = torch.einsum('bmd,bhd->bmh', ce, he)
            if self.sim2:
                feats.append(sim_feats2(Sraw, hv, b['h_type'], b['h_src']))
            tkf = None
            if self.topk:
                Smk = Sraw.masked_fill(~hv[:, None, :], -2.0)
                K = min(self.topk, Smk.shape[2])
                tv, ti = Smk.topk(K, dim=2)
                tvalid = tv > -1.5
                tv = tv.clamp(min=-1) * tvalid
                hcat_g = torch.gather(b['h_cat'][:, None, :].expand(-1, f.shape[1], -1), 2, ti)
                samec = (hcat_g == b['c_cat'][..., None]).float()
                tkf = torch.stack([tv, tv * tv, samec, tvalid.float()], -1)
            Scc = torch.einsum('bmd,bnd->bmn', ce, ce) if self.ccbias else None
            Slm = []
            Sccl = []
            for k in range(self.lmet):
                # learned full-rank metric: similarity features under a trainable map of the raw embeddings
                Lc = self.LM[k].float()
                Lh = self.LMh[k].float() if self.lm_asym else Lc
                Lu = self.LMu[k].float() if self.lm_asym else Lc
                cek, hek, uek = ce @ Lc, he @ Lh, ue @ Lu
                if self.lm_mlp:
                    cek = cek + self.mc[k](ce * 11.3).float()
                    hek = hek + self.mh[k](he * 11.3).float() * b['h_has'][..., None]
                    uek = uek + self.mu[k](ue * 11.3).float()
                cek = F.normalize(cek, dim=-1)
                hek = F.normalize(hek, dim=-1)
                uek = F.normalize(uek, dim=-1)
                feats.append(sim_feats(cek, hek, hv, b['h_type'], b['c_cat'], b['h_cat']))
                zsrc.append(feats[-1])
                feats.append(torch.einsum('bmd,bd->bm', cek, uek)[..., None])
                zsrc.append(feats[-1])
                if self.lm_bias:
                    if self.arch == 'joint':
                        Zk = torch.cat([torch.zeros_like(hek[:, :1]), hek, cek], 1)
                        Slm.append(torch.einsum('bld,bkd->blk', Zk, Zk))
                    elif self.arch == 'cset':
                        Zk = torch.cat([torch.zeros_like(cek[:, :1]), cek], 1)
                        Slm.append(torch.einsum('bld,bkd->blk', Zk, Zk))
                    else:
                        Slm.append(torch.einsum('bmd,bhd->bmh', cek, hek))
                if self.lm_cc:
                    # candidate-candidate similarity under the learned metric: feed-context features + self-attn bias
                    Sc = torch.einsum('bmd,bnd->bmn', cek, cek)
                    Sccl.append(Sc)
                    eye = torch.eye(Sc.shape[1], device=Sc.device, dtype=torch.bool)[None]
                    ok = cm[:, None, :] & ~eye
                    Scm = Sc.masked_fill(~ok, -2.0)
                    kk = min(5, Sc.shape[1])
                    tvc = Scm.topk(kk, dim=2).values.clamp(min=-1)
                    nn_ = ok.float().sum(2).clamp(min=1)
                    feats.append(
                        torch.stack(
                            [
                                tvc[:, :, 0],
                                tvc.mean(2),
                                (Sc * ok).sum(2) / nn_,
                                torch.log1p(((Sc > 0.8) & ok).float().sum(2)) / 3.0,
                            ],
                            -1,
                        )
                    )
            if self.xf:
                xr = b['c_x']
                xmu = (xr * cmf).sum(1, keepdim=True) / n
                xsd = (((xr - xmu) ** 2 * cmf).sum(1, keepdim=True) / n + 1e-6).sqrt()
                feats += [xr, ((xr - xmu) / (xsd + 0.02)).clamp(-6, 6)]
            if self.simz:
                # within-feed z-scores of all similarity features (relative standing of the candidate in its feed)
                zs = torch.cat(zsrc, -1)
                zmu = (zs * cmf).sum(1, keepdim=True) / n
                zsd = (((zs - zmu) ** 2 * cmf).sum(1, keepdim=True) / n + 1e-6).sqrt()
                feats.append(((zs - zmu) / (zsd + 0.02)).clamp(-6, 6))
            SL = torch.stack(Slm, 0) if Slm else None
            SCL = torch.stack(Sccl, 0) if Sccl else None
            feats = torch.cat(feats, -1)
            uin = torch.cat([ue * 11.3, umiss[:, None], logM], -1)
            pr = None
            if self.prof:
                hv = (hm & b['h_has'])[..., None].float()

                def mean_k(k):
                    return F.normalize((he[:, :k] * hv[:, :k]).sum(1), dim=-1)

                P = torch.stack([ue, mean_k(256), mean_k(10), mean_k(3)], 1)
                pr = (ce[:, :, None, :] * P[:, None, :, :]).flatten(2) * 128.0
            S = None
            if self.simbias:
                if self.arch == 'joint':
                    Z = torch.cat([torch.zeros_like(he[:, :1]), he, ce], 1)
                    S = torch.einsum('bld,bkd->blk', Z, Z)
                elif self.arch == 'cset':
                    Z = torch.cat([torch.zeros_like(ce[:, :1]), ce], 1)
                    S = torch.einsum('bld,bkd->blk', Z, Z)
                else:
                    S = torch.cat([torch.zeros_like(Sraw[:, :, :1]), Sraw], 2)
        x = self.item(ce * 11.3) + self.cat(b['c_cat']) + self.num(feats)
        if self.prof:
            x = x + self.pp(pr)
        H = he.shape[1]
        if self.topk:
            hmeta = self.typ(b['h_type']) + self.src(b['h_src']) + self.pos.weight[:H][None]
            Bn, Mn, Kn = ti.shape
            hg = torch.gather(
                hmeta[:, None].expand(-1, Mn, -1, -1), 2, ti[..., None].expand(-1, -1, -1, hmeta.shape[-1])
            )
            t = self.tk_mlp(hg + self.tk_sim(tkf))
            w = self.tk_w(t).squeeze(-1).float().masked_fill(~tvalid, -1e4).softmax(-1) * tvalid.any(-1, keepdim=True)
            x = x + (t * w[..., None].to(t.dtype)).sum(2)
        if 'in' in self.ftype:
            x = x + self.ft(b['ftype'])[:, None]
        x = self.cn(x)
        h = self.hn(
            self.item(he * 11.3)
            + self.cat(b['h_cat'])
            + self.typ(b['h_type'])
            + self.src(b['h_src'])
            + self.pos.weight[:H][None]
        )
        ctx = self.user(uin) + self.hour(b['hour'])
        if 'in' in self.ftype:
            ctx = ctx + self.ft(b['ftype'])
        mem = torch.cat([ctx[:, None], h], 1)
        mm = torch.cat([torch.ones_like(hm[:, :1]), hm], 1)
        if self.arch == 'deepset':
            hpool = (h * hm[..., None]).sum(1) / hm.sum(1, keepdim=True).clamp(min=1)
            x = x + (ctx + hpool)[:, None]
            for l in self.layers:
                x = l(x, cm)
        elif self.arch in ('joint', 'cset'):
            if self.arch == 'cset':
                # candidates-only set transformer: history enters via similarity features, top-k tokens and a pooled context token
                hpool = (h * hm[..., None]).sum(1) / hm.sum(1, keepdim=True).clamp(min=1)
                mem = (ctx + hpool)[:, None]
                mm = torch.ones_like(hm[:, :1])
            seq = torch.cat([mem + self.role.weight[0], x + self.role.weight[1]], 1)
            sm = torch.cat([mm, cm], 1)
            for i, l in enumerate(self.layers):
                sbias = S[:, None] * (self.sb[i][None, :, None, None] * 10.0) if self.simbias else None
                if self.lmet and self.lm_bias:
                    lsb = torch.einsum('kblm,nk->bnlm', SL, self.lb[i].float() * 10.0)
                    sbias = lsb if sbias is None else sbias + lsb
                seq = l(seq, sm, sbias=sbias)
            x = seq[:, mem.shape[1] :]
        else:
            for l in self.henc:
                mem = l(mem, mm)
            if self.arch == 'tower':
                q = self.intq.expand(mem.shape[0], -1, -1)
                q = self.pool(q, mem=mem, mmask=mm)
                mem = torch.cat([mem[:, :1], q], 1)
                mm = None
            for i, l in enumerate(self.cdec):
                bias = None
                if self.simbias:
                    bias = S[:, None] * (self.sb[i][None, :, None, None] * 10.0)
                if self.lmet and self.lm_bias:
                    lbias = torch.einsum('kbmh,nk->bnmh', SL, self.lb[i].float() * 10.0)
                    lbias = torch.cat([torch.zeros_like(lbias[..., :1]), lbias], -1)
                    bias = lbias if bias is None else bias + lbias
                sbias = Scc[:, None] * (self.cb[i][None, :, None, None] * 10.0) if self.ccbias else None
                if self.lmet and self.lm_cc:
                    lsb = torch.einsum('kbmn,hk->bhmn', SCL, self.lcb[i].float() * 10.0)
                    sbias = lsb if sbias is None else sbias + lsb
                x = l(x, cm, mem, mm, bias, sbias)
        if self.posaux:
            self._aux = self.head2(x).squeeze(-1)
        out = self.head(x).squeeze(-1)
        if 'h2' in self.ftype:
            out = torch.where(b['ftype'][:, None] > 0, self.headB(x).squeeze(-1), out)
        return out


# ----------------------------------------------------------------------------- losses
def loss_fn(kind, s, y, cm, fw=None):
    s = s.float()
    if fw is not None:  # per-feed weights (softmax loss only)
        lp = F.log_softmax(s.masked_fill(~cm, -1e4), 1)
        l = -(lp * y).sum(1) / y.sum(1).clamp(min=1)
        return (l * fw).sum() / fw.sum()
    sm = s.masked_fill(~cm, -1e4)
    npos = y.sum(1).clamp(min=1)
    out = 0.0
    for part in kind.split('+'):
        w = 1.0
        if '*' in part:
            w, part = part.split('*')
            w = float(w)
        if part == 'softmax':
            lp = F.log_softmax(sm, 1)
            l = (-(lp * y).sum(1) / npos).mean()
        elif part == 'bce':
            l = F.binary_cross_entropy_with_logits(s, y, reduction='none')
            l = ((l * cm).sum(1) / cm.sum(1)).mean()
        elif part == 'pair':
            diff = sm[:, None, :] - sm[:, :, None]  # [B, p, n] = s_n - s_p
            pm = (y[:, :, None] > 0.5) & (y[:, None, :] < 0.5) & cm[:, None, :] & cm[:, :, None]
            l = (F.softplus(diff) * pm).sum((1, 2)) / pm.sum((1, 2)).clamp(min=1)
            l = l.mean()
        elif part == 'lambda':
            # LambdaRank-style NDCG-weighted pairwise logistic
            with torch.no_grad():
                rk = sm.argsort(1, descending=True).argsort(1).float()
                disc = 1.0 / torch.log2(rk + 2.0)
                idcg = (1.0 / torch.log2(torch.arange(sm.shape[1], device=s.device).float() + 2.0)).cumsum(0)
                idcg = idcg[(npos.long() - 1).clamp(min=0)]
                dw = (disc[:, :, None] - disc[:, None, :]).abs() / idcg[:, None, None]
            diff = sm[:, None, :] - sm[:, :, None]
            pm = (y[:, :, None] > 0.5) & (y[:, None, :] < 0.5) & cm[:, None, :] & cm[:, :, None]
            l = (F.softplus(diff) * pm * dw).sum((1, 2)).mean()
        else:
            raise ValueError(part)
        out = out + w * l
    return out


def aux_rank_loss(s2, rk, cm, mode='', y=None, fmask=None):
    """all-pairs logistic loss: candidate shown earlier by the production ranker should get the higher aux score.
    mode 'top': a pair is weighted by 1/log2(2 + rank of its earlier item) (the head of the prod order matters more);
    mode 'nc': only pairs of non-clicked candidates (removes 'the logged feed ends at the last click' from the task)"""
    s2 = s2.float()
    diff = s2[:, :, None] - s2[:, None, :]
    pm = (rk[:, :, None] < rk[:, None, :]) & cm[:, :, None] & cm[:, None, :]
    if 'nc' in mode:
        nc = y < 0.5
        pm = pm & nc[:, :, None] & nc[:, None, :]
    if 'top' in mode:
        pm = pm * (1.0 / torch.log2(2.0 + rk.float()))[:, :, None]
        l = (F.softplus(-diff) * pm).sum((1, 2)) / pm.sum((1, 2)).clamp(min=1e-6)
    else:
        l = (F.softplus(-diff) * pm).sum((1, 2)) / pm.sum((1, 2)).clamp(min=1)
    if fmask is not None:  # only some feeds of the batch take part
        return (l * fmask).sum() / fmask.sum().clamp(min=1)
    return l.mean()


def aux_ends_loss(s2, rk, pend, cm):
    """which candidate was shown first (highest aux score) and which one closes the logged feed (lowest aux score)"""
    s2 = s2.float()
    lp_top = F.log_softmax(s2.masked_fill(~cm, -1e4), 1)
    lp_bot = F.log_softmax((-s2).masked_fill(~cm, -1e4), 1)
    first = ((rk == 0) & cm).float()
    last = ((pend == 0) & cm).float()
    return (-(lp_top * first).sum(1) - (lp_bot * last).sum(1)).mean()


def zfeed(s, off):
    n = np.diff(off)
    st = off[:-1]
    m = np.add.reduceat(s.astype(np.float64), st) / n
    q = np.add.reduceat(s.astype(np.float64) ** 2, st) / n
    sd = np.sqrt(np.maximum(q - m * m, 1e-12))
    return ((s - np.repeat(m, n)) / np.repeat(sd, n)).astype(np.float32)


# ----------------------------------------------------------------------------- train utils
def to_dev(b, dev):
    return {k: (v.to(dev, non_blocking=True) if k not in ('ix', 'ci') else v) for k, v in b.items()}


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {
            k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point and k != 'E'
        }

    @torch.no_grad()
    def update(self, model, decay=None):
        d = self.decay if decay is None else decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1 - d)

    def state(self):
        return {k: v.clone() for k, v in self.shadow.items()}


def load_state(model, sd):
    cur = model.state_dict()
    cur.update({k: v for k, v in sd.items() if k in cur})
    model.load_state_dict(cur, strict=False)


@torch.no_grad()
def predict(model, root, part, d, idx, cfg, dev, want_aux=False):
    model.eval()
    M_all = np.diff(d['c_off'])
    batches = make_batches(M_all, idx, cfg['ebs'], cfg['ebudget'])
    out = np.zeros(int(d['c_off'][-1]), np.float32)
    out2 = np.zeros(int(d['c_off'][-1]), np.float32) if want_aux else None
    for b in loader(root, part, batches, cfg['hcap'], cfg['gather'], cfg['workers']):
        ci = b['ci'].numpy()
        b = to_dev(b, dev)
        with torch.autocast('cuda', dtype=cfg['amp_dtype'], enabled=cfg['amp']):
            s = model(b)
        out[ci] = s.float()[b['cmask']].cpu().numpy()
        if want_aux:
            out2[ci] = model._aux.float()[b['cmask']].cpu().numpy()
    return (out, out2) if want_aux else out


def evaluate(model, root, d, cfg, dev, log, tag=''):
    n = len(d['feed_id'])
    aux = bool(getattr(model, 'posaux', 0))
    sc = predict(model, root, 'val', d, np.arange(n), cfg, dev, want_aux=aux)
    if aux:
        sc, sa = sc
        yv = np.asarray(d['c_target'])
        za = zfeed(sa, d['c_off'])
        zs = zfeed(sc, d['c_off'])
        log(
            f'EVAL {tag} AUX prod-order head alone {ndcg_flat(sa, yv, d["c_off"]).mean():.5f} | main + w*aux: '
            + ' '.join(
                f'w={w}: {ndcg_flat(zs + w * za, yv, d["c_off"]).mean():.5f}' for w in (-0.2, 0.1, 0.25, 0.5, 1.0)
            )
        )
    nd = ndcg_flat(sc, np.asarray(d['c_target']), d['c_off'])
    day = (d['ts'].astype(np.int64) + 3 * 3600) // 86400
    early = day <= day.min() + 1
    r = {'all': float(nd.mean()), 'early': float(nd[early].mean()), 'late': float(nd[~early].mean())}
    log(f'EVAL {tag} all {r["all"]:.5f} early(d22) {r["early"]:.5f} late(d24) {r["late"]:.5f}')
    return r, sc


def train_loop(
    model,
    root,
    part,
    d,
    idx,
    cfg,
    dev,
    log,
    epochs,
    lr,
    warm,
    ema=None,
    eval_fn=None,
    eval_every=0,
    bs=None,
    budget=None,
    seed=0,
    min_lr=0.0,
    weights=None,
    extra=None,
):
    """extra: list of (part, d, idx, soft_target_path or None) mixed into every epoch"""
    M_all = np.diff(d['c_off'])
    rng = np.random.default_rng(seed)
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        if not p.requires_grad or n_ == 'E':
            continue
        (decay if p.dim() >= 2 and 'Embedding' not in n_ else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': cfg['wd']}, {'params': no_decay, 'weight_decay': 0.0}],
        lr=lr,
        betas=(0.9, 0.98),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=cfg['amp'] and cfg['amp_dtype'] == torch.float16)
    all_batches = [
        make_batches(M_all, idx, bs or cfg['bs'], budget or cfg['budget'], rng) for _ in range(int(math.ceil(epochs)))
    ]
    yover = {}
    if extra:
        for ep_i in range(len(all_batches)):
            mix = [(part, x) for x in all_batches[ep_i]]
            for p2, d2, idx2, yp in extra:
                mix += [
                    (p2, x)
                    for x in make_batches(np.diff(d2['c_off']), idx2, bs or cfg['bs'], budget or cfg['budget'], rng)
                ]
                if yp:
                    yover[p2] = yp
            perm = rng.permutation(len(mix))
            all_batches[ep_i] = [mix[q] for q in perm]
    if epochs != int(epochs):
        k = int(len(all_batches[-1]) * (epochs - int(epochs)))
        all_batches[-1] = all_batches[-1][:k]
    total = sum(len(x) for x in all_batches)
    step = 0
    t0 = time.time()
    run = 0.0
    nrun = 0
    nbad = 0
    for ep, batches in enumerate(all_batches):
        model.train()
        for b in loader(root, part, batches, cfg['hcap'], cfg['gather'], cfg['workers'], yover):
            cur = lr * min(1.0, (step + 1) / max(1, warm))
            if step >= warm:
                p = (step - warm) / max(1, total - warm)
                cur = min_lr + (lr - min_lr) * 0.5 * (1 + math.cos(math.pi * p))
            for g in opt.param_groups:
                g['lr'] = cur
            b = to_dev(b, dev)
            with torch.autocast('cuda', dtype=cfg['amp_dtype'], enabled=cfg['amp']):
                s = model(b)
            if 'p_pos' in b and getattr(model, 'posb', ''):
                s = s.float() + model.pos_bias(b).float()
            loss = loss_fn(cfg['loss'], s, b['y'], b['cmask'], b.get('w'))
            if 'p_pos' in b and getattr(model, 'posaux', 0):
                fm = (b['ftype'] == 0).float() if 'auxA' in getattr(model, 'ftype', '') else None
                loss = loss + model.posaux * aux_rank_loss(
                    model._aux, b['p_rk'], b['cmask'], getattr(model, 'auxw', ''), b['y'], fm
                )
                if getattr(model, 'auxends', 0):
                    loss = loss + model.auxends * aux_ends_loss(model._aux, b['p_rk'], b['p_end'], b['cmask'])
            if not torch.isfinite(loss):
                nbad += 1
                step += 1
                opt.zero_grad(set_to_none=True)
                if nbad % 20 == 1:
                    log(f'NONFINITE loss at step {step} (consecutive {nbad}), smax {float(s.float().abs().max()):.1f}')
                if nbad >= 200:
                    raise RuntimeError('too many non-finite losses')
                continue
            nbad = 0
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
            scaler.step(opt)
            scaler.update()
            step += 1
            if ema is not None:
                ema.update(model, min(ema.decay, (1 + step) / (10 + step)))
            run += float(loss)
            nrun += 1
            if step % cfg['log_every'] == 0:
                el = time.time() - t0
                log(
                    f'ep {ep} step {step}/{total} loss {run / max(nrun, 1):.4f} lr {cur:.2e} gs {scaler.get_scale():.0f} {el:.0f}s eta {el / step * (total - step):.0f}s'
                )
                run = 0.0
                nrun = 0
            if eval_fn is not None and eval_every and step % eval_every == 0 and step < total:
                eval_fn(f'step{step}')
                model.train()
        if eval_fn is not None:
            eval_fn(f'epoch{ep + 1}')
    return model


def build(cfg, dev, root):
    model = Ranker(cfg).to(dev)
    if not cfg['gather']:
        E = torch.from_numpy(np.fromfile(f'{root}/emb_all.i8', dtype=np.int8).reshape(EMB_ROWS, 128))
        model.E = E.to(dev)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--root', default='./shm/cup2/data')
    ap.add_argument('--out', default='./shm/cup2/runs')
    ap.add_argument('--arch', default='dec')
    ap.add_argument('--loss', default='softmax')
    ap.add_argument('--d', type=int, default=256)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--hl', type=int, default=2)
    ap.add_argument('--cl', type=int, default=3)
    ap.add_argument('--drop', type=float, default=0.1)
    ap.add_argument('--hcap', type=int, default=128)
    ap.add_argument('--k_int', type=int, default=8)
    ap.add_argument('--no_cand_sa', action='store_true')
    ap.add_argument('--no_sim', action='store_true')
    ap.add_argument('--no_user', action='store_true')
    ap.add_argument('--simbias', action='store_true')
    ap.add_argument('--prof', action='store_true')
    ap.add_argument('--sim2', action='store_true')
    ap.add_argument('--ccbias', action='store_true')
    ap.add_argument('--topk', type=int, default=0)
    ap.add_argument('--lmet', type=int, default=0)
    ap.add_argument('--lm_asym', action='store_true')
    ap.add_argument('--lm_mlp', action='store_true')
    ap.add_argument('--lm_bias', action='store_true')
    ap.add_argument('--lm_cc', action='store_true')
    ap.add_argument('--simz', action='store_true')
    ap.add_argument('--xf', type=int, default=0)
    ap.add_argument('--fw', default='')
    ap.add_argument(
        '--posb',
        default='',
        help="position bias in the training loss: 'p' pos+rank, 'e' distance to feed end, 'pe' both, 'm' only feed size",
    )
    ap.add_argument(
        '--posaux', type=float, default=0.0, help='weight of the auxiliary loss: reproduce the production order'
    )
    ap.add_argument(
        '--auxends',
        type=float,
        default=0.0,
        help='with --posaux: extra weight of "which candidate is first / last in the logged feed" (softmax CE on the aux head)',
    )
    ap.add_argument(
        '--auxw', default='', help="with --posaux: 'top' head-weighted pairs, 'nc' pairs of non-clicked candidates only"
    )
    ap.add_argument(
        '--ftype',
        default='',
        help="use the kind of the feed (needs {part}/aux_sd.npy): 'in' input embedding, 'h2' separate click head, 'auxA' aux loss only on prod-order feeds; combine with +",
    )
    ap.add_argument(
        '--ft_evalB', action='store_true', help='with --ftype: treat every val/test feed as a random-order one'
    )
    ap.add_argument(
        '--no_ft', action='store_true', help='stop after zero-shot predictions (no control fine-tuning on val)'
    )
    ap.add_argument('--ftw_w', default='w_shift')
    ap.add_argument('--ftw_frac', type=float, default=0.25)
    ap.add_argument('--ftw_epochs', type=float, default=1.0)
    ap.add_argument('--ftw_lr', type=float, default=1e-4)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--budget', type=int, default=24000)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.02)
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--warm', type=int, default=1000)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--train_from', type=float, default=0.0, help='use only the last (1-x) fraction of train by time')
    ap.add_argument('--train_frac', type=float, default=1.0, help='random subsample of train feeds')
    ap.add_argument('--eval_every', type=int, default=3000)
    ap.add_argument('--log_every', type=int, default=200)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--gpu_table', action='store_true')
    ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--no_amp', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ft_lr', type=float, default=1e-4)
    ap.add_argument('--ft_epochs', type=float, default=3.0)
    ap.add_argument('--ft_bs', type=int, default=64)
    ap.add_argument('--ft_loss', default='')
    ap.add_argument('--stage', default='all', help='all | pre | ft | pl')
    ap.add_argument('--pl_val', default='')
    ap.add_argument('--pl_test', default='')
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    global XF, FW, POSB, FTYPE, FT_EVALB
    XF = a.xf
    FW = a.fw
    POSB = bool(a.posb) or a.posaux > 0
    FTYPE = a.ftype
    FT_EVALB = a.ft_evalB

    cfg = dict(
        arch=a.arch,
        loss=a.loss,
        d=a.d,
        heads=a.heads,
        hl=a.hl,
        cl=a.cl,
        drop=a.drop,
        hcap=a.hcap,
        k_int=a.k_int,
        cand_sa=not a.no_cand_sa,
        sim=not a.no_sim,
        use_user=not a.no_user,
        simbias=a.simbias,
        prof=a.prof,
        sim2=a.sim2,
        ccbias=a.ccbias,
        topk=a.topk,
        lmet=a.lmet,
        lm_asym=a.lm_asym,
        lm_mlp=a.lm_mlp,
        lm_bias=a.lm_bias,
        lm_cc=a.lm_cc,
        simz=a.simz,
        xf=a.xf,
        posb=a.posb,
        posaux=a.posaux,
        auxends=a.auxends,
        auxw=a.auxw,
        ftype=a.ftype,
        bs=a.bs,
        budget=a.budget,
        wd=a.wd,
        clip=a.clip,
        ebs=512,
        ebudget=a.budget * 2,
        gather=not a.gpu_table,
        workers=a.workers,
        log_every=a.log_every,
        amp=not a.no_amp and a.device == 'cuda',
        amp_dtype=torch.bfloat16 if a.bf16 else torch.float16,
    )
    out = f'{a.out}/{a.name}'
    os.makedirs(out, exist_ok=True)
    lf = open(f'{out}/log.txt', 'a')

    def log(m):
        m = f'[{time.strftime("%H:%M:%S")}] {m}'
        print(m, flush=True)
        lf.write(m + '\n')
        lf.flush()

    log('ARGS ' + json.dumps(vars(a)))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device)
    root = a.root
    val = load_part(root, 'val')
    test = load_part(root, 'test')
    model = build(cfg, dev, root)
    log(f'params {sum(p.numel() for n_, p in model.named_parameters()) / 1e6:.2f}M')
    jcfg = {k: (str(v) if k == 'amp_dtype' else v) for k, v in cfg.items()}
    json.dump(jcfg, open(f'{out}/cfg.json', 'w'))
    vday = (val['ts'].astype(np.int64) + 3 * 3600) // 86400
    v_early = np.where(vday <= vday.min() + 1)[0]
    v_late = np.where(vday > vday.min() + 1)[0]
    vt = np.asarray(val['c_target'])

    pre_path = a.ckpt or f'{out}/pre.pt'
    if a.stage == 'ftw':
        # domain adaptation: continue training a finished model on train feeds sampled proportionally to their
        # covariate-shift weight (test-like feeds), low LR; then plain zero-shot evaluation / prediction
        load_state(model, torch.load(a.ckpt, map_location=dev)['model'])
        train = load_part(root, 'train')
        w = np.load(f'{root}/train/{a.ftw_w}.npy').astype(np.float64)
        n = len(w)
        k = int(n * a.ftw_frac)
        idx = np.sort(np.random.default_rng(a.seed + 5).choice(n, k, replace=False, p=w / w.sum()))
        log(f'ftw: {k} train feeds sampled by weight, mean M {np.diff(train["c_off"])[idx].mean():.1f}')
        ema = EMA(model, a.ema)

        def ev(tag):
            cur = {k_: v.clone() for k_, v in model.state_dict().items() if k_ in ema.shadow}
            load_state(model, ema.shadow)
            evaluate(model, root, val, cfg, dev, log, 'ftw-ema ' + tag)
            load_state(model, cur)

        train_loop(
            model,
            root,
            'train',
            train,
            idx,
            cfg,
            dev,
            log,
            a.ftw_epochs,
            a.ftw_lr,
            500,
            ema=ema,
            eval_fn=ev,
            eval_every=a.eval_every,
            seed=a.seed + 3,
        )
        load_state(model, ema.shadow)
        torch.save({'model': ema.state(), 'cfg': jcfg}, f'{out}/pre.pt')
        r0, sc0 = evaluate(model, root, val, cfg, dev, log, 'zero-shot')
        np.save(f'{out}/val_zs.npy', sc0)
        np.save(f'{out}/test_zs.npy', predict(model, root, 'test', test, np.arange(len(test['feed_id'])), cfg, dev))
        log(f'RESULT {a.name} zs_late {r0["late"]:.5f} zs_early {r0["early"]:.5f} all {r0["all"]:.5f}')
        log('DONE')
        return
    if a.stage in ('all', 'pre'):
        train = load_part(root, 'train')
        n = len(train['feed_id'])
        idx = np.arange(int(n * a.train_from), n)
        if a.train_frac < 1:
            idx = np.sort(np.random.default_rng(a.seed + 1).choice(idx, int(len(idx) * a.train_frac), replace=False))
        log(f'train feeds {len(idx)}')
        ema = EMA(model, a.ema)
        hist = []

        def ev(tag):
            cur = {k: v.clone() for k, v in model.state_dict().items() if k in ema.shadow}
            load_state(model, ema.shadow)
            r, _ = evaluate(model, root, val, cfg, dev, log, 'pre-ema ' + tag)
            hist.append((tag, r))
            torch.save({'model': ema.state(), 'cfg': jcfg, 'hist': hist}, pre_path)
            load_state(model, cur)

        train_loop(
            model,
            root,
            'train',
            train,
            idx,
            cfg,
            dev,
            log,
            a.epochs,
            a.lr,
            a.warm,
            ema=ema,
            eval_fn=ev,
            eval_every=a.eval_every,
            seed=a.seed,
        )
        load_state(model, ema.shadow)
        torch.save({'model': ema.state(), 'cfg': jcfg, 'hist': hist}, pre_path)
        del train
    if a.stage == 'pre':
        return
    sd0 = torch.load(pre_path, map_location=dev)['model']
    load_state(model, sd0)
    if a.stage == 'pl':
        # self-training: hard labels on one part of val + soft teacher labels on unlabeled feeds
        cfg['loss'] = 'softmax'
        nv = len(val['feed_id'])
        allv = np.arange(nv)
        ftw = max(5, int(0.1 * a.ft_epochs * nv / a.ft_bs))

        def ftpl(idx, extra):
            load_state(model, sd0)
            train_loop(
                model,
                root,
                'val',
                val,
                idx,
                cfg,
                dev,
                log,
                a.ft_epochs,
                a.ft_lr,
                ftw,
                bs=a.ft_bs,
                budget=a.budget // 2,
                seed=a.seed + 7,
                extra=extra,
            )
            return predict(model, root, 'val', val, allv, cfg, dev)

        vsoft = a.pl_val
        # soft val labels go through a symlinked part dir 'valsoft' (same arrays as val, c_target replaced by the teacher)
        if not os.path.exists(f'{root}/valsoft'):
            os.symlink('val', f'{root}/valsoft')
        scA = ftpl(v_early, [('valsoft', val, v_late, vsoft)])
        ndA = ndcg_flat(scA, vt, val['c_off'])
        scB = ftpl(v_late, [('valsoft', val, v_early, vsoft)])
        ndB = ndcg_flat(scB, vt, val['c_off'])
        log(
            f'RESULT_PL {a.name} hard(early)+soft(late)->late {ndA[v_late].mean():.5f} | hard(late)+soft(early)->early {ndB[v_early].mean():.5f}'
        )
        cflat = np.repeat(allv, np.diff(val['c_off']))
        oof = scA.copy()
        ie = np.isin(cflat, v_early)
        oof[ie] = scB[ie]
        np.save(f'{out}/val_oof_pl.npy', oof)
        if a.pl_test:
            load_state(model, sd0)
            train_loop(
                model,
                root,
                'val',
                val,
                allv,
                cfg,
                dev,
                log,
                a.ft_epochs,
                a.ft_lr,
                ftw,
                bs=a.ft_bs,
                budget=a.budget // 2,
                seed=a.seed + 7,
                extra=[('test', test, np.arange(len(test['feed_id'])), a.pl_test)],
            )
            np.save(f'{out}/test_pl.npy', predict(model, root, 'test', test, np.arange(len(test['feed_id'])), cfg, dev))
            torch.save(
                {'model': {k: v for k, v in model.state_dict().items() if k != 'E'}, 'cfg': jcfg}, f'{out}/final_pl.pt'
            )
        log('DONE')
        return
    r0, sc0 = evaluate(model, root, val, cfg, dev, log, 'zero-shot')
    np.save(f'{out}/val_zs.npy', sc0)
    if a.posaux:
        np.save(
            f'{out}/val_aux.npy',
            predict(model, root, 'val', val, np.arange(len(val['feed_id'])), cfg, dev, want_aux=True)[1],
        )
        tz, ta = predict(model, root, 'test', test, np.arange(len(test['feed_id'])), cfg, dev, want_aux=True)
        np.save(f'{out}/test_zs.npy', tz)
        np.save(f'{out}/test_aux.npy', ta)
    else:
        np.save(f'{out}/test_zs.npy', predict(model, root, 'test', test, np.arange(len(test['feed_id'])), cfg, dev))
    if a.no_ft:
        log(f'RESULT {a.name} zs_late {r0["late"]:.5f} zs_early {r0["early"]:.5f} all {r0["all"]:.5f}')
        log('DONE')
        return
    if a.ft_loss:
        cfg['loss'] = a.ft_loss
    res = {'zs': r0}
    ftw = max(5, int(0.1 * a.ft_epochs * len(v_early) / a.ft_bs))

    def ft(idx, tag, ev=True):
        load_state(model, sd0)
        hist = []
        fn = None
        if ev:

            def fn(t):
                r, _ = evaluate(model, root, val, cfg, dev, log, f'ft-{tag} {t}')
                hist.append(r)

        train_loop(
            model,
            root,
            'val',
            val,
            idx,
            cfg,
            dev,
            log,
            a.ft_epochs,
            a.ft_lr,
            ftw,
            eval_fn=fn,
            bs=a.ft_bs,
            budget=a.budget // 2,
            seed=a.seed + 7,
        )
        return hist

    # A: fine-tune on early day, check on late day (honest number)
    h = ft(v_early, 'early')
    scA = predict(model, root, 'val', val, np.arange(len(val['feed_id'])), cfg, dev)
    ndA = ndcg_flat(scA, vt, val['c_off'])
    res['ft_early_hist'] = h
    res['late_after_ft_early'] = float(ndA[v_late].mean())
    # B: reverse (fine-tune on late, check on early) -> gives OOF preds for the whole val
    h = ft(v_late, 'late')
    scB = predict(model, root, 'val', val, np.arange(len(val['feed_id'])), cfg, dev)
    ndB = ndcg_flat(scB, vt, val['c_off'])
    res['ft_late_hist'] = h
    res['early_after_ft_late'] = float(ndB[v_early].mean())
    oof = scA.copy()
    cflat = np.repeat(np.arange(len(val['feed_id'])), np.diff(val['c_off']))
    is_early_c = np.isin(cflat, v_early)
    oof[is_early_c] = scB[is_early_c]
    np.save(f'{out}/val_oof.npy', oof)
    log(
        f'RESULT {a.name} zs_late {r0["late"]:.5f} zs_early {r0["early"]:.5f} | FT early->late {res["late_after_ft_early"]:.5f} | FT late->early {res["early_after_ft_late"]:.5f}'
    )
    # C: fine-tune on all val -> test
    ft(np.arange(len(val['feed_id'])), 'all', ev=False)
    torch.save({'model': {k: v for k, v in model.state_dict().items() if k != 'E'}, 'cfg': jcfg}, f'{out}/final.pt')
    np.save(f'{out}/test_ft.npy', predict(model, root, 'test', test, np.arange(len(test['feed_id'])), cfg, dev))
    json.dump(res, open(f'{out}/result.json', 'w'))
    log('DONE')


if __name__ == '__main__':
    main()
