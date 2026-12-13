from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import common as C
from .feats import NAMES as XC_NAMES, feats_batch
from .stats import N_STATS, StatsTable, eval_delta, train_delta

N_SIM = 16
SIM_NAMES = [
    'max4',
    'max16',
    'max64',
    'max256',
    'top5',
    'share08',
    'n09',
    'max_cat',
    'max_typ1',
    'max_other',
    'arg_rec',
    'cat8',
    'cat32',
    'cat256',
    'cat_last',
    'cat_decay',
]
N_XC = len(XC_NAMES)
N_LEAF_D = 8
N_LEN = 10
LEN_EDGES = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def len_bucket(n: torch.Tensor) -> torch.Tensor:
    """history-length bucket: 0 = empty history, k = [2^(k-1), 2^k) events, 9 = 256 events (integer comparisons only, so the
    bucket is the same on every device)"""
    return (n.unsqueeze(-1) >= torch.tensor(LEN_EDGES, device=n.device)).sum(-1)


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


class Store:
    """CSR store written by store.build_store. Per candidate the model gets x = [30 candidate features (feats.feats_batch, from
    f1–f5 and categories) | 19 item statistics as of a cutoff day (stats.StatsTable, if given) | extra columns of xs.npy, if any].
    Train stores (folder name train_*) draw the statistics' staleness per (feed, epoch); val / test use the real one.
    teacher: name of a teacher_<name>.npy in the store (teacher.py) -> batches carry "kd", the teacher's log-probabilities.
    syn_col: append the flag column «synthetic feed» (0 here; synth.SynView feeds give 1) — for models trained with --syn.
    stats built with win / two (stats.py): 20 statistic columns; two also draws the train staleness on {3..10} for every feed.
    eval_shift: val / test statistics as of `eval_shift` days before the end of train (see __init__); 0 = off.
    leaves: a leaves.LeafModel -> batches carry "leaf" int64 [B, M, trees], the leaf of every tree the candidate falls into
            (id = 1 + tree * max_leaves + leaf; 0 = padding), computed from leaf_features — the inputs the trees were fitted on.
            The feeds of the store the trees were fitted on get all-zero leaves: the trees have seen their labels there (a leaf
            would leak the click), and the network also learns to rank without the input."""

    def __init__(
        self,
        path,
        lmax: int = 256,
        stats=None,
        seed: int = 0,
        teacher: str | None = None,
        syn_col: bool = False,
        leaves=None,
        eval_shift: int = 0,
    ):
        fe = np.load(path / 'feeds.npz')
        c = np.load(path / 'cand.npz')
        h = np.load(path / 'hist.npz')
        self.feed_id, self.ts, self.user_id, self.uemb = fe['feed_id'], fe['ts'], fe['user_id'], fe['uemb']
        self.day = C.msk_day(self.ts)
        self.c_off, self.h_off = fe['c_off'], fe['h_off']
        self.M, self.L = np.diff(self.c_off), np.minimum(np.diff(self.h_off), lmax)
        self.c_eidx, self.c_cat, self.tgt, self.pos, self.item, self.f = (
            c['eidx'],
            c['cat'],
            c['tgt'],
            c['pos'],
            c['item'],
            c['f'],
        )
        self.h_eidx, self.h_cat, self.h_typ, self.h_src = h['eidx'], h['cat'], h['typ'], h['src']
        self.stats, self.seed, self.is_train = stats, seed, path.name.startswith('train')

        self.eval_shift = int(eval_shift)
        if self.eval_shift < 0 or (self.eval_shift and (self.is_train or stats is None)):
            raise ValueError(
                'eval_shift: a non-negative number of days, for val / test stores of a model that reads the statistics'
            )
        self.xs = np.load(path / 'xs.npy', mmap_mode='r') if (path / 'xs.npy').exists() else None

        self.xc16 = np.load(path / 'xc16.npy', mmap_mode='r') if (path / 'xc16.npy').exists() else None
        if self.xc16 is not None and self.xc16.shape != (len(c['item']), N_XC):
            raise ValueError(
                f'{path / "xc16.npy"}: shape {self.xc16.shape}, store has {len(c["item"])} candidates x {N_XC}'
            )
        self.syn_col = syn_col
        n_stats = getattr(stats, 'n_stats', N_STATS) if stats is not None else 0
        self.two = bool(getattr(stats, 'two', False))
        self.n_x = N_XC + n_stats + (self.xs.shape[1] if self.xs is not None else 0) + int(syn_col)
        self.leaves, self.n_leaf_x = leaves, N_XC + n_stats
        self.leaf_off = leaves is not None and path.name == leaves.fit_tag
        if leaves is not None and (leaves.stats != stats_mode(stats) or leaves.n_feat != self.n_leaf_x + N_SIM):
            raise ValueError(
                f'leaf model {leaves.name!r} was fitted on {leaves.n_feat} features with statistics {leaves.stats!r}; '
                f'this store gives {self.n_leaf_x + N_SIM} with statistics {stats_mode(stats)!r}: fit the trees with '
                "the model's --stats / --stats_win / --stats2 flags"
            )
        if (path / 'emb.npy').exists():
            self.emb = np.load(path / 'emb.npy', mmap_mode='r')
        else:
            self.emb = C.emb_table((path / 'emb_split.txt').read_text().strip())
        self.n = len(self.M)
        self.npos = np.add.reduceat(self.tgt.astype(np.int32), self.c_off[:-1]) if self.M.min() > 0 else None
        self.kd = None
        if teacher:
            tp = path / f'teacher_{teacher}.npy'
            if not tp.exists():
                raise FileNotFoundError(f'{tp} missing: build it with `avito-ranker-v2 teacher {teacher} <model tags>`')
            self.kd = np.load(tp)
            assert len(self.kd) == len(self.item), f'{tp}: {len(self.kd)} rows for {len(self.item)} candidates'

    def delta(self, idx: np.ndarray, epoch: int = 0) -> np.ndarray:
        """staleness of the item statistics per feed (0 = none for this feed)"""
        if self.is_train:
            if self.two:
                return train_delta(self.feed_id[idx], self.day[idx], epoch, self.seed, two=True)
            return train_delta(self.feed_id[idx], self.day[idx], epoch, self.seed)
        return eval_delta(self.day[idx]) + self.eval_shift

    def batch_np(self, idx: np.ndarray, epoch: int = 0) -> dict:
        """numpy arrays of one padded batch (CPU only, safe to run in a prefetch thread)"""
        M, L = self.M[idx], self.L[idx]
        Mm, Lm = int(M.max()), max(int(L.max()), 1)
        j = np.arange(Mm)
        cv = j[None] < M[:, None]
        ci = np.where(cv, self.c_off[idx][:, None] + j[None], 0)
        k = np.arange(Lm)
        hv = k[None] < L[:, None]
        hi = np.where(hv, self.h_off[idx][:, None] + k[None], 0)
        ce, he = self.c_eidx[ci], self.h_eidx[hi]
        out = dict(
            c_valid=cv,
            h_valid=hv & (he >= 0),
            h_any=hv,
            c_emb=self.emb[np.maximum(ce, 0)],
            c_has=ce >= 0,
            h_emb=self.emb[np.maximum(he, 0)],
            c_cat=self.c_cat[ci].astype(np.int64),
            h_cat=self.h_cat[hi].astype(np.int64),
            h_typ=self.h_typ[hi].astype(np.int64),
            h_src=self.h_src[hi].astype(np.int64),
            xc=self.xc_batch(idx, ci, cv, epoch),
            u=self.uemb[idx],
            pos=np.clip(self.pos[ci], 0, 299).astype(np.int64),
            tgt=self.tgt[ci].astype(np.float32) * cv,
        )
        if self.kd is not None:
            out['kd'] = np.where(cv, self.kd[ci].astype(np.float32), 0.0).astype(np.float32)
        if self.leaves is not None:
            out['leaf'] = np.zeros(cv.shape + (self.leaves.n_trees,), np.int64)
            if not self.leaf_off:
                out['leaf'][cv] = self.leaves.ids(leaf_features(out, self.n_leaf_x))
        return out

    def xc_batch(self, idx: np.ndarray, ci: np.ndarray, cv: np.ndarray, epoch: int = 0) -> np.ndarray:
        if self.xc16 is not None:
            x0 = np.asarray(self.xc16[ci], np.float32)
            x0[~cv] = 0.0
        else:
            x0 = feats_batch(self.f[ci], self.c_cat[ci], cv)
        parts = [x0]
        if self.stats is not None:
            parts.append(self.stats.features(self.item[ci], self.day[idx], self.delta(idx, epoch), cv))
        if self.xs is not None:
            parts.append(np.asarray(self.xs[ci], np.float32))
        if self.syn_col:
            parts.append(np.zeros(cv.shape + (1,), np.float32))
        return np.concatenate(parts, -1) if len(parts) > 1 else parts[0]

    def batch(self, idx: np.ndarray, device, epoch: int = 0) -> dict:
        return to_device(self.batch_np(idx, epoch), device)


FLOAT_KEYS = ('c_emb', 'h_emb', 'xc', 'u', 'tgt', 'kd', 'phi')


def stats_mode(stats) -> str:
    """how a store reads the item statistics: "off", "on" (19 columns), "win" (+ window length), "two" (+ forward side)"""
    if stats is None:
        return 'off'
    return 'two' if getattr(stats, 'two', False) else 'win' if getattr(stats, 'win', False) else 'on'


def store_kwargs(cfg: dict, cache: dict | None = None) -> dict:
    """Keyword arguments of Store(path, cfg["lmax"], **kw) that give a model of the saved config `cfg` exactly its training
    inputs: the statistics table read with the model's flags (stats, stats_win, stats2), the synthetic-flag column, the tree-leaf
    model (leaves) — the one place that knows them, used by training and by every scorer. Train stores additionally take seed= and
    teacher=. Configs of older models lack the later keys = those inputs off.
    cache: a dict kept by a caller that builds stores for several models (teacher.py): tables and leaf models are loaded once,
    a table wanted with other flags shares the arrays (StatsTable.variant)."""
    cache = {} if cache is None else cache
    stats = None
    if cfg.get('stats'):
        two, win = bool(cfg.get('stats2')), bool(cfg.get('stats_win') or cfg.get('stats2'))
        if ('stats', two, win) not in cache:
            loaded = [v for k, v in cache.items() if k[0] == 'stats']
            base = next((v for v in loaded if v.mir is not None), loaded[0] if loaded else None)
            cache[('stats', two, win)] = StatsTable(two=two, win=win) if base is None else base.variant(two, win)
        stats = cache[('stats', two, win)]
    leaves = None
    if cfg.get('leaves'):
        from .leaves import LeafModel

        if ('leaves', cfg['leaves']) not in cache:
            cache[('leaves', cfg['leaves'])] = LeafModel.load(cfg['leaves'])
        leaves = cache[('leaves', cfg['leaves'])]
        if cfg.get('leaves_id') and cfg['leaves_id'] != leaves.digest:
            raise ValueError(
                f'leaves_{cfg["leaves"]}.npz holds other trees ({leaves.digest}) than the model was trained with '
                f'({cfg["leaves_id"]}): the file was refitted after the training'
            )
    return dict(stats=stats, syn_col=bool(cfg.get('syn_col')), leaves=leaves)


def build_xc_cache(path, workers: int = 8, budget: int = 12000, log=print):
    """<store>/xc16.npy: the 30 candidate features of every row (feats_batch over length-sorted batches of whole feeds, in forked
    worker processes), float16 — exactly the values feats_batch returns. Skipped when a cache of the right shape exists."""
    import time
    from pathlib import Path
    from .infer import eval_batches, ordered_map

    path = Path(path)
    dst = path / 'xc16.npy'
    st = Store(path)
    if st.xc16 is not None:
        log(f'{path.name}: xc16.npy ready, skipped')
        return dst
    t0 = time.time()
    tmp = path / 'xc16.tmp.npy'
    out = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=(len(st.item), N_XC))
    bl = eval_batches(st, budget)

    def one(bi):
        M = st.M[bi]
        Mm = int(M.max())
        j = np.arange(Mm)
        cv = j[None] < M[:, None]
        ci = np.where(cv, st.c_off[bi][:, None] + j[None], 0)
        return ci[cv], feats_batch(st.f[ci], st.c_cat[ci], cv)[cv].astype(np.float16)

    for rows, x in ordered_map(one, bl, workers, processes=True):
        out[rows] = x
    out.flush()
    del out
    tmp.replace(dst)
    log(f'{path.name}: xc16.npy {len(st.item)} rows ({time.time() - t0:.0f}s)')
    return dst


def to_device(nb: dict, device) -> dict:
    out = {}
    for k, a in nb.items():
        t = torch.from_numpy(np.ascontiguousarray(a))
        out[k] = t.to(device, torch.float32, non_blocking=True) if k in FLOAT_KEYS else t.to(device, non_blocking=True)
    return out


def sim_features(S: torch.Tensor, hv: torch.Tensor, same_cat: torch.Tensor, typ1: torch.Tensor) -> torch.Tensor:
    """S [B,M,L] cosine candidate x history (newest first); hv [B,1,L] valid; -> [B,M,N_SIM]"""
    neg = torch.tensor(-1.0, device=S.device)
    Sm = torch.where(hv, S, neg)
    L = S.shape[-1]
    feats = []
    for w in (4, 16, 64, 256):
        feats.append(Sm[..., : min(w, L)].amax(-1))

    feats.append(F.pad(Sm, (0, max(0, 5 - L)), value=-1.0).topk(5, dim=-1).values.mean(-1))
    n = hv.sum(-1).clamp_min(1)
    feats.append(((S > 0.8) & hv).sum(-1) / n)
    feats.append(((S > 0.9) & hv).sum(-1).clamp(max=20) / 20)
    feats.append(torch.where(hv & same_cat, S, neg).amax(-1))
    feats.append(torch.where(hv & typ1, S, neg).amax(-1))
    feats.append(torch.where(hv & ~typ1, S, neg).amax(-1))
    rec = torch.arange(L, device=S.device).float()
    am = Sm.argmax(-1).float()
    feats.append(torch.log1p(am) / np.log(257))
    sc = (same_cat & hv).float()
    for w in (8, 32, 256):
        feats.append(sc[..., : min(w, L)].sum(-1) / n.clamp(max=w))
    feats.append(sc[..., :1].squeeze(-1) if L > 0 else torch.zeros_like(feats[0]))
    feats.append((sc * torch.exp(-rec / 32)).sum(-1) / 5)
    return torch.stack(feats, -1)


def similarity(b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """cosine geometry of a batch: unit candidate [B,M,128] and history [B,L,128] embeddings (missing ones zero), S [B,M,L] and the
    N_SIM similarity features [B,M,N_SIM] — the one code path of IRS.forward and of the tree-leaf inputs (sim_np)"""
    hv = b['h_valid']
    ce = unit(b['c_emb']) * b['c_has'].unsqueeze(-1)
    he = unit(b['h_emb']) * hv.unsqueeze(-1)
    S = torch.einsum('bmd,bld->bml', ce, he)
    same_cat = b['c_cat'].unsqueeze(-1) == b['h_cat'].unsqueeze(1)
    sf = sim_features(S, hv.unsqueeze(1), same_cat, (b['h_typ'] == 1).unsqueeze(1))
    return ce, he, S, sf


def sim_np(nb: dict) -> np.ndarray:
    """the N_SIM similarity features of a numpy batch [B, M, N_SIM] float32: `similarity` on the CPU, i.e. what IRS computes from the
    embeddings (CPU on purpose: the same numbers when the trees are fitted and in every batch, whatever the training device)"""
    keys = ('c_emb', 'c_has', 'h_emb', 'h_valid', 'c_cat', 'h_cat', 'h_typ')
    with torch.no_grad():
        return similarity(to_device({k: nb[k] for k in keys}, torch.device('cpu')))[3].numpy()


def leaf_features(nb: dict, n_base: int) -> np.ndarray:
    """inputs of the tree model (leaves.py) for the VALID candidates of a numpy batch, [rows, n_base + N_SIM] float32: the first
    n_base columns of xc (candidate features [+ item statistics]; never the extra or the synthetic-flag columns) + the similarity
    features; np.nan_to_num as at the fit. One function for the fit and for Store.batch_np, so both see the same numbers."""
    cv = nb['c_valid']
    return np.nan_to_num(np.concatenate([nb['xc'][..., :n_base][cv], sim_np(nb)[cv]], -1))


class CrossLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x0, x):
        return x0 * self.lin(x) + x


class IRS(nn.Module):
    def __init__(
        self,
        n_x: int,
        d: int = 128,
        heads: int = 4,
        dropout: float = 0.1,
        aux: bool = False,
        syn_head: bool = False,
        syn_bias: bool = False,
        len_attn: bool = False,
        leaves: tuple[int, int] | None = None,
    ):
        """aux: a second output on the head's last hidden layer, trained on the production (display) order of train feeds
        (production_order_loss) — a regulariser of the shared representation, never used for ranking.
        syn_head: an own output layer for synthetic feeds (train --syn_head) on the same last hidden layer, so the synthetic task shares
        the representation but not the ranking output; never used for ranking.
        syn_bias: a «bias tower» added to the scores of synthetic feeds only (train --syn_bias): a small MLP on the 16 similarity features
        of the candidate to the history, so the synthetic shortcut (the inserted click is unusually similar to the newest history
        events) is explained there and not by the ranking model (product of experts); dropped at inference.
        len_attn: length-aware target attention (train --len_attn). The plain model reads a history of 3 events and one of 256 with
        the same attention sharpness and the same weight of the cosine prior, and never sees the length itself. With len_attn every
        history-length bucket (len_bucket: empty, 1, 2-3, ..., 128-255, 256) has, per attention head, a factor on the cosine prior
        and a temperature of the whole attention logit, plus a length token added to the user token (the head and the cross layers
        then know how much history stands behind the similarity features). All three start at zero, so the model begins as exactly
        the plain one (same initial weights, same random stream) and departs only where the click gradient asks for it.
        leaves = (trees, max_leaves): tree-leaf inputs (train --leaves, leaves.py). A boosted
        tree model fitted on the candidate features gives, per tree, the leaf the candidate falls into (b["leaf"], Store(leaves=));
        each (tree, leaf) has an embedding, their mean over the trees goes through a bias-free linear layer and is added to the
        candidate token — the network gets the trees' feature interactions as one more input. The layer starts at zero and
        all-zero leaves (padding; the store the trees were fitted on) add exactly nothing, so the model begins as the one
        without leaves; created last (every other weight keeps its initial value)."""
        super().__init__()
        self.d, self.heads = d, heads
        self.cat = nn.Embedding(64, 16)
        self.typ = nn.Embedding(16, 8)
        self.src = nn.Embedding(32, 8)
        self.rec = nn.Embedding(9, 8)
        self.c_in = nn.Linear(128 + 16, d)
        self.h_in = nn.Linear(128 + 16 + 8 + 8 + 8, d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.cos_scale = nn.Parameter(torch.full((heads,), 8.0))
        self.x_mlp = nn.Sequential(nn.Linear(n_x, 128), nn.GELU(), nn.Linear(128, d))
        self.u_in = nn.Linear(128, d)
        self.tok = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.LayerNorm(d))
        self.seeds = nn.Parameter(torch.randn(4, d) * 0.02)
        self.pma = nn.MultiheadAttention(d, heads, batch_first=True, dropout=dropout)
        din = d + d + d + 4 * d + N_SIM + 1 + d
        self.norm = nn.LayerNorm(din)
        self.cross = nn.ModuleList([CrossLayer(din) for _ in range(2)])
        self.mlp = nn.Sequential(
            nn.Linear(din, 512), nn.GELU(), nn.Dropout(dropout), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1)
        )
        self.pos = nn.Embedding(300, 1)
        nn.init.zeros_(self.pos.weight)
        self.aux_out = nn.Linear(256, 1) if aux else None
        self.syn_out = nn.Linear(256, 1) if syn_head else None
        self.syn_bias = nn.Sequential(nn.Linear(N_SIM, 32), nn.GELU(), nn.Linear(32, 1)) if syn_bias else None

        self.len_scale = nn.Parameter(torch.zeros(N_LEN, heads)) if len_attn else None
        self.len_temp = nn.Parameter(torch.zeros(N_LEN, heads)) if len_attn else None
        self.len_tok = nn.Parameter(torch.zeros(N_LEN, d)) if len_attn else None

        self.leaf_emb = nn.Embedding(1 + leaves[0] * leaves[1], N_LEAF_D, padding_idx=0) if leaves else None
        self.leaf_out = nn.Linear(N_LEAF_D, d, bias=False) if leaves else None
        if leaves:
            nn.init.zeros_(self.leaf_out.weight)

    @classmethod
    def from_cfg(cls, cfg: dict) -> 'IRS':
        """the model of a saved config (train.py's cfg, any generation: a key an older file lacks = that option off)"""
        lv = cfg.get('leaves_shape') if cfg.get('leaves') else None
        return cls(
            n_x=cfg['n_x'],
            d=cfg['d'],
            aux=bool(cfg.get('aux', False)),
            syn_head=bool(cfg.get('syn_head', False)),
            syn_bias=bool(cfg.get('syn_bias', False)),
            len_attn=bool(cfg.get('len_attn', False)),
            leaves=(int(lv[0]), int(lv[1])) if lv else None,
        )

    def forward(self, b: dict, use_pos: bool = False, return_aux: bool = False, syn: bool = False):
        """[B, M] score (padding -1e4); with return_aux (models built with aux) -> (score, production-order score);
        syn (models built with syn_head): the score of the synthetic-feed head instead of the ranking head"""
        cv, hv = b['c_valid'], b['h_valid']
        ce, he, S, sf = similarity(b)
        u = unit(b['u'])
        B, M, _ = ce.shape
        L = he.shape[1]
        cos_u = (ce * u.unsqueeze(1)).sum(-1, keepdim=True)
        rec = torch.clamp(torch.log2(torch.arange(L, device=ce.device).float() + 1).long(), max=8)
        c_tok = self.c_in(torch.cat([ce, self.cat(b['c_cat'])], -1))
        h_tok = self.h_in(
            torch.cat(
                [he, self.cat(b['h_cat']), self.typ(b['h_typ']), self.src(b['h_src']), self.rec(rec).expand(B, L, -1)],
                -1,
            )
        )
        dh = self.d // self.heads
        q = self.q(c_tok).view(B, M, self.heads, dh).transpose(1, 2)
        k = self.k(h_tok).view(B, L, self.heads, dh).transpose(1, 2)
        v = self.v(h_tok).view(B, L, self.heads, dh).transpose(1, 2)
        lb = None
        if self.len_scale is not None:
            lb = len_bucket((b['h_any'] if 'h_any' in b else hv).sum(-1))
        logits = q @ k.transpose(-1, -2) / dh**0.5
        if lb is None:
            logits = logits + self.cos_scale.view(1, -1, 1, 1) * S.unsqueeze(1)
        else:
            cs = (self.cos_scale.view(1, -1) * torch.exp(self.len_scale[lb])).view(B, self.heads, 1, 1)
            logits = (logits + cs * S.unsqueeze(1)) * torch.exp(self.len_temp[lb]).view(B, self.heads, 1, 1)
        logits = logits.masked_fill(~hv.view(B, 1, 1, L), -1e4)
        att = torch.softmax(logits, -1) * hv.any(-1).view(B, 1, 1, 1)
        a = (att @ v).transpose(1, 2).reshape(B, M, self.d)
        x = self.x_mlp(b['xc'])
        tok = self.tok(torch.cat([c_tok, x, a], -1))
        if self.leaf_emb is not None:
            tok = tok + self.leaf_out(self.leaf_emb(b['leaf']).mean(-2))
        seeds = self.seeds.unsqueeze(0).expand(B, -1, -1)
        ctx, _ = self.pma(seeds, tok, tok, key_padding_mask=~cv)
        ctx = ctx.reshape(B, 1, -1).expand(B, M, -1)
        uu = self.u_in(u).unsqueeze(1).expand(B, M, -1)
        if lb is not None:
            uu = uu + self.len_tok[lb].unsqueeze(1)
        z = self.norm(
            torch.cat(
                [
                    tok,
                    a,
                    uu,
                    ctx,
                    sf,
                    cos_u,
                    tok - (tok * cv.unsqueeze(-1)).sum(1, keepdim=True) / cv.sum(1, keepdim=True).unsqueeze(-1),
                ],
                -1,
            )
        )
        z0 = z
        for layer in self.cross:
            z = layer(z0, z)
        aux = None
        if syn and self.syn_out is not None:
            s = self.syn_out(self.mlp[:-1](z)).squeeze(-1)
        elif return_aux and self.aux_out is not None:
            hidden = self.mlp[:-1](z)
            s = self.mlp[-1](hidden).squeeze(-1)
            aux = self.aux_out(hidden).squeeze(-1).masked_fill(~cv, -1e4)
        else:
            s = self.mlp(z).squeeze(-1)
        if syn and self.syn_bias is not None:
            s = s + self.syn_bias(sf).squeeze(-1)
        if use_pos:
            s = s + self.pos(b['pos']).squeeze(-1)
        s = s.masked_fill(~cv, -1e4)
        return (s, aux) if return_aux else s


def listwise_loss(s: torch.Tensor, b: dict) -> torch.Tensor:
    y = b['tgt']
    n = y.sum(-1)
    keep = n > 0
    lse = torch.logsumexp(s, -1)
    ll = ((s - lse.unsqueeze(-1)) * y).sum(-1) / n.clamp_min(1)
    return -(ll[keep]).mean()


def listwise_terms(s: torch.Tensor, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """listwise_loss before its mean: the listwise CE of every feed [B] (0 for a feed without clicks), the mask of feeds with a click"""
    y = b['tgt']
    n = y.sum(-1)
    lse = torch.logsumexp(s, -1)
    return -(((s - lse.unsqueeze(-1)) * y).sum(-1) / n.clamp_min(1)), n > 0


IDCG30 = torch.cumsum(1.0 / torch.log2(torch.arange(30, dtype=torch.float64) + 2.0), 0)


def lambda_terms(s: torch.Tensor, b: dict) -> torch.Tensor:
    """LambdaRank loss of every feed [B] (train --lam): over its (clicked i, shown-but-not-clicked j) pairs the logistic loss
    log(1 + exp(−(s_i − s_j))) weighted by |ΔNDCG| of swapping the two at their CURRENT ranks, mean over the feed's pairs (0 for a
    feed without a pair). The listwise CE spreads its gradient by probability mass; this one spends it where a swap moves the
    competition metric most — the top of the list. Ranks from the detached scores (ties: the earlier slot first; counted by
    comparisons, so they are the same on every device), binary gains, discount 1 / log2(rank + 2), divided by the feed's ideal DCG
    (of min(clicks, 30) clicks, as in common.ndcg_per_feed). s [B,M] with padding masked to −1e4."""
    y, cv = b['tgt'] > 0, b['c_valid']
    sd = s.detach()
    i = torch.arange(s.shape[-1], device=s.device)
    above = (sd.unsqueeze(-2) > sd.unsqueeze(-1)) | (
        (sd.unsqueeze(-2) == sd.unsqueeze(-1)) & (i.view(1, 1, -1) < i.view(1, -1, 1))
    )
    disc = 1.0 / torch.log2(above.sum(-1).to(s.dtype) + 2.0)
    idcg = IDCG30.to(s.dtype).to(s.device)[y.sum(-1).clamp(1, 30) - 1]
    pair = (y & cv).unsqueeze(-1) & (~y & cv).unsqueeze(-2)
    w = (disc.unsqueeze(-1) - disc.unsqueeze(-2)).abs() / idcg.view(-1, 1, 1)
    loss = F.softplus(s.unsqueeze(-2) - s.unsqueeze(-1))
    return (w * loss * pair).sum((-1, -2)) / pair.sum((-1, -2)).clamp_min(1)


def feed_click_losses(s: torch.Tensor, b: dict, lam: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """the click term per feed [B]: (1 − lam) · listwise CE + lam · LambdaRank, and the mask of the feeds with a click"""
    loss, keep = listwise_terms(s, b)
    if lam > 0:
        loss = (1 - lam) * loss + lam * lambda_terms(s, b)
    return loss, keep


def click_loss(s: torch.Tensor, b: dict, lam: float = 0.0, w: torch.Tensor | None = None) -> torch.Tensor:
    """click term of a batch of real train feeds: mean over the feeds with a click of w_f · feed_click_losses (w [B]: the feed
    weights of meta.py, mean 1 over those feeds; None = 1). With lam = 0 and no weights (or weights of exactly 1) it is
    listwise_loss, bit for bit."""
    loss, keep = feed_click_losses(s, b, lam)
    return (loss[keep] if w is None else w[keep] * loss[keep]).mean()


def lambda_loss(s: torch.Tensor, b: dict) -> torch.Tensor:
    """LambdaRank loss of a batch: mean of lambda_terms over the feeds with a click"""
    return lambda_terms(s, b)[b['tgt'].sum(-1) > 0].mean()


def production_order_loss(s: torch.Tensor, pos: torch.Tensor, cv: torch.Tensor, depth: int = 30) -> torch.Tensor:
    """Plackett-Luce NLL of each feed's production (display) order: a step at the k-th shown candidate is
    logsumexp(s_k, ..., s_n) - s_k, only for candidates shown at absolute position < depth (the last one has no step); mean over a
    feed's steps, then over the feeds with at least one step. s [B,M] (padding masked), pos [B,M] display positions, cv [B,M] valid."""
    order = pos.float().masked_fill(~cv, float('inf')).argsort(dim=-1)
    v = cv.gather(-1, order)
    so = s.float().gather(-1, order).masked_fill(~v, -1e4)
    below = torch.logcumsumexp(so.flip(-1), -1).flip(-1)
    k = torch.arange(s.shape[-1], device=s.device)
    step = v & (pos.gather(-1, order) < depth) & (k < v.sum(-1, keepdim=True) - 1)
    n = step.sum(-1)
    has = n > 0
    if not bool(has.any()):
        return s.sum() * 0.0
    return (((below - so) * step).sum(-1)[has] / n[has]).mean()


def kd_loss(s: torch.Tensor, lp_t: torch.Tensor, cv: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    """T^2 * KL(teacher^(1/T) || softmax(s / T)) per feed over its valid candidates, mean over feeds (feeds without clicks included).
    s [B,M] student scores (padding masked), lp_t [B,M] teacher log-probabilities of the feed (teacher.py), cv [B,M] valid."""
    lt = (lp_t / temp).masked_fill(~cv, -1e4)
    lt = lt - torch.logsumexp(lt, -1, keepdim=True)
    ls = (s / temp).masked_fill(~cv, -1e4)
    ls = ls - torch.logsumexp(ls, -1, keepdim=True)
    pt = lt.exp() * cv
    return temp * temp * (pt * (lt - ls)).sum(-1).mean()
