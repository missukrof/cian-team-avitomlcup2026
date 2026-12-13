from __future__ import annotations

import torch

from .cluster import ClusterStats
from .data import Tables

F5_NONE, F5_FLOOR, F5_CEIL, F1_FLOOR = 0.0, 1 / 62, 61 / 62, 1 / 56


def zrank(x: torch.Tensor, cm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [B, M, F], cm [B, M] -> z-score and tie-aware percentile rank inside the feed (0 for padding)."""
    mf = cm.unsqueeze(-1).float()
    n = mf.sum(1, keepdim=True).clamp_min(1)
    mu = (x * mf).sum(1, keepdim=True) / n
    sd = (((x - mu) ** 2 * mf).sum(1, keepdim=True) / n).sqrt()
    z = ((x - mu) / (sd + 1e-4)).clamp(-6, 6) * mf
    v = cm[:, None, :, None]
    below = ((x[:, None] < x[:, :, None]) & v).sum(2).float()
    ties = ((x[:, None] == x[:, :, None]) & v).sum(2).float() - 1.0
    r = (below + 0.5 * ties.clamp_min(0)) / (n - 1).clamp_min(1)
    return z, r * mf


def _vmax(C: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """max of C [B, M, K] over the history slots allowed by ok [B, K]; 0 when none is allowed"""
    r = C.masked_fill(~ok[:, None, :], -2.0).max(-1).values
    return torch.where(r < -1.5, torch.zeros_like(r), r)


def _vtop_mean(C: torch.Tensor, ok: torch.Tensor, k: int, fill: float) -> torch.Tensor:
    t = C.masked_fill(~ok[:, None, :], fill).topk(min(k, C.shape[-1]), -1).values
    v = (t > fill + 0.5).float()
    return (t * v).sum(-1) / v.sum(-1).clamp_min(1)


@torch.no_grad()
def build_inputs(
    b: dict,
    tab: Tables,
    stats: ClusterStats | None,
    cid: torch.Tensor | None,
    item_idx: torch.Tensor | None,
    use_pmi: bool = True,
    use_expo: bool = True,
    full=None,
    fidx: torch.Tensor | None = None,
    expo_drop: torch.Tensor | None = None,
) -> dict:
    cm, hm = b['cm'], b['hm']
    B, M = cm.shape
    K = hm.shape[1]
    mf = cm.float()
    ce, cok = tab.unit(b['ceidx'])
    he, hok = tab.unit(b['heidx'])
    u = b['uemb'] / b['uemb'].norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cok, vk = cok & cm, hok & hm
    cos_cu = (ce * u[:, None]).sum(-1)
    cos_ch = ce @ he.transpose(1, 2)
    S = ce @ ce.transpose(1, 2)
    Mf, Hf = b['M'].float()[:, None], b['H'].float()[:, None]
    nv = vk.float().sum(1, keepdim=True)
    ar = torch.arange(K, device=cm.device)[None]

    f = b['f']
    fz, fr = zrank(f, cm)
    cols, names = (
        [f, fz, fr],
        [f'f{i}' for i in range(1, 6)] + [f'f{i}_z' for i in range(1, 6)] + [f'f{i}_r' for i in range(1, 6)],
    )

    def add(name, x):
        cols.append(x.unsqueeze(-1) if x.dim() == 2 else x)
        names.extend([name] if x.dim() == 2 else [f'{name}{i}' for i in range(x.shape[-1])])

    f5, f1 = f[..., 4], f[..., 0]
    add('f5_none', (f5 == F5_NONE).float())
    add('f5_floor', ((f5 - F5_FLOOR).abs() < 1e-4).float())
    add('f5_ceil', (f5 > F5_CEIL - 1e-4).float())
    add('f1_floor', ((f1 - F1_FLOOR).abs() < 1e-4).float())
    add('no_vec', (~cok).float())

    h_max = _vmax(cos_ch, vk)
    lse = (
        torch.logsumexp((5.0 * cos_ch).masked_fill(~vk[:, None, :], float('-inf')), -1) / 5.0
        - torch.log(nv.clamp_min(1)) / 5.0
    )
    lse = torch.where(nv > 0, lse, torch.zeros_like(lse))
    newest = cos_ch.masked_fill(~vk[:, None, :], 0.0)
    first = (vk & (vk.long().cumsum(1) == 1)).float()
    cos_new = (newest * first[:, None, :]).sum(-1)
    add('cos_user', cos_cu)
    add('h_max', h_max)
    add('h_max8', _vmax(cos_ch, vk & (ar < 8)))
    add('h_max32', _vmax(cos_ch, vk & (ar < 32)))
    add('h_top3', _vtop_mean(cos_ch, vk, 3, -2.0))
    add('h_lse', lse)
    add('h_mean', newest.sum(-1) / nv.clamp_min(1))
    add('h_newest', cos_new)
    add('h_none', (nv == 0).float().expand(B, M))
    for t in range(1, 11):
        add(f'h_max_t{t}', _vmax(cos_ch, vk & (b['htyp'] == t)))
    add('h_max_feed', _vmax(cos_ch, vk & (b['htyp'] == 1) & (b['hsrc'] == 1)))
    sz, sr = zrank(torch.stack([cos_cu, h_max, lse, cos_new], -1), cm)
    add('sim_z', sz)
    add('sim_r', sr)

    same = (b['hcat'][:, None, :] == b['ccat'][:, :, None]) & hm[:, None, :]
    cnt = same.float().sum(-1)
    slot = (
        torch.where(same, ar[:, None, :].expand(B, M, K), torch.full((1, 1, 1), K, dtype=torch.long, device=cm.device))
        .min(-1)
        .values
    )
    add('cat_cnt', torch.log1p(cnt))
    add('cat_share', cnt / Hf.clamp_min(1))
    add('cat_recent', torch.where(slot < K, 1.0 / (1.0 + slot.float()), torch.zeros_like(cnt)))
    for t in range(1, 11):
        add(f'cat_cnt_t{t}', torch.log1p((same & (b['htyp'] == t)[:, None, :]).float().sum(-1)))
    cz, cr = zrank(torch.log1p(cnt).unsqueeze(-1), cm)
    add('cat_cnt_z', cz)
    add('cat_cnt_r', cr)
    add('cat_feed', ((b['ccat'][:, :, None] == b['ccat'][:, None, :]) & cm[:, None, :]).float().sum(-1) / Mf)
    add('log_m', torch.log(Mf).expand(B, M))
    add('log_h', torch.log1p(Hf).expand(B, M))
    add('anon', b['anon'].float()[:, None].expand(B, M))
    add('anon_h', (b['anon'].float()[:, None] * torch.log1p(Hf)).expand(B, M))

    pair = cok[:, :, None] & cok[:, None, :] & ~torch.eye(M, dtype=torch.bool, device=cm.device)[None]
    Sv = S.masked_fill(~pair, -2.0)
    nd_max = Sv.max(-1).values
    nd_max = torch.where(nd_max < -1.5, torch.zeros_like(nd_max), nd_max)
    w = torch.exp(20.0 * (S - 1.0)) * pair.float()
    ws = w.sum(-1).clamp_min(1e-6)
    knn = lambda x: (w * x[:, None, :]).sum(-1) / ws
    knn_u, knn_h = knn(cos_cu), knn(h_max)
    add('nd_max', nd_max)
    add('nd_cnt', torch.log1p((Sv > 0.9).float().sum(-1)))
    add('nd_w', torch.log1p(w.sum(-1)))
    add('knn_u', knn_u)
    add('knn_h', knn_h)
    add('knn_f1', knn(f1))
    add('dev_u', cos_cu - knn_u)
    add('dev_h', h_max - knn_h)

    kc = min(32, K)
    wj = (0.85 ** ar[:, :kc].float()) * vk[:, :kc].float()
    for tau in (0.05, 0.2):
        A = torch.softmax((cos_ch[:, :, :kc] / tau).masked_fill(~cok[:, :, None], float('-inf')), 1)
        A = torch.nan_to_num(A)
        add(f'comp_{tau}', (A * wj[:, None, :]).sum(-1) / wj.sum(1, keepdim=True).clamp_min(1e-6) * Mf)

    pmi = None
    if stats is not None and (use_pmi or use_expo):
        has = (cid > 0)[:, None]
        if use_pmi:
            cc = stats.codes[b['ceidx'].clamp_min(0)].long()
            hc = stats.codes[b['heidx'].clamp_min(0)].long()
            K2 = stats.K * stats.K
            pv = vk[:, None, :] & cok[:, :, None] & has[:, :, None]
            pmi = (
                stats.pmi.view(-1)[cid[:, None, None] * K2 + hc[:, None, :] * stats.K + cc[:, :, None]].float()
                * pv.float()
            )
            g = (0.9 ** ar.float()) * (ar < 32).float()
            den = (pv.float() * g[:, None, :]).sum(-1).clamp_min(1e-6)
            p_sum = (pmi * g[:, None, :]).sum(-1) / den
            add('pmi_sum', p_sum)

            def pmax(mask):
                r = pmi.masked_fill(~mask, -30.0).max(-1).values
                return torch.where(r < -29.0, torch.zeros_like(r), r)

            add('pmi_max8', pmax(pv & (ar < 8)[:, None, :]))
            add('pmi_max', pmax(pv))
            add('pmi_top3', _vtop_mean(pmi.masked_fill(~pv, -30.0), torch.ones_like(vk), 3, -30.0))
            add('pmi_uni', stats.uni[cid[:, None], cc] * (cok & has).float())
            add(
                'cell_cnt',
                torch.log1p(((hc[:, None, :] == cc[:, :, None]) & vk[:, None, :] & cok[:, :, None]).float().sum(-1)),
            )
            pz, pr = zrank(p_sum.unsqueeze(-1), cm)
            add('pmi_z', pz)
            add('pmi_r', pr)
        if use_expo:
            n = stats.expo[cid[:, None], item_idx[b['ci']].long()].float() * mf
            if expo_drop is not None:
                n = n * (~expo_drop).float()
            ex = torch.log1p(n.clamp_max(50.0))
            ez, _ = zrank(ex.unsqueeze(-1), cm)
            add('expo', ex)
            add('expo_any', (n > 0).float())
            add('expo_z', ez)
        add('stats_on', has.float().expand(B, M))
    if full is not None:
        from .fullstats import full_inputs

        full_inputs(b, full, cid, fidx, add, zrank)
    X = torch.cat(cols, -1) * mf.unsqueeze(-1)
    return dict(
        X=X,
        names=names,
        ce=ce,
        he=he,
        u=u,
        cok=cok,
        vk=vk,
        cos_cu=cos_cu,
        cos_ch=cos_ch.masked_fill(~vk[:, None, :], 0.0),
        S=S * pair.float(),
        pmi=pmi,
    )
