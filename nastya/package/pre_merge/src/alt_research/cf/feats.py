from __future__ import annotations

import torch

from .tables import CFTables


def _vmax(C: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    r = C.masked_fill(~ok[:, None, :], -2.0).max(-1).values
    return torch.where(r < -1.5, torch.zeros_like(r), r)


def _topmean(C: torch.Tensor, ok: torch.Tensor, k: int) -> torch.Tensor:
    t = C.masked_fill(~ok[:, None, :], -2.0).topk(min(k, C.shape[-1]), -1).values
    v = (t > -1.5).float()
    return (t * v).sum(-1) / v.sum(-1).clamp_min(1)


def _zrank(x: torch.Tensor, cm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mf = cm.unsqueeze(-1).float()
    n = mf.sum(1, keepdim=True).clamp_min(1)
    mu = (x * mf).sum(1, keepdim=True) / n
    sd = (((x - mu) ** 2 * mf).sum(1, keepdim=True) / n).sqrt()
    z = ((x - mu) / (sd + 1e-2)).clamp(-6, 6) * mf
    v = cm[:, None, :, None]
    below = ((x[:, None] < x[:, :, None]) & v).sum(2).float()
    ties = ((x[:, None] == x[:, :, None]) & v).sum(2).float() - 1.0
    return z, (below + 0.5 * ties.clamp_min(0)) / (n - 1).clamp_min(1) * mf


@torch.no_grad()
def cf_inputs(
    b: dict,
    t: dict,
    tables: list[CFTables],
    cid: torch.Tensor,
    drop: torch.Tensor | None = None,
    with_count: bool = False,
    twin_ids: torch.Tensor | None = None,
) -> dict:
    cm, hm = b['cm'], b['hm']
    B, M = cm.shape
    K = hm.shape[1]
    dev = cm.device
    ar = torch.arange(K, device=dev)[None]
    cols, names, ZC, ZH, CH, SS, CU, OKH = [], [], [], [], [], [], [], []

    def add(name, x):
        cols.append(x.unsqueeze(-1))
        names.append(name)

    cos_content = t['cos_ch']
    hmax_content = _vmax(cos_content, t['vk'])
    for T in tables:
        n = T.name
        vc = T.vectors(b['citem'], t['ce'], t['cok'], b['ccat'], cid, 'V', drop_warm=drop, twin_ids=twin_ids)
        vh = T.vectors(b['hitem'], t['he'], t['vk'], b['hcat'], cid, 'U', typ=b['htyp'], src=b['hsrc'])
        okc, okh = vc['ok'] & cm, vh['ok'] & hm
        zc = torch.nn.functional.normalize(vc['v'], dim=-1) * okc.unsqueeze(-1)
        zh = torch.nn.functional.normalize(vh['v'], dim=-1) * okh.unsqueeze(-1)
        ch = zc @ zh.transpose(1, 2)
        S = zc @ zc.transpose(1, 2)
        w = (0.9 ** ar.float()) * okh.float()
        u = torch.nn.functional.normalize((zh * w.unsqueeze(-1)).sum(1), dim=-1)
        cu = (zc * u[:, None]).sum(-1) * okc
        ZC.append(zc)
        ZH.append(zh)
        CH.append(ch * okh[:, None, :])
        SS.append(S)
        CU.append(cu)
        OKH.append(okh)

        hmax = _vmax(ch, okh)
        nh = okh.float().sum(1, keepdim=True)
        lse = (
            torch.logsumexp((8.0 * ch).masked_fill(~okh[:, None, :], float('-inf')), -1) / 8.0
            - torch.log(nh.clamp_min(1)) / 8.0
        )
        lse = torch.where(nh > 0, lse, torch.zeros_like(lse))
        first = (okh & (okh.long().cumsum(1) == 1)).float()
        add(f'{n}_cu', cu)
        add(f'{n}_hmax', hmax)
        add(f'{n}_hmax8', _vmax(ch, okh & (ar < 8)))
        add(f'{n}_hmax32', _vmax(ch, okh & (ar < 32)))
        add(f'{n}_top3', _topmean(ch, okh, 3))
        add(f'{n}_top10', _topmean(ch, okh, 10))
        add(f'{n}_lse', lse)
        add(f'{n}_newest', (ch * first[:, None, :]).sum(-1))
        add(f'{n}_mean', (ch * w[:, None, :]).sum(-1) / w.sum(1, keepdim=True).clamp_min(1e-6))
        typ, src = b['htyp'], b['hsrc']
        add(f'{n}_hmax_feed', _vmax(ch, okh & (typ == 1) & (src == 1)))
        add(f'{n}_hmax_t1', _vmax(ch, okh & (typ == 1)))
        add(f'{n}_hmax_t24', _vmax(ch, okh & (typ >= 2) & (typ <= 4)))
        add(f'{n}_hmax_t5', _vmax(ch, okh & (typ >= 5)))
        same = (b['hcat'][:, None, :] == b['ccat'][:, :, None]) & okh[:, None, :]
        add(
            f'{n}_hmax_samecat',
            torch.where(same.any(-1), ch.masked_fill(~same, -2.0).max(-1).values, torch.zeros_like(hmax)),
        )
        oth = ~(b['hcat'][:, None, :] == b['ccat'][:, :, None]) & okh[:, None, :]
        add(
            f'{n}_hmax_othcat',
            torch.where(oth.any(-1), ch.masked_fill(~oth, -2.0).max(-1).values, torch.zeros_like(hmax)),
        )
        add(f'{n}_gap_content', hmax - hmax_content)
        pair = okc[:, :, None] & okc[:, None, :] & ~torch.eye(M, dtype=torch.bool, device=dev)[None]
        npair = pair.float().sum(-1)
        add(f'{n}_feed_central', (S * pair.float()).sum(-1) / npair.clamp_min(1))
        add(
            f'{n}_feed_dupmax',
            torch.where(npair > 0, S.masked_fill(~pair, -2.0).max(-1).values, torch.zeros_like(hmax)),
        )
        add(f'{n}_warm', vc['warm'].float())
        add(f'{n}_twin', vc['twin'].float())
        if with_count:
            add(f'{n}_logc', vc['logc'] * cm.float())
        z, r = _zrank(torch.stack([cu, hmax, lse], -1), cm)
        r = r * (cid > 0).float()[:, None, None]
        for j, nm in enumerate(('cu', 'hmax', 'lse')):
            add(f'{n}_{nm}_z', z[..., j])
            add(f'{n}_{nm}_r', r[..., j])
    add('cf_on', (cid > 0).float()[:, None].expand(B, M))
    X = torch.cat(cols, -1) * cm.unsqueeze(-1).float()
    return dict(
        X=X,
        names=names,
        zc=torch.cat(ZC, -1),
        zh=torch.cat(ZH, -1),
        ch=torch.stack(CH, 1),
        S=torch.stack(SS, 1),
        cu=torch.stack(CU, 1),
        okh=torch.stack(OKH, 1),
    )


def merge(t: dict, cf: dict | None, only: bool, cv: dict | None = None, extra: list[dict] | None = None) -> dict:
    t = dict(t)
    parts = [x for x in (cf, cv) if x is not None] + list(extra or [])
    t['X'] = torch.cat([t['X']] + [x['X'] for x in parts], -1)
    t['names'] = list(t['names']) + [n for x in parts for n in x['names']]
    ch = [cf['ch']] if cf is not None else []
    S = [cf['S']] if cf is not None else []
    cu = [cf['cu']] if cf is not None else []
    if cv is not None:
        ch.append(cv['ch'].unsqueeze(1))
        S.append(cv['S'].unsqueeze(1))
        cu.append(cv['cu'].unsqueeze(1))
    t.update(cf_ch=torch.cat(ch, 1), cf_S=torch.cat(S, 1), cf_cu=torch.cat(cu, 1))
    if cf is not None:
        t.update(cf_zc=cf['zc'], cf_zh=cf['zh'])
    if only:
        assert cf is not None, '--cf-only needs a behavioural table'
        t['cos_ch'], t['cos_cu'], t['S'] = cf['ch'][:, 0], cf['cu'][:, 0], cf['S'][:, 0]
        t['rvk'] = cf['okh'][:, 0]
    elif cf is not None:
        n = cf['ch'].shape[1]
        t['rsel'] = (t['cos_ch'] + cf['ch'].sum(1)) / (1 + n)
        t['rvk'] = t['vk'] | cf['okh'].any(1)
    return t
