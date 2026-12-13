from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from recipes_0400.common.constants import EMB_DIM, MAX_HIST, N_CATS, N_MASS, N_SRC, N_TYP
from recipes_0400.r1_unified_fusion.model_fusion import (
    NEG,
    TransformerLayer,
    WideZeroTower,
    compute_mass_flags,
    numeric_harmonics,
    unit_vec,
    within_cat_z,
)


def _vmax(mat: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    r = mat.masked_fill(~ok[:, None, :], -2.0).max(-1).values
    return torch.where(r < -1.5, torch.zeros_like(r), r)


def _topmean(mat: torch.Tensor, ok: torch.Tensor, k: int) -> torch.Tensor:
    kk = min(k, mat.shape[-1])
    t = mat.masked_fill(~ok[:, None, :], -2.0).topk(kk, dim=-1).values
    v = (t > -1.5).float()
    return (t * v).sum(-1) / v.sum(-1).clamp_min(1.0)


def extract_behavioral_dense(
    zc: torch.Tensor,
    zh: torch.Tensor,
    okc: torch.Tensor,
    okh: torch.Tensor,
    cm: torch.Tensor,
    b: dict,
    warm: torch.Tensor,
    twin: torch.Tensor,
    logc: torch.Tensor,
    cos_content_max: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, M, L = cm.shape[0], cm.shape[1], okh.shape[1]
    dev = cm.device
    ar = torch.arange(L, device=dev)[None]

    ch = torch.bmm(zc, zh.transpose(1, 2)) * okh[:, None, :].float()
    S = torch.bmm(zc, zc.transpose(1, 2))
    w = (0.9 ** ar.float()) * okh.float()
    u_cf = F.normalize((zh * w.unsqueeze(-1)).sum(1), dim=-1)
    cu = (zc * u_cf[:, None]).sum(-1) * okc.float()

    hmax = _vmax(ch, okh)
    nh = okh.float().sum(1, keepdim=True)
    lse = (
        torch.logsumexp((8.0 * ch.float()).masked_fill(~okh[:, None, :], -1e4), dim=-1) / 8.0
        - torch.log(nh.clamp_min(1.0)) / 8.0
    )
    lse = torch.where(nh > 0, lse, torch.zeros_like(lse))
    first = (okh & (okh.long().cumsum(1) == 1)).float()
    newest = (ch * first[:, None, :]).sum(-1)
    hmean = (ch * w[:, None, :]).sum(-1) / w.sum(1, keepdim=True).clamp_min(1e-6)

    typ, src = b['h_typ'], b['h_src']
    same_cat = (b['h_cat'][:, None, :] == b['c_cat'][:, :, None]) & okh[:, None, :]
    oth_cat = (~same_cat) & okh[:, None, :]
    hmax_sc = torch.where(same_cat.any(-1), ch.masked_fill(~same_cat, -2.0).max(-1).values, torch.zeros_like(hmax))
    hmax_oc = torch.where(oth_cat.any(-1), ch.masked_fill(~oth_cat, -2.0).max(-1).values, torch.zeros_like(hmax))

    pair = okc[:, :, None] & okc[:, None, :] & ~torch.eye(M, dtype=torch.bool, device=dev)[None]
    npair = pair.float().sum(-1)
    central = (S * pair.float()).sum(-1) / npair.clamp_min(1.0)
    dupmax = torch.where(npair > 0, S.masked_fill(~pair, -2.0).max(-1).values, torch.zeros_like(hmax))

    mf = cm.float()
    nm = mf.sum(1, keepdim=True).clamp_min(1.0)
    z_list = []
    for vec in (cu, hmax, lse):
        mu = (vec * mf).sum(1, keepdim=True) / nm
        sd = (((vec - mu) ** 2 * mf).sum(1, keepdim=True) / nm).sqrt().clamp_min(1e-2)
        z_list.append(((vec - mu) / sd).clamp(-6.0, 6.0))

    feats = (
        torch.stack(
            [
                cu,
                hmax,
                _vmax(ch, okh & (ar < 8)),
                _vmax(ch, okh & (ar < 32)),
                _topmean(ch, okh, 3),
                _topmean(ch, okh, 10),
                lse,
                newest,
                hmean,
                _vmax(ch, okh & (typ == 1) & (src == 1)),
                _vmax(ch, okh & (typ == 1)),
                _vmax(ch, okh & (typ >= 2) & (typ <= 4)),
                _vmax(ch, okh & (typ >= 5)),
                hmax_sc,
                hmax_oc,
                hmax - cos_content_max,
                central,
                dupmax,
                warm.float(),
                twin.float(),
                logc,
                z_list[0],
                z_list[1],
                z_list[2],
            ],
            dim=-1,
        )
        * cm.unsqueeze(-1).float()
    )
    return feats, ch, S


class DeepCFRanker(nn.Module):
    def __init__(
        self,
        *,
        mode: str = 'cf_full',
        d: int = 320,
        heads: int = 8,
        enc_layers: int = 2,
        dec_layers: int = 4,
        dropout: float = 0.0,
        cf_dim: int = 32,
        n_cf_tables: int = 2,
        pop_dim: int = 10,
    ):
        super().__init__()
        assert mode in ('cf_full', 'cf_primary')
        self.mode = mode
        self.d = d
        self.heads = heads
        self.cf_dim = cf_dim
        self.n_cf_tables = n_cf_tables

        self.u_proj = nn.Linear(EMB_DIM, d)
        self.c_emb_proj = nn.Linear(EMB_DIM, d)
        self.h_emb_proj = nn.Linear(EMB_DIM, d)
        self.c_cat = nn.Embedding(N_CATS, d)
        self.h_cat = nn.Embedding(N_CATS, d)
        self.h_typ = nn.Embedding(N_TYP, d)
        self.h_src = nn.Embedding(N_SRC, d)
        self.h_rec = nn.Embedding(MAX_HIST, d)
        self.role = nn.Parameter(torch.randn(3, d) * 0.02)
        self.dom_u = nn.Parameter(torch.zeros(d))
        self.dom_c = nn.Parameter(torch.zeros(d))

        self.beh_c_proj = nn.Linear(n_cf_tables * cf_dim, d)
        self.beh_h_proj = nn.Linear(n_cf_tables * cf_dim, d)

        self.base_tab = nn.Sequential(nn.Linear(65, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))

        beh_dense_dim = 24 * n_cf_tables + 11 + 4
        self.beh_dense_tower = WideZeroTower(beh_dense_dim, d)
        self.pop_tower = WideZeroTower(pop_dim, d) if pop_dim > 0 else None

        self.enc_norm_in = nn.LayerNorm(d)
        self.cand_norm_in = nn.LayerNorm(d)
        self.enc_blocks = nn.ModuleList([TransformerLayer(d, heads, dropout) for _ in range(enc_layers)])
        self.enc_norm_out = nn.LayerNorm(d)
        self.cross_blocks = nn.ModuleList([TransformerLayer(d, heads, dropout) for _ in range(dec_layers)])
        self.candidate_interaction_blocks = nn.ModuleList(
            [TransformerLayer(d, heads, dropout) for _ in range(dec_layers)]
        )
        self.out_norm = nn.LayerNorm(d)

        n_rel = (2 + n_cf_tables + 1) if mode == 'cf_full' else (n_cf_tables + 2)
        self.cross_rel_proj = nn.Linear(n_rel, dec_layers * heads)
        self.candidate_relation_proj = nn.Linear(n_rel, dec_layers * heads)

        nn.init.zeros_(self.cross_rel_proj.bias)
        nn.init.zeros_(self.candidate_relation_proj.bias)

        self.head_norm = nn.LayerNorm(3 * d)
        self.click_mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.cat_res_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.order_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def load_state_dict(self, state_dict, strict=True, assign=False):

        previous = {'peer' + '_blocks': 'candidate_interaction_blocks', 'peer' + '_rel_proj': 'candidate_relation_proj'}
        renamed = state_dict.copy()
        for old, new in previous.items():
            for key in list(renamed):
                if key.startswith(old + '.'):
                    renamed[new + key[len(old) :]] = renamed.pop(key)
        return super().load_state_dict(renamed, strict=strict, assign=assign)

    def forward(self, b: dict, return_aux: bool = False):
        cm, hm = b['cm'], b['hm']
        B, M = cm.shape
        L = hm.shape[1]

        u = unit_vec(b['u_emb'].float())
        ce = unit_vec(b['c_emb'].float()) * b['c_has'].unsqueeze(-1).float()
        he = unit_vec(b['h_emb'].float()) * b['h_has'].unsqueeze(-1).float()

        cos_cu = (ce * u.unsqueeze(1)).sum(-1) * cm.float()
        cos_ch = torch.bmm(ce, he.transpose(1, 2))
        cos_cc = torch.bmm(ce, ce.transpose(1, 2))
        h_has_m = b['h_has'] & hm
        hmax_c = _vmax(cos_ch, h_has_m)
        same_ch = (b['c_cat'].unsqueeze(2) == b['h_cat'].unsqueeze(1)).float() * hm.unsqueeze(1).float()
        same_cc = (b['c_cat'].unsqueeze(2) == b['c_cat'].unsqueeze(1)).float() * cm.unsqueeze(1).float()
        in_hist_cat = ((b['c_cat'].unsqueeze(2) == b['h_cat'].unsqueeze(1)) & hm.unsqueeze(1)).any(-1).float()

        beh_feats_list, beh_ch_list, beh_S_list, zc_list, zh_list = [], [], [], [], []
        for tb in b['cf_tables']:
            f_t, ch_t, S_t = extract_behavioral_dense(
                tb['zc'],
                tb['zh'],
                tb['okc'],
                tb['okh'],
                cm,
                b,
                tb['warm'],
                tb['twin'],
                tb['logc'],
                hmax_c,
            )
            beh_feats_list.append(f_t)
            beh_ch_list.append(ch_t)
            beh_S_list.append(S_t)
            zc_list.append(tb['zc'])
            zh_list.append(tb['zh'])

        beh_dense = torch.cat(beh_feats_list + [b['covis_X'], b['aud_X']], dim=-1)
        zc_all = torch.cat(zc_list, dim=-1)
        zh_all = torch.cat(zh_list, dim=-1)

        is_u0 = b['is_user0'].float()
        log_h = torch.log1p(hm.float().sum(1)) / 6.0
        guest = (
            torch.stack(
                [
                    is_u0[:, None].expand(B, M),
                    log_h[:, None].expand(B, M),
                    (is_u0 * log_h)[:, None].expand(B, M),
                ],
                dim=-1,
            )
            * cm.unsqueeze(-1).float()
        )

        base_in = torch.cat(
            [
                numeric_harmonics(b['f'], cm),
                compute_mass_flags(b['f'], cm),
                within_cat_z(b['f'], b['c_cat'], cm),
                torch.stack([cos_cu, hmax_c, in_hist_cat], dim=-1) * cm.unsqueeze(-1).float(),
                guest,
            ],
            dim=-1,
        )

        dom = b['dom'].float().clamp(0.0, 1.0)
        xf = self.base_tab(base_in) + self.beh_dense_tower(beh_dense)
        if self.pop_tower is not None and b.get('pop') is not None:
            xf = xf + self.pop_tower(b['pop'].float())
        xf = (xf + dom[:, None, None] * self.dom_c) * cm.unsqueeze(-1).float()

        tu = self.u_proj(u) + dom[:, None] * self.dom_u + self.role[0]
        rec_idx = torch.arange(L, device=cm.device).clamp_max(MAX_HIST - 1)

        c_scale = 1.0 if self.mode == 'cf_full' else 0.5
        th = (
            c_scale * self.h_emb_proj(he)
            + self.beh_h_proj(zh_all)
            + self.h_cat(b['h_cat'].clamp(0, N_CATS - 1))
            + self.h_typ(b['h_typ'].clamp(0, N_TYP - 1))
            + self.h_src(b['h_src'].clamp(0, N_SRC - 1))
            + self.h_rec(rec_idx)[None]
            + self.role[1]
        ) * hm.unsqueeze(-1).float()

        tc = (
            c_scale * self.c_emb_proj(ce)
            + self.beh_c_proj(zc_all)
            + self.c_cat(b['c_cat'].clamp(0, N_CATS - 1))
            + xf
            + self.role[2]
        ) * cm.unsqueeze(-1).float()

        mem = self.enc_norm_in(torch.cat([tu.unsqueeze(1), th], dim=1))
        valid_mem = F.pad(hm, (1, 0), value=True)
        mem_bias = torch.zeros((B, 1, 1, 1 + L), device=cm.device, dtype=mem.dtype).masked_fill(
            ~valid_mem[:, None, None, :], NEG
        )
        for blk in self.enc_blocks:
            mem = blk(mem, None, mem_bias)
        mem = self.enc_norm_out(mem)

        if self.mode == 'cf_full':
            ch_chans = [cos_ch, same_ch] + beh_ch_list + [b['covis_ch']]
            cc_chans = [cos_cc, same_cc] + beh_S_list + [b['covis_S']]
        else:
            ch_chans = beh_ch_list + [b['covis_ch'], same_ch]
            cc_chans = beh_S_list + [b['covis_S'], same_cc]

        ch_rel = torch.stack(ch_chans, dim=-1)
        cc_rel = torch.stack(cc_chans, dim=-1)
        n_dec = len(self.cross_blocks)
        ch_b = self.cross_rel_proj(ch_rel).view(B, M, L, n_dec, self.heads).permute(3, 0, 4, 1, 2)
        u_zero = torch.zeros((n_dec, B, self.heads, M, 1), device=cm.device, dtype=ch_b.dtype)
        cross_b = torch.cat([u_zero, ch_b], dim=-1).masked_fill(~valid_mem[None, :, None, None, :], NEG)
        candidate_relation_bias = (
            self.candidate_relation_proj(cc_rel)
            .view(B, M, M, n_dec, self.heads)
            .permute(3, 0, 4, 1, 2)
            .masked_fill(~cm[None, :, None, None, :], NEG)
        )

        x = self.cand_norm_in(tc)
        for i in range(n_dec):
            x = self.cross_blocks[i](x, mem, cross_b[i])
            x = self.candidate_interaction_blocks[i](x, None, candidate_relation_bias[i])
        y = self.out_norm(x)

        w = cm.unsqueeze(-1).float()
        y_m = y.float() * w
        feed_mu = y_m.sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1.0)
        score = self.click_mlp(self.head_norm(torch.cat([y_m, y_m - feed_mu, xf.float() * w], dim=-1))).squeeze(-1)

        cat = b['c_cat'].clamp(0, N_CATS - 1)
        idx = cat.unsqueeze(-1).expand_as(y_m)
        cat_sums = y_m.new_zeros(B, N_CATS, self.d).scatter_add(1, idx, y_m)
        cat_cnts = y_m.new_zeros(B, N_CATS, 1).scatter_add(1, cat.unsqueeze(-1), w)
        cat_res = y_m - cat_sums.gather(1, idx) / cat_cnts.gather(1, cat.unsqueeze(-1)).clamp_min(1.0)
        score = (score + self.cat_res_head(cat_res).squeeze(-1)).masked_fill(~cm, NEG)

        if return_aux:
            order = self.order_head(y_m).squeeze(-1).masked_fill(~cm, NEG)
            return score, order
        return score
