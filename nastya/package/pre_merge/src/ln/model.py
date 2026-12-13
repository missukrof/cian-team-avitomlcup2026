from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = float('-inf')


class Attn(nn.Module):
    """Multi-head attention with separate q / k / v / o matrices, an additive prior on the logits and a learned gate per head."""

    def __init__(self, d: int, heads: int, drop: float):
        super().__init__()
        self.h, self.drop = heads, drop
        self.q, self.k, self.v = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d)
        self.gate = nn.Linear(d, heads)

    def forward(self, x, mem, bias):
        B, N, d = x.shape
        S, h = mem.shape[1], self.h
        q = self.q(x).view(B, N, h, d // h).transpose(1, 2)
        k = self.k(mem).view(B, S, h, d // h).transpose(1, 2)
        v = self.v(mem).view(B, S, h, d // h).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias.to(q.dtype), dropout_p=self.drop if self.training else 0.0
        )
        y = y * torch.sigmoid(self.gate(x)).transpose(1, 2).unsqueeze(-1)
        return self.o(y.transpose(1, 2).reshape(B, N, d))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, drop: float):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attn(d, heads, drop)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.dp = nn.Dropout(drop)

    def forward(self, x, mem, bias):
        y = self.n1(x)
        x = x + self.dp(self.att(y, y if mem is None else mem, bias))
        return x + self.dp(self.ff(self.n2(x)))


def _head(d: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))


class Ranker(nn.Module):
    def __init__(
        self,
        n_dense: int,
        d: int = 192,
        heads: int = 4,
        drop: float = 0.1,
        n_main: int = 2,
        retr: int = 16,
        x2_dim: int = 0,
        cf_n: int = 0,
        cf_d: int = 0,
        cf_np: int = 0,
    ):
        """cf_n behavioural tables (tokens + one cosine prior channel each), cf_np prior channels in all (tables first, then exact
        co-visitation, whose values are log-weights, not cosines: its multipliers start at 0)"""
        super().__init__()
        self.d, self.heads, self.retr, self.n_main = d, heads, retr, n_main
        self.user, self.hvec = nn.Linear(128, d), nn.Linear(128, d)
        self.e_typ, self.e_src, self.e_cat, self.e_rec = (
            nn.Embedding(16, d),
            nn.Embedding(40, d),
            nn.Embedding(64, d),
            nn.Embedding(256, d),
        )
        self.h_miss, self.c_miss = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        self.hn, self.cn, self.mn = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.hblock = Block(d, heads, drop)
        self.cvec = nn.Linear(256, d)
        self.dense = nn.Sequential(nn.Linear(n_dense, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.x2_dim = int(x2_dim)
        self.x2, self.x2_skip = None, None
        self.dom = nn.Embedding(2, d)

        self.rkey = nn.Linear(128, 64, bias=False)
        self.rdiff = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, d))
        self.rval, self.rn, self.rout = nn.Linear(d, d), nn.LayerNorm(d), nn.Linear(d, d)
        self.r_rec = nn.Embedding(9, d)
        self.r_cos, self.r_pmi, self.r_sink = (
            nn.Parameter(torch.tensor(4.0)),
            nn.Parameter(torch.tensor(0.0)),
            nn.Parameter(torch.tensor(0.0)),
        )
        self.r_typ = nn.Parameter(torch.zeros(16))

        self.cross = nn.ModuleList([Block(d, heads, drop) for _ in range(n_main)])
        self.sets = nn.ModuleList([Block(d, heads, drop) for _ in range(n_main)])
        self.s_cos = nn.Parameter(torch.linspace(0.0, 8.0, heads).repeat(n_main, 1))
        self.s_pmi = nn.Parameter(torch.zeros(n_main, heads))
        self.s_dup = nn.Parameter(torch.zeros(n_main, heads))
        self.head, self.ohead = _head(d), _head(d)
        self.skip = nn.Linear(n_dense, 1)
        self.register_buffer('x_mu', torch.zeros(n_dense))
        self.register_buffer('x_sd', torch.ones(n_dense))
        for e in (self.e_typ, self.e_src, self.e_cat, self.e_rec, self.dom, self.r_rec):
            nn.init.normal_(e.weight, std=0.02)
        nn.init.zeros_(self.rout.weight)
        nn.init.zeros_(self.rout.bias)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
        if self.x2_dim:
            rng = torch.random.get_rng_state()
            self.x2 = nn.Sequential(nn.Linear(self.x2_dim, 128), nn.GELU(), nn.Linear(128, d))
            self.x2_skip = nn.Linear(self.x2_dim, 1)
            nn.init.zeros_(self.x2[-1].weight)
            nn.init.zeros_(self.x2[-1].bias)
            nn.init.zeros_(self.x2_skip.weight)
            nn.init.zeros_(self.x2_skip.bias)
            torch.random.set_rng_state(rng)
        self.cf_n = int(cf_n)
        self.cf_np = int(cf_np or cf_n)
        if self.cf_np:
            rng = torch.random.get_rng_state()
            if self.cf_n:
                self.cf_c, self.cf_h = nn.Linear(self.cf_n * cf_d, d), nn.Linear(self.cf_n * cf_d, d)
            cos_ch = (torch.arange(self.cf_np) < self.cf_n).float()
            self.r_cf = nn.Parameter(4.0 * cos_ch)
            self.s_cf = nn.Parameter(torch.linspace(0.0, 8.0, heads).repeat(n_main, 1).unsqueeze(-1) * cos_ch)
            self.s_cfdup = nn.Parameter(torch.zeros(n_main, heads, self.cf_np))
            torch.random.set_rng_state(rng)

    @torch.no_grad()
    def set_norm(self, X: torch.Tensor, mask: torch.Tensor):
        """standardisation of the dense block from a sample of real candidate rows"""
        x = X[mask].float()
        self.x_mu.copy_(x.mean(0))
        self.x_sd.copy_(x.std(0).clamp_min(1e-3))

    def forward(self, b: dict, t: dict, dom_p: torch.Tensor, amp: bool = False):
        """b: raw batch (Split.gather), t: build_inputs output, dom_p [B]: probability that the feed was shown in random order
        -> click scores [B, M] (float32), order scores [B, M] (float32)"""
        cm, hm, vk, cok = b['cm'], b['hm'], t['vk'], t['cok']
        B, M = cm.shape
        K = hm.shape[1]
        dev = cm.device
        Xn = ((t['X'] - self.x_mu) / self.x_sd).clamp(-6, 6) * cm.unsqueeze(-1).float()
        pmi = t['pmi']
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            ar = torch.arange(K, device=dev)
            hs = (
                self.hvec(t['he'])
                + self.e_typ(b['htyp'].clamp(0, 15))
                + self.e_src(b['hsrc'].clamp(0, 39))
                + self.e_cat(b['hcat'].clamp(0, 63))
                + self.e_rec(ar)[None]
                + self.h_miss * (~vk).unsqueeze(-1).to(self.h_miss.dtype)
            )
            if self.cf_n:
                hs = hs + self.cf_h(t['cf_zh'])
            seq = torch.cat([self.user(t['u']).unsqueeze(1), self.hn(hs)], 1)
            kmask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), hm], 1)
            kbias = torch.zeros((B, 1, 1, 1 + K), device=dev).masked_fill(~kmask[:, None, None, :], NEG)
            seq = self.hblock(seq, None, kbias)
            mem = self.mn(seq)
            D = ((1.0 - dom_p)[:, None] * self.dom.weight[0] + dom_p[:, None] * self.dom.weight[1]).unsqueeze(1)
            x2 = self.x2(b['x2']) if self.x2 is not None else 0.0
            c_in = (
                self.cvec(torch.cat([t['ce'], t['ce'] * t['u'].unsqueeze(1)], -1))
                + self.e_cat(b['ccat'].clamp(0, 63))
                + self.dense(Xn)
                + x2
                + self.c_miss * (~cok).unsqueeze(-1).to(self.c_miss.dtype)
            )
            if self.cf_n:
                c_in = c_in + self.cf_c(t['cf_zc'])
            c = self.cn(c_in) + D

            R = min(self.retr, K)
            rvk = t.get('rvk', vk)
            val, idx = t.get('rsel', t['cos_ch']).masked_fill(~rvk[:, None, :], -2.0).topk(R, -1)
            rok = val > -1.5
            if 'rsel' in t:
                val = t['cos_ch'].gather(-1, idx)
            flat = (torch.arange(B, device=dev)[:, None, None] * K + idx).reshape(-1)
            diff = self.rkey(t['ce']).unsqueeze(2) - self.rkey(t['he']).reshape(B * K, -1)[flat].view(B, M, R, -1)
            logit = (
                -(diff.float() ** 2).sum(-1)
                + self.r_cos * val
                + self.r_typ[b['htyp'].reshape(-1)[flat].view(B, M, R).clamp(0, 15)]
            )
            gidx = (torch.arange(M, device=dev)[None, :, None] * K + idx).reshape(B, -1)
            if pmi is not None:
                logit = logit + self.r_pmi * pmi.reshape(B, M * K).gather(1, gidx).view(B, M, R)
            if self.cf_np:
                for j in range(self.cf_np):
                    logit = logit + self.r_cf[j] * t['cf_ch'][:, j].reshape(B, M * K).gather(1, gidx).view(B, M, R)
            logit = torch.cat([logit.masked_fill(~rok, NEG), self.r_sink.expand(B, M, 1)], -1)
            w = torch.softmax(logit.float(), -1)[..., :R]
            rec = torch.log2(1.0 + idx.float()).floor().long().clamp_max(8)
            value = self.rn(
                self.rval(mem[:, 1:].reshape(B * K, -1)[flat].view(B, M, R, -1)) + self.rdiff(diff) + self.r_rec(rec)
            )
            c = c + self.rout((w.unsqueeze(-1).to(value.dtype) * value).sum(2))

            prior_cos = torch.cat([t['cos_cu'].unsqueeze(-1), t['cos_ch']], -1).unsqueeze(1)
            prior_pmi = None if pmi is None else F.pad(pmi, (1, 0)).unsqueeze(1)
            cbias = torch.zeros((B, 1, 1, M), device=dev).masked_fill(~cm[:, None, None, :], NEG)
            Sd = t['S'].unsqueeze(1)
            prior_cf = torch.cat([t['cf_cu'].unsqueeze(-1), t['cf_ch']], -1) if self.cf_np else None
            for i in range(self.n_main):
                bias = kbias + self.s_cos[i].view(1, -1, 1, 1) * prior_cos
                if prior_pmi is not None:
                    bias = bias + self.s_pmi[i].view(1, -1, 1, 1) * prior_pmi
                if prior_cf is not None:
                    bias = bias + torch.einsum('bnmk,hn->bhmk', prior_cf, self.s_cf[i])
                sb = cbias + self.s_dup[i].view(1, -1, 1, 1) * Sd
                if prior_cf is not None:
                    sb = sb + torch.einsum('bnmk,hn->bhmk', t['cf_S'], self.s_cfdup[i])
                c = self.cross[i](c, mem, bias)
                c = self.sets[i](c, None, sb)
            order = self.ohead(c + D).squeeze(-1).float()
        score = self.head((c + D).float()).squeeze(-1) + self.skip(Xn).squeeze(-1)
        if self.x2_skip is not None:
            score = score + self.x2_skip(b['x2'].float()).squeeze(-1)
        return score, order


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def listwise(score: torch.Tensor, target: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
    """cross-entropy between a target distribution over the feed's candidates and softmax(score); one value per feed"""
    return -(target * F.log_softmax(score.float().masked_fill(~cm, -1e4), -1)).sum(-1)


def click_target(
    tgt: torch.Tensor, cm: torch.Tensor, teacher: torch.Tensor | None, kd: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """target = (1 - kd) * clicks / n_clicks + kd * softmax(teacher) for feeds with a click, zeros otherwise; has-click mask"""
    n = tgt.sum(-1, keepdim=True)
    y = tgt / n.clamp_min(1)
    if teacher is not None and kd > 0:
        y = (1.0 - kd) * y + kd * torch.softmax(teacher.float().masked_fill(~cm, -1e4), -1)
    has = (n > 0).float()
    return y * has, has.squeeze(-1)


def order_target(pos: torch.Tensor, cm: torch.Tensor, tau: float = 10.0) -> torch.Tensor:
    return torch.softmax((-pos / tau).masked_fill(~cm, -1e4), -1) * cm.float()


def lr_at(
    step: int, total: int, peak: float, warm: int = 500, cool: float = 0.2, floor: float = 0.03
) -> tuple[float, float]:
    """warm-up, constant, then a 1 - sqrt cooldown over the last `cool` share of steps.  Returns (learning rate, share of the
    cooldown still ahead: 1 before it starts, 0 at the end)."""
    start = int(total * (1.0 - cool))
    if step < warm:
        return peak * (step + 1) / warm, 1.0
    if step < start:
        return peak, 1.0
    left = 1.0 - math.sqrt(min(1.0, (step - start) / max(1, total - start)))
    return peak * (floor + (1.0 - floor) * left), left


def feed_corr(score: torch.Tensor, ref: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
    """Pearson correlation of two score rows inside each feed (masked); 0 for a feed where one of them is constant.  One value per feed."""
    mf = cm.float()
    n = mf.sum(-1, keepdim=True).clamp_min(1)

    def z(x):
        x = x.float() * mf
        d = (x - x.sum(-1, keepdim=True) / n) * mf
        return d, (d * d).sum(-1)

    a, va = z(score)
    b, vb = z(ref)
    return (a * b).sum(-1) / (va * vb).clamp_min(1e-12).sqrt() * ((va > 1e-8) & (vb > 1e-8)).float()


LAMBDA_FLOOR = 1e-3


def lambda_loss(score: torch.Tensor, tgt: torch.Tensor, cm: torch.Tensor, max_pos: int = 6) -> torch.Tensor:
    """Pairwise logistic loss over (clicked, not clicked) pairs of a feed, each pair weighted by the NDCG change of swapping the two at
    their current places (LambdaRank weights, places taken from the detached scores; plus a small floor, so that a pair whose two
    scores are tied still gets a signal), normalised by the sum of the weights.
    One value per feed, 0 for a feed without a click.  Uses at most `max_pos` clicked candidates per feed."""
    s = score.float().masked_fill(~cm, -1e4)
    B, M = s.shape
    P = int(min(max_pos, max(1, int(tgt.sum(-1).max()))))
    pv, pi = (tgt * cm.float()).topk(P, -1)
    pv = pv > 0
    sp = s.gather(1, pi)
    with torch.no_grad():
        sd = s.detach()
        place = ((sd[:, None, :] > sd[:, :, None]) & cm[:, None, :]).sum(-1).float()
        disc = 1.0 / torch.log2(2.0 + place)
        npos = (tgt * cm.float()).sum(-1)
        k = torch.arange(M, device=s.device).float()
        idcg = ((1.0 / torch.log2(2.0 + k))[None] * (k[None] < npos[:, None]).float()).sum(-1).clamp_min(1e-6)
        wgt = ((disc.gather(1, pi)[:, :, None] - disc[:, None, :]).abs() + LAMBDA_FLOOR) / idcg[:, None, None]
        wgt = wgt * (pv[:, :, None] & cm[:, None, :] & (tgt[:, None, :] <= 0)).float()
    loss = (wgt * F.softplus(-(sp[:, :, None] - s[:, None, :]))).sum((1, 2)) / wgt.sum((1, 2)).clamp_min(1e-9)
    return loss * (wgt.sum((1, 2)) > 0).float()
