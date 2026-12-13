from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

Z_DEFAULTS = {
    'kd_head': False,
    'hd_sample': 0.0,
    'hd_item': 0.3,
    'hd_keep_last': True,
    'opt': 'adamw',
    'muon_rms': 0.2,
    'muon_momentum': 0.95,
    'fc_rate': 0.0,
    'fc_emb': 0.0,
    'cl_weight': 0.0,
    'cl_tau': 0.1,
    'cl_dim': 64,
    'z_off_frac': 0.0,
    'div_weight': 0.0,
    'sam_rho': 0.0,
    'sam_every': 4,
    'rn': False,
    'kd_off_frac': 0.0,
}
OPTS = ('adamw', 'muon')
KDH_SEED = 1_299_827
CL_SEED = 2_750_159
Z_SEED = 2_038_074_743


def z_hparams(z: dict | None) -> dict:
    out = {**Z_DEFAULTS, **(z or {})}
    unknown = set(out) - set(Z_DEFAULTS)
    if unknown:
        raise ValueError(f'unknown stage-Z keys: {sorted(unknown)}')
    if out['opt'] not in OPTS:
        raise ValueError(f'opt must be one of {OPTS}, got {out["opt"]!r}')
    if (
        not 0 <= out['hd_sample'] <= 1
        or not 0 <= out['hd_item'] < 1
        or out['muon_rms'] <= 0
        or not 0 <= out['muon_momentum'] < 1
        or not 0 <= out['fc_rate'] < 1
        or not 0 <= out['fc_emb'] < 1
        or out['cl_weight'] < 0
        or out['cl_tau'] <= 0
        or out['cl_dim'] < 2
        or not 0 <= out['z_off_frac'] < 1
        or out['div_weight'] < 0
        or out['sam_rho'] < 0
        or out['sam_every'] < 1
        or not 0 <= out['kd_off_frac'] < 1
    ):
        raise ValueError(f'bad stage-Z settings: {out}')
    if out['cl_weight'] > 0 and out['fc_rate'] <= 0 and out['fc_emb'] <= 0:
        raise ValueError('cl_weight > 0 needs a corruption (fc_rate or fc_emb > 0): the two views must differ')
    return out


def z_on(zh: dict) -> bool:
    return any(
        zh[k] != Z_DEFAULTS[k]
        for k in Z_DEFAULTS
        if k not in ('hd_item', 'hd_keep_last', 'muon_rms', 'muon_momentum', 'cl_tau', 'cl_dim', 'sam_every')
    )


def z_tag(zh: dict) -> str:
    """variant tag of the run name (empty when everything is off)"""
    t = ''
    if zh['kd_head']:
        t += '_kdh'
    if zh['hd_sample'] > 0:
        t += f'_hd2s{zh["hd_sample"]:g}i{zh["hd_item"]:g}' + ('' if zh['hd_keep_last'] else 'n')
    if zh['opt'] != 'adamw':
        t += f'_{zh["opt"]}' + (f'r{zh["muon_rms"]:g}' if zh['muon_rms'] != 0.2 else '')
    if zh['fc_rate'] > 0 or zh['fc_emb'] > 0:
        t += f'_fc{zh["fc_rate"]:g}e{zh["fc_emb"]:g}'
    if zh['cl_weight'] > 0:
        t += (
            f'_cl{zh["cl_weight"]:g}'
            + (f't{zh["cl_tau"]:g}' if zh['cl_tau'] != 0.1 else '')
            + (f'd{zh["cl_dim"]}' if zh['cl_dim'] != 64 else '')
        )
    if (zh['fc_rate'] > 0 or zh['fc_emb'] > 0) and zh['z_off_frac'] > 0:
        t += f'o{zh["z_off_frac"]:g}'
    if zh['div_weight'] > 0:
        t += f'_div{zh["div_weight"]:g}'
    if zh['sam_rho'] > 0:
        t += f'_sam{zh["sam_rho"]:g}' + (f'e{zh["sam_every"]}' if zh['sam_every'] != 4 else '')
    if zh['rn']:
        t += '_rn'
    if zh['kd_off_frac'] > 0:
        t += f'_kda{zh["kd_off_frac"]:g}'
    return t


def drop_history_events_v2(
    b: dict[str, torch.Tensor], p_item: float, p_sample: float, keep_last: bool, gen: torch.Generator
) -> dict[str, torch.Tensor]:
    """For a share p_sample of the batch's feeds every valid history event is dropped with probability p_item (masked out of the
    attention keys, content zeroed); with keep_last the newest valid event of a feed is never dropped. Other feeds are untouched.
    Returns a new dict; the batch itself is not modified. Draws: B + B x L uniforms from `gen` (own stream)."""
    if p_item <= 0 or p_sample <= 0 or 'h_valid' not in b:
        return b
    hv = b['h_valid']
    B, L = hv.shape
    rows = torch.rand(B, generator=gen, device=gen.device) < p_sample
    keep = torch.rand(hv.shape, generator=gen, device=gen.device) >= p_item
    keep = keep.to(hv.device) | ~rows.to(hv.device).unsqueeze(1)
    if keep_last:
        has = hv.any(1)
        newest = L - 1 - torch.flip(hv, [1]).to(torch.int8).argmax(1)
        keep[torch.arange(B, device=hv.device)[has], newest[has]] = True
    out = dict(b)
    out['h_valid'] = hv & keep
    out['h_e'] = b['h_e'] * out['h_valid'].unsqueeze(-1).to(b['h_e'].dtype)
    return out


def corrupt_batch(
    b: dict[str, torch.Tensor], rate: float, emb_p: float, gen: torch.Generator
) -> dict[str, torch.Tensor]:
    """Corrupted view: each (valid candidate, numeric feature) is replaced with probability `rate` by the same feature of a random
    valid candidate of the batch (drawn independently per entry); each valid candidate's content embedding is zeroed with
    probability emb_p. Padding rows are unchanged. Returns a new dict (x / item_e replaced), the batch itself is not modified."""
    out = dict(b)
    valid = b['valid']
    if rate > 0:
        x = b['x']
        B, L, Fn = x.shape
        flat = x.reshape(B * L, Fn)
        vi = valid.reshape(-1).nonzero().squeeze(1)
        if len(vi) > 1:
            src = vi[torch.randint(len(vi), (B * L, Fn), generator=gen, device=gen.device).to(vi.device)]
            repl = torch.gather(flat, 0, src)
            mask = (torch.rand(B * L, Fn, generator=gen, device=gen.device) < rate).to(x.device) & valid.reshape(-1, 1)
            out['x'] = torch.where(mask, repl, flat).reshape(B, L, Fn)
    if emb_p > 0:
        m = (torch.rand(valid.shape, generator=gen, device=gen.device) < emb_p).to(valid.device) & valid
        out['item_e'] = b['item_e'] * (~m).unsqueeze(-1).to(b['item_e'].dtype)
    return out


def contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, valid: torch.Tensor, tau: float) -> torch.Tensor:
    """Symmetric InfoNCE over the candidates of each feed: anchor = a candidate in one view, positive = the same candidate in the other
    view, negatives = the feed's other valid candidates in that other view. z1, z2 [B, L, D] (projections; normalised here), valid [B, L].
    Mean over the valid anchors of feeds with >= 2 valid candidates; a batch without one adds 0."""
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    B, L, _ = z1.shape
    neg = torch.finfo(torch.float32).min / 4
    tgt = torch.arange(L, device=z1.device)[None].expand(B, L).reshape(-1)
    keep = valid & (valid.sum(-1, keepdim=True) >= 2)
    if not keep.any():
        return (z1.sum() + z2.sum()) * 0.0
    total = z1.new_zeros(())
    for a, p in ((z1, z2), (z2, z1)):
        sim = torch.einsum('bld,bmd->blm', a, p) / tau
        sim = sim.masked_fill(~valid[:, None, :], neg)
        ce = F.cross_entropy(sim.reshape(B * L, L), tgt, reduction='none').reshape(B, L)
        total = total + ce[keep].mean()
    return total / 2


class ContrastiveProj(nn.Module):
    """LayerNorm + Linear(hidden -> dim) from its own generator (the global RNG ends where it started)."""

    def __init__(self, n_in: int, dim: int, seed: int = CL_SEED):
        super().__init__()
        state = torch.random.get_rng_state()
        self.norm = nn.LayerNorm(n_in)
        self.lin = nn.Linear(n_in, dim)
        torch.random.set_rng_state(state)
        g = torch.Generator().manual_seed(seed)
        bound = 1.0 / math.sqrt(n_in)
        with torch.no_grad():
            self.lin.weight.copy_(torch.rand(self.lin.weight.shape, generator=g) * (2 * bound) - bound)
            self.lin.bias.zero_()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.lin(self.norm(h.float()))


def diversity_penalty(score: torch.Tensor, teacher_logp: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over feeds (>= 2 valid rows) of the cosine between the student's score and the teacher's log-probabilities, both centred
    over the feed's valid rows. +1 = the same order up to a monotone affine map; minimising it de-correlates the student from the
    ensemble it is distilled from."""
    v = valid.float()
    n = v.sum(-1, keepdim=True).clamp(min=1)
    s = (score.float() - (score.float() * v).sum(-1, keepdim=True) / n) * v
    t = (teacher_logp.float() - (teacher_logp.float() * v).sum(-1, keepdim=True) / n) * v
    cos = (s * t).sum(-1) / (s.norm(dim=-1) * t.norm(dim=-1) + 1e-8)
    keep = valid.sum(-1) >= 2
    if not keep.any():
        return score.sum() * 0.0
    return cos[keep].mean()


def ranknet_loss(scores: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over feeds (with >= 1 click and >= 1 non-click) of the mean over their (click, non-click) pairs of softplus(s_neg - s_pos)."""
    pos = (target > 0) & valid
    negm = (target <= 0) & valid
    diff = scores.float().unsqueeze(2) - scores.float().unsqueeze(1)
    pair = pos.unsqueeze(2) & negm.unsqueeze(1)
    per = (F.softplus(-diff) * pair.float()).sum((1, 2)) / pair.float().sum((1, 2)).clamp(min=1)
    has = pair.any(2).any(1)
    if not has.any():
        return scores.sum() * 0.0
    return per[has].mean()


def newton_schulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz iteration : the zeroth power / orthogonalisation of a 2-D matrix, bf16 on CUDA,
    fp32 elsewhere. Works on the smaller side; the result has singular values in ~[0.7, 1.2]."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.to(torch.bfloat16) if g.is_cuda else g.float()
    x = x / (x.norm() + eps)
    tr = g.size(0) > g.size(1)
    if tr:
        x = x.T
    for _ in range(steps):
        A = x @ x.T
        B = b * A + c * (A @ A)
        x = a * x + B @ x
    if tr:
        x = x.T
    return x.to(g.dtype)


def muon_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """(muon, adamw): 2-D weights of Linear / MultiheadAttention in_proj with both sides >= 16 take Muon; embeddings, norms, biases,
    1-D parameters, the 1-output heads and the small towers stay with AdamW."""
    muon, ids = [], set()
    for mod in model.modules():
        if isinstance(mod, nn.Linear) and mod.weight.ndim == 2 and min(mod.weight.shape) >= 16:
            muon.append(mod.weight)
            ids.add(id(mod.weight))
        elif (
            isinstance(mod, nn.MultiheadAttention)
            and mod.in_proj_weight is not None
            and min(mod.in_proj_weight.shape) >= 16
        ):
            muon.append(mod.in_proj_weight)
            ids.add(id(mod.in_proj_weight))
    rest = [p for p in model.parameters() if id(p) not in ids]
    return muon, rest


class MuonAdamW(torch.optim.Optimizer):
    """One optimizer, two kinds of groups (group["muon"] True / False). Muon groups: nesterov momentum, Newton-Schulz orthogonalised
    update scaled by rms x sqrt(max(m, n)) (RMS-matched to AdamW: the same lr / schedule / decoupled weight decay as the AdamW groups,
    orthogonalized momentum scaling). Other groups: AdamW (betas 0.9 / 0.999, eps 1e-8, decoupled decay), the same math as torch's."""

    def __init__(
        self,
        params,
        lr: float,
        weight_decay: float,
        momentum: float = 0.95,
        rms: float = 0.2,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
    ):
        super().__init__(
            params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, rms=rms, betas=betas, eps=eps, muon=False)
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for g in self.param_groups:
            lr, wd = g['lr'], g['weight_decay']
            for p in g['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                if g['muon']:
                    if 'buf' not in st:
                        st['buf'] = torch.zeros_like(p)
                    buf = st['buf']
                    buf.mul_(g['momentum']).add_(p.grad)
                    upd = p.grad.add(buf, alpha=g['momentum'])
                    upd = newton_schulz5(upd) * (g['rms'] * math.sqrt(max(p.shape[0], p.shape[1])))
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.add_(upd.to(p.dtype), alpha=-lr)
                else:
                    if 'step' not in st:
                        st['step'] = 0
                        st['m'] = torch.zeros_like(p)
                        st['v'] = torch.zeros_like(p)
                    st['step'] += 1
                    b1, b2 = g['betas']
                    st['m'].mul_(b1).add_(p.grad, alpha=1 - b1)
                    st['v'].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    bc1, bc2 = 1 - b1 ** st['step'], 1 - b2 ** st['step']
                    if wd:
                        p.mul_(1 - lr * wd)
                    denom = (st['v'] / bc2).sqrt().add_(g['eps'])
                    p.addcdiv_(st['m'], denom, value=-lr / bc1)
        return loss


def build_optimizer(model: nn.Module, zh: dict, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """AdamW over every parameter (the plain run) or MuonAdamW with the hidden matrices in Muon groups."""
    if zh['opt'] == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    mu, rest = muon_params(model)
    if not mu:
        raise ValueError('opt muon: the model has no 2-D hidden matrix to orthogonalise')
    opt = MuonAdamW(
        [{'params': mu, 'muon': True}, {'params': rest, 'muon': False}],
        lr=lr,
        weight_decay=weight_decay,
        momentum=zh['muon_momentum'],
        rms=zh['muon_rms'],
    )
    return opt


@torch.no_grad()
def sam_perturb(params: list[nn.Parameter], rho: float) -> list[tuple[nn.Parameter, torch.Tensor]]:
    """w <- w + rho g / |g| over the parameters with a gradient; returns the (parameter, step) pairs for sam_restore."""
    grads = [(p, p.grad) for p in params if p.grad is not None]
    if not grads:
        return []
    norm = torch.norm(torch.stack([g.norm() for _, g in grads])) + 1e-12
    out = []
    for p, g in grads:
        e = g * (rho / norm)
        p.add_(e)
        out.append((p, e))
    return out


@torch.no_grad()
def sam_restore(moves: list[tuple[nn.Parameter, torch.Tensor]]) -> None:
    for p, e in moves:
        p.sub_(e)


Z_ARMS = {
    'muon': ({'opt': 'muon'}, 0.5),
    'fc': ({'fc_rate': 0.15, 'fc_emb': 0.1, 'z_off_frac': 0.25}, 0.5),
    'hd2': ({'hd_sample': 0.3, 'hd_item': 0.3}, 0.5),
    'kdh': ({'kd_head': True}, 0.5),
    'div': ({'div_weight': 0.3}, 0.25),
    'cl': ({'fc_rate': 0.15, 'fc_emb': 0.1, 'cl_weight': 0.3, 'z_off_frac': 0.25}, 0.5),
    'sam': ({'sam_rho': 0.05}, 0.5),
    'rn': ({'rn': True}, 0.5),
    'kda': ({'kd_off_frac': 0.25}, 0.5),
}


def arm_stem(arm: str, seed: int, label: str = 'NN_Zt4_ep4') -> str:
    """run name of an arm's student in the stage-M B recipe (blocks sp + st + cv, ple, tower pd0.3 aux0.5, teacher k3cv, EMA/wa)"""
    zc, kdw = Z_ARMS[arm]
    return f'{label}_b_hist_xsp-st-cv_ple_tower_pd0.3_aux0.5_kd{kdw:g}_k3cv{z_tag(z_hparams(zc))}_wa_s{seed}'


__all__ = [
    'CL_SEED',
    'Z_ARMS',
    'arm_stem',
    'KDH_SEED',
    'Z_DEFAULTS',
    'Z_SEED',
    'ContrastiveProj',
    'MuonAdamW',
    'build_optimizer',
    'contrastive_loss',
    'corrupt_batch',
    'diversity_penalty',
    'drop_history_events_v2',
    'muon_params',
    'newton_schulz5',
    'ranknet_loss',
    'sam_perturb',
    'sam_restore',
    'z_hparams',
    'z_on',
    'z_tag',
]
