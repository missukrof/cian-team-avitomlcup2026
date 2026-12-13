from __future__ import annotations

import contextlib

import numpy as np
import torch

from . import common as C
from .model import N_XC, Store, feed_click_losses, listwise_loss, to_device
from .stats import DAY0, N_DAYS

PHI_NAMES = [
    'cand<=30',
    'cand31-60',
    'cand61-120',
    'cand>120',
    'hist0',
    'hist1-20',
    'hist21-100',
    'hist>100',
    'click@0-2',
    'click@3-9',
    'click@10-29',
    'click@>=30',
    'click@none',
    'clicks>=2',
    'seen<25%',
    'seen25-50%',
    'seen50-75%',
    'seen>=75%',
    'day',
]
HALVES = ('val_a', 'val_b', 'val')

GROUPS = [
    [i for i, n in enumerate(PHI_NAMES) if n.startswith(p) and n != 'click@none']
    for p in ('cand', 'hist', 'click@', 'seen')
]


def _onehot(v: np.ndarray, edges: tuple) -> np.ndarray:
    """[B, len(edges) + 1]: bucket k = edges[k-1] <= v < edges[k]"""
    return np.eye(len(edges) + 1, dtype=np.float32)[np.searchsorted(np.asarray(edges), v, side='right')]


def feed_phi(st: Store, idx: np.ndarray, nb: dict) -> np.ndarray:
    cv, y = nb['c_valid'], nb['tgt'] > 0
    M, n = cv.sum(1), y.sum(1)
    first = np.where(y, nb['pos'], 1 << 30).min(1)
    click = _onehot(first, (3, 10, 30))
    click[n == 0] = 0.0
    if st.stats is not None:
        seen = (nb['xc'][..., N_XC + st.stats.names.index('seen')] * cv).sum(1) / np.maximum(M, 1)
        seen = _onehot(seen, (0.25, 0.5, 0.75))
    else:
        seen = np.zeros((len(idx), 4), np.float32)
    day = np.clip((st.day[idx].astype(np.int64) - DAY0) / (N_DAYS - 1), 0.0, 1.0)
    return np.concatenate(
        [
            _onehot(M, (31, 61, 121)),
            _onehot(nb['h_any'].sum(1), (1, 21, 101)),
            click,
            (n == 0)[:, None],
            (n >= 2)[:, None],
            seen,
            day[:, None],
        ],
        1,
    ).astype(np.float32)


@contextlib.contextmanager
def full_precision():
    mm, cd = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = mm, cd


def val_feeds(va: Store, half: str) -> np.ndarray:
    assert half in HALVES, half
    npos = np.add.reduceat(va.tgt.astype(np.int64), va.c_off[:-1]) if va.npos is None else va.npos
    b = va.day >= C.VAL_B_DAY
    return np.flatnonzero((npos > 0) & {'val_a': ~b, 'val_b': b, 'val': np.ones_like(b)}[half])


class MetaWeights:
    def __init__(
        self,
        va: Store,
        half: str,
        real: np.ndarray,
        device,
        every: int = 20,
        lr: float = 0.05,
        eps: float = 0.01,
        warm: float = 0.1,
        theta_max: float = 1.0,
        lam: float = 0.0,
        seed: int = 0,
        budget: int = 6000,
    ):
        self.va, self.half, self.device = va, half, device
        self.every, self.eps, self.theta_max, self.lam, self.seed, self.budget = (
            every,
            eps,
            theta_max,
            lam,
            seed,
            budget,
        )
        self.feeds = val_feeds(va, half)
        if not len(self.feeds):
            raise SystemExit(f'--meta {half}: no val feed with a click in this half')
        real = np.asarray(real, bool)
        cnt = np.cumsum(real)
        t = np.arange(1, len(real) + 1)
        self.at = real & (cnt % every == 0) & (t > warm * len(real))
        self.theta = torch.zeros(len(PHI_NAMES), device=device, requires_grad=True)
        self.opt = torch.optim.Adam([self.theta], lr=lr)
        self.met = torch.zeros(len(PHI_NAMES), dtype=torch.bool, device=device)
        self.n, self.last = 0, {}

    def due(self, step: int) -> bool:
        return bool(self.at[step - 1])

    def val_idx(self, step: int) -> np.ndarray:
        f = self.feeds[np.random.default_rng([self.seed, 104729, step]).permutation(len(self.feeds))]
        n = int(((np.arange(len(f)) + 1) * np.maximum.accumulate(self.va.M[f]) <= self.budget).sum())
        return np.sort(f[: max(n, 1)])

    def _w(self, phi: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        phi = phi.to(self.theta.dtype)
        z = (phi - phi[keep].mean(0)) @ self.theta
        e = torch.exp(z - z[keep].max().detach())
        return e / e[keep].mean()

    def weights(self, b: dict) -> torch.Tensor | None:
        """feed weights [B] of a real train batch for model.click_loss (constants for the model step)"""
        keep = b['tgt'].sum(-1) > 0
        if not bool(keep.any()):
            return None
        with torch.no_grad():
            return self._w(b['phi'], keep)

    def probe(self, model, b: dict, bv: dict) -> tuple[torch.Tensor, torch.Tensor, float]:
        params = list(model.parameters())
        was = model.training
        model.eval()
        try:
            with full_precision():
                with torch.enable_grad():
                    g = torch.autograd.grad(listwise_loss(model(bv), bv), params, allow_unused=True)
                used = [(p, gi) for p, gi in zip(params, g) if gi is not None]
                gn = float(torch.sqrt(sum((gi**2).sum() for _, gi in used)))
                with torch.no_grad():
                    l0, keep = feed_click_losses(model(b, use_pos=True), b, self.lam)
                    if not np.isfinite(gn) or gn == 0.0:
                        return torch.zeros_like(l0), keep, gn
                    saved = [p.detach().clone() for p, _ in used]
                    try:
                        for p, gi in used:
                            p.add_(gi, alpha=self.eps / gn)
                        l1, _ = feed_click_losses(model(b, use_pos=True), b, self.lam)
                    finally:
                        for (p, _), s in zip(used, saved):
                            p.copy_(s)
                return ((l1 - l0) / self.eps) * keep, keep, gn
        finally:
            model.train(was)

    def step(self, model, b: dict, step: int) -> dict:
        """one meta step on the real train batch b (carries "phi"), before the model's own step on it"""
        bv = to_device(self.va.batch_np(self.val_idx(step)), self.device)
        a, keep, gn = self.probe(model, b, bv)
        self.last = {'step': step, 'gnorm': gn, 'feeds': int(keep.sum())}
        if int(keep.sum()) < 2 or not bool(torch.isfinite(a).all()) or gn == 0.0:
            return self.last
        w = self._w(b['phi'], keep)
        loss = -(a.to(w.dtype)[keep] * w[keep]).sum()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            self.met |= (b['phi'][keep] != 0).any(0)
            for g in GROUPS:
                g = [i for i in g if bool(self.met[i])]
                if len(g) > 1:
                    self.theta[g] = self.theta[g] - self.theta[g].mean()
            if self.theta_max > 0:
                self.theta.clamp_(-self.theta_max, self.theta_max)
        self.n += 1
        with torch.no_grad():
            w = self._w(b['phi'], keep)[keep]
        self.last.update(a_pos=float((a[keep] > 0).float().mean()), w_min=float(w.min()), w_max=float(w.max()))
        return self.last

    def brief(self) -> str:
        if not self.n:
            return 'meta: no step yet'
        return (
            f'meta {self.n} steps, max |θ| {float(self.theta.detach().abs().max()):.3f}, last batch weights '
            f'{self.last.get("w_min", 1.0):.2f}–{self.last.get("w_max", 1.0):.2f}'
        )

    def report(self) -> dict:
        """θ by feature name (for result_<tag>.json)"""
        return {n: round(float(v), 5) for n, v in zip(PHI_NAMES, self.theta.detach().cpu())}

    def top(self, k: int = 5) -> str:
        th = self.theta.detach().cpu().numpy()
        return ', '.join(f'{PHI_NAMES[i]} {th[i]:+.3f}' for i in np.argsort(-np.abs(th))[:k])

    def state_dict(self) -> dict:
        return {
            'theta': self.theta.detach().cpu().clone(),
            'opt': self.opt.state_dict(),
            'n': self.n,
            'met': self.met.cpu().clone(),
        }

    def load_state_dict(self, sd: dict) -> None:
        with torch.no_grad():
            self.theta.copy_(sd['theta'].to(self.theta.device))
        self.opt.load_state_dict(sd['opt'])
        self.n, self.met = int(sd['n']), sd['met'].to(self.theta.device)
