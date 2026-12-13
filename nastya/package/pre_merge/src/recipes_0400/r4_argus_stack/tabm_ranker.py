from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recipes_0400.common.constants import N_CATS
from recipes_0400.r1_unified_fusion.losses_fusion import click_vs_negatives_loss, within_category_loss


class PiecewiseLinearEncoding(nn.Module):
    """Piecewise Linear Encoding (PLE) of continuous tabular features."""

    def __init__(self, bin_edges: np.ndarray):
        """bin_edges: [F, B+1] monotonically non-decreasing quantile boundaries fit strictly on train."""
        super().__init__()
        edges = torch.from_numpy(bin_edges.astype(np.float32))
        self.register_buffer('lo', edges[:, :-1])
        self.register_buffer('width', (edges[:, 1:] - edges[:, :-1]).clamp_min(1e-6))
        self.n_features = int(edges.shape[0])
        self.n_bins = int(edges.shape[1] - 1)
        self.out_dim = self.n_features * self.n_bins

    @classmethod
    def fit(cls, X_train: np.ndarray, n_bins: int = 8) -> 'PiecewiseLinearEncoding':
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(X_train.astype(np.float64), qs, axis=0).T

        for j in range(edges.shape[0]):
            if edges[j, -1] - edges[j, 0] < 1e-6:
                edges[j] = np.linspace(edges[j, 0] - 0.5, edges[j, 0] + 0.5, n_bins + 1)
        return cls(edges)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        enc = ((x.unsqueeze(-1) - self.lo) / self.width).clamp(0.0, 1.0)
        return enc.flatten(-2)


class BatchEnsembleLinear(nn.Module):
    """TabM rank-1 BatchEnsemble linear layer across k ensemble members simultaneously."""

    def __init__(self, in_features: int, out_features: int, k: int = 16):
        super().__init__()
        self.k = k
        self.linear = nn.Linear(in_features, out_features)
        self.r = nn.Parameter(torch.ones(k, in_features) + torch.randn(k, in_features) * 0.05)
        self.s = nn.Parameter(torch.ones(k, out_features) + torch.randn(k, out_features) * 0.05)
        self.b_k = nn.Parameter(torch.zeros(k, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        h = self.linear(x * self.r)
        return h * self.s + self.b_k


def idcg_weighted_bce_loss(scores: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Strictly proper fractional BCE targeting the exact Bayes-optimal NDCG key E[Y_i / IDCG(K)]."""
    pos = (target > 0.5) & valid
    k = pos.long().sum(dim=1)
    max_k = int(k.max().item())
    if max_k == 0:
        return scores.sum() * 0.0
    cum_disc = torch.cumsum(1.0 / torch.log2(torch.arange(max_k, device=scores.device).float() + 2.0), dim=0)
    idcg = torch.where(k > 0, cum_disc[(k - 1).clamp_min(0)], torch.ones_like(k, dtype=torch.float32))
    y_tilde = (pos.float() / idcg[:, None]).clamp(0.0, 1.0)
    bce = F.binary_cross_entropy_with_logits(scores.float(), y_tilde, reduction='none') * valid.float()
    return bce.sum() / valid.float().sum().clamp_min(1.0)


class TabMRanker(nn.Module):
    """TabM (k=16 BatchEnsemble) with PLE numerical encoding + listwise softmax & within-category CE."""

    def __init__(
        self, ple: PiecewiseLinearEncoding, hidden: int = 256, depth: int = 3, k: int = 16, dropout: float = 0.1
    ):
        super().__init__()
        self.ple = ple
        self.k = k
        self.in_proj = nn.Linear(ple.out_dim, hidden)
        self.layers = nn.ModuleList([BatchEnsembleLinear(hidden, hidden, k=k) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(depth)])
        self.dp = nn.Dropout(dropout)
        self.head = BatchEnsembleLinear(hidden, 1, k=k)

    def forward_members(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, M, F] -> member scores [B, M, k]."""
        h = self.in_proj(self.ple(x))
        h = h.unsqueeze(2).expand(-1, -1, self.k, -1)
        for layer, norm in zip(self.layers, self.norms):
            h = h + self.dp(F.gelu(layer(norm(h))))
        return self.head(h).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Ensemble mean score [B, M] in float32."""
        return self.forward_members(x).float().mean(dim=-1)


def train_tabm_ranker(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cat_tr: np.ndarray,
    c_off_tr: np.ndarray,
    fw_tr: np.ndarray,
    base_tr: np.ndarray,
    *,
    k: int = 16,
    hidden: int = 192,
    depth: int = 3,
    n_bins: int = 8,
    epochs: int = 3,
    batch_feeds: int = 64,
    lr: float = 2e-3,
    max_steps: int = 0,
    device: str = 'cpu',
    seed: int = 42,
) -> TabMRanker:
    """Train TabMRanker per feed with listwise softmax + 0.5*within_cat + 0.3*IDCG-BCE + train pos_offset baseline."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    ple = PiecewiseLinearEncoding.fit(X_tr, n_bins=n_bins)
    model = TabMRanker(ple, hidden=hidden, depth=depth, k=k).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    nf = len(c_off_tr) - 1
    feeds = np.arange(nf, dtype=np.int64)
    total_steps = max_steps if max_steps > 0 else max(1, (nf // max(batch_feeds, 1) + 1) * epochs)

    step = 0
    model.train()
    for _ in range(epochs):
        if step >= total_steps:
            break
        perm = rng.permutation(feeds)
        for a in range(0, len(perm), batch_feeds):
            if step >= total_steps:
                break
            fi = perm[a : a + batch_feeds]
            if len(fi) < 2:
                continue
            M_list = c_off_tr[fi + 1] - c_off_tr[fi]
            M_max = int(M_list.max())
            B = len(fi)
            F_dim = X_tr.shape[1]

            xb = np.zeros((B, M_max, F_dim), dtype=np.float32)
            yb = np.zeros((B, M_max), dtype=np.float32)
            cb = np.zeros((B, M_max), dtype=np.int64)
            bb = np.zeros((B, M_max), dtype=np.float32)
            cm = np.zeros((B, M_max), dtype=np.bool_)
            for i, f in enumerate(fi):
                lo, hi = int(c_off_tr[f]), int(c_off_tr[f + 1])
                m = hi - lo
                xb[i, :m] = X_tr[lo:hi]
                yb[i, :m] = y_tr[lo:hi]
                cb[i, :m] = cat_tr[lo:hi]
                bb[i, :m] = base_tr[lo:hi]
                cm[i, :m] = True

            xt = torch.from_numpy(xb).to(dev)
            yt = torch.from_numpy(yb).to(dev)
            ct = torch.from_numpy(cb).to(dev)
            bt = torch.from_numpy(bb).to(dev)
            cmt = torch.from_numpy(cm).to(dev)
            fwt = torch.from_numpy(fw_tr[fi].astype(np.float32)).to(dev)

            mem_sc = model.forward_members(xt) + bt.unsqueeze(-1)

            s_flat = mem_sc.permute(0, 2, 1).reshape(B * k, M_max)
            y_flat = yt.unsqueeze(1).expand(B, k, M_max).reshape(B * k, M_max)
            c_flat = ct.unsqueeze(1).expand(B, k, M_max).reshape(B * k, M_max)
            m_flat = cmt.unsqueeze(1).expand(B, k, M_max).reshape(B * k, M_max)
            w_flat = fwt.unsqueeze(1).expand(B, k).reshape(B * k)

            loss = (
                click_vs_negatives_loss(s_flat, y_flat, m_flat, feed_weights=w_flat)
                + 0.5 * within_category_loss(s_flat, c_flat, y_flat, m_flat, feed_weights=w_flat)
                + 0.3 * idcg_weighted_bce_loss(s_flat, y_flat, m_flat)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            step += 1
    return model


@torch.no_grad()
def predict_tabm(model: TabMRanker, X: np.ndarray, device: str = 'cpu', chunk: int = 8192) -> np.ndarray:
    model.eval()
    dev = torch.device(device)
    out = np.empty(len(X), dtype=np.float64)
    for a in range(0, len(X), chunk):
        xb = torch.from_numpy(X[a : a + chunk].astype(np.float32)).unsqueeze(0).to(dev)
        out[a : a + chunk] = model(xb).squeeze(0).cpu().numpy().astype(np.float64)
    return out
