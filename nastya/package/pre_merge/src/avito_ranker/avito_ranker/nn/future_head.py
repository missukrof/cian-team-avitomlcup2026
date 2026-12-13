from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..future_model import FUTURE, FUTURE_EXTRA, FUTURE_V3


LEGAL_FUTURE = list(FUTURE)
BANNED = set(FUTURE_EXTRA) | set(FUTURE_V3)

HORIZON_COVERAGE = {'public': 0.254, 'private': 0.146}


class FutureHead(nn.Module):
    """MLP residual. The last layer is zero, so a fresh head adds nothing to the score."""

    def __init__(self, n_in: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(torch.nan_to_num(x, nan=0.0)).squeeze(-1)


def legal_view(x: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Drop v2/v3 columns. Returns the kept matrix, its names, and the positions of the legal future columns inside it."""
    keep = [i for i, c in enumerate(names) if c not in BANNED]
    kept_names = [names[i] for i in keep]
    future_idx = np.array([j for j, c in enumerate(kept_names) if c in LEGAL_FUTURE], dtype=np.int64)
    if len(future_idx) == 0:
        raise ValueError('the head has no legal v1 future column to learn')
    return np.ascontiguousarray(x[:, keep]), kept_names, future_idx


def mask_future(x: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    out[:, columns] = 0.0
    return out


def thin_to_coverage(
    x: np.ndarray, future_idx: np.ndarray, covered: np.ndarray, rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Mark the future of enough covered rows unobserved that the readable share equals `rate`. The Private head is the same
    features as the Public head with the extra observations removed."""
    keep = match_coverage(covered, rate, rng)
    out = np.array(x, dtype=np.float32, copy=True)
    out[np.flatnonzero(~keep)[:, None], future_idx] = np.nan
    return out


def within_feed_z(v: np.ndarray, feed: np.ndarray) -> np.ndarray:
    out = np.zeros(len(v), dtype=np.float64)
    for f in np.unique(feed):
        m = feed == f
        s = v[m]
        sd = float(s.std())
        out[m] = 0.0 if sd == 0.0 else (s - s.mean()) / sd
    return out


def match_coverage(covered: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Drop covered rows until the share of rows with a readable future is `rate`. Already-sparse rows are kept."""
    covered = np.asarray(covered, bool)
    out = covered.copy()
    have = float(covered.mean()) if len(covered) else 0.0
    if have <= rate or have == 0.0:
        return out
    keep = rate / have
    drop = covered & (rng.random(len(covered)) > keep)
    out[drop] = False
    return out


def listwise_loss(score: torch.Tensor, target: torch.Tensor, feed: torch.Tensor) -> torch.Tensor:
    """Mean feed softmax CE. Feeds with no click contribute nothing."""
    loss = score.new_zeros(())
    n = 0
    for f in torch.unique(feed):
        m = feed == f
        y = target[m]
        if not torch.any(y > 0):
            continue
        s = score[m] - score[m].max()
        log_z = torch.logsumexp(s, 0)
        loss = loss + -(s[y > 0] - log_z).mean()
        n += 1
    if n == 0:
        return score.sum() * 0.0
    return loss / n


@dataclass
class HeadTrainResult:
    steps: int
    loss: float


def train_head(
    x: np.ndarray,
    target: np.ndarray,
    feed: np.ndarray,
    future_idx: np.ndarray,
    *,
    base: np.ndarray | None = None,
    steps: int = 40,
    batch_feeds: int = 16,
    lr: float = 1e-2,
    mask_weight: float = 1.0,
    hidden: int = 32,
    seed: int = 0,
    device: str = 'cpu',
    log_every: int = 0,
) -> tuple[FutureHead, HeadTrainResult]:
    """Fit a residual on top of `base` (the frozen key score; zeros when the world cache has no key score).

    Two forwards share the weights. The click loss sees only their difference, so a present column that moves both the same
    way cancels and cannot relearn the click. The second term holds the masked forward at zero, which makes the applied
    residual equal to that difference."""
    if len(future_idx) == 0:
        raise ValueError('the head has no future columns')
    torch.manual_seed(seed)
    head = FutureHead(x.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    xt = torch.tensor(np.nan_to_num(x, nan=0.0), dtype=torch.float32, device=device)
    yt = torch.tensor(target, dtype=torch.float32, device=device)
    ft = torch.tensor(feed, dtype=torch.int64, device=device)
    bt = (
        torch.zeros(len(x), dtype=torch.float32, device=device)
        if base is None
        else torch.tensor(base, dtype=torch.float32, device=device)
    )
    cols = torch.tensor(np.asarray(future_idx, np.int64), dtype=torch.int64, device=device)
    feeds = np.unique(feed)
    rng = np.random.default_rng(seed)
    last = 0.0
    head.train()
    for step in range(steps):
        take = rng.choice(feeds, size=min(batch_feeds, len(feeds)), replace=False)
        m = np.isin(feed, take)
        mb = torch.tensor(m, dtype=torch.bool, device=device)
        xb, yb, fb, bb = xt[mb], yt[mb], ft[mb], bt[mb]
        full = head(xb)
        blind = head(mask_future(xb, cols))
        loss = listwise_loss(bb + (full - blind), yb, fb) + mask_weight * blind.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss.detach())
        if log_every and (step % log_every == 0 or step + 1 == steps):
            print(f'seed {seed} step {step + 1}/{steps} loss {last:.4f}', flush=True)
    head.eval()
    return head, HeadTrainResult(steps, last)


@torch.no_grad()
def residual(head: FutureHead, x: np.ndarray, future_idx: np.ndarray, device: str = 'cpu') -> np.ndarray:
    """The increment: head(row) - head(row with the future wiped). Present columns cancel, including at apply time."""
    head.eval()
    t = torch.tensor(np.nan_to_num(x, nan=0.0), dtype=torch.float32, device=device)
    cols = torch.tensor(np.asarray(future_idx, np.int64), dtype=torch.int64, device=device)
    return (head(t) - head(mask_future(t, cols))).cpu().numpy().astype(np.float64)


def per_feed_ndcg(score: np.ndarray, target: np.ndarray, feed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NDCG of each feed that has a click, and the feed ids, in the same order."""
    feeds = np.unique(feed)
    out, ids = [], []
    for f in feeds:
        m = feed == f
        y = target[m]
        k = int(y.sum())
        if k <= 0:
            continue
        order = np.argsort(-score[m], kind='stable')
        discounts = 1.0 / np.log2(np.arange(1, int(m.sum()) + 1) + 1)
        dcg = float((y[order] * discounts).sum())
        ideal_k = float(np.sum(1.0 / np.log2(np.arange(1, k + 1) + 1)))
        out.append(dcg / ideal_k)
        ids.append(f)
    return np.asarray(out), np.asarray(ids)


def _half_means(delta: np.ndarray, day_b: np.ndarray) -> tuple[float, float]:
    a = float(delta[~day_b].mean()) if np.any(~day_b) else 0.0
    b = float(delta[day_b].mean()) if np.any(day_b) else 0.0
    return a, b


def _feed_table(feed: np.ndarray, day_b: np.ndarray, cold: np.ndarray) -> tuple[dict[int, bool], dict[int, bool]]:
    day, is_cold = {}, {}
    for f, d, c in zip(feed, day_b, cold):
        day[int(f)] = bool(d)
        is_cold[int(f)] = bool(c)
    return day, is_cold


def choose_lambda(
    base: np.ndarray,
    extra: np.ndarray,
    target: np.ndarray,
    feed: np.ndarray,
    day_b: np.ndarray,
    cold: np.ndarray,
    grid: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0),
) -> dict:
    """Cross-fit one mix weight on the within-feed z-score of the residual: pick on one val day, read on the other, and the
    mirror. A cold-only weight replaces it on cold rows only when both read days gain >= +0.0001 there against the global
    weight and neither read day loses NDCG on all feeds."""
    extra = within_feed_z(np.asarray(extra, np.float64), feed)
    feed_day, feed_cold = _feed_table(feed, day_b, cold)
    base_nd, ids = per_feed_ndcg(base, target, feed)

    def delta_of(lam: float, cold_lam: float | None = None) -> np.ndarray:
        use = np.full(len(base), lam, dtype=np.float64)
        if cold_lam is not None:
            use[np.asarray(cold, bool)] = cold_lam
        nd, got = per_feed_ndcg(base + use * extra, target, feed)
        assert np.array_equal(got, ids)
        return nd - base_nd

    chosen = []
    read_delta = {}
    for fit_b in (False, True):
        best_l, best_g = 0.0, -1e9
        db = np.array([feed_day[int(i)] for i in ids])
        fit = db == fit_b
        if not np.any(fit):
            raise ValueError('a val half has no scored feed')
        for lam in grid:
            g = float(delta_of(lam)[fit].mean())
            if g > best_g:
                best_l, best_g = float(lam), g
        chosen.append(best_l)
        db = np.array([feed_day[int(i)] for i in ids])
        d = delta_of(best_l)
        for i, v, keep in zip(ids, d, db != fit_b):
            if keep:
                read_delta[int(i)] = float(v)
    order = np.array(sorted(read_delta))
    delta = np.array([read_delta[int(i)] for i in order])
    db = np.array([feed_day[int(i)] for i in order])
    a, b = _half_means(delta, db)

    use_cold = False
    cold_lams = []
    if any(feed_cold.values()):
        sides = []
        for fit_b, lam in ((False, chosen[0]), (True, chosen[1])):
            best_c, best_g = lam, -1e9
            db = np.array([feed_day[int(i)] for i in ids])
            cold_m = np.array([feed_cold[int(i)] for i in ids])
            fit_cold = cold_m & (db == fit_b)
            if not np.any(fit_cold):
                cold_lams.append(lam)
                sides.append(False)
                continue
            for c in grid:
                g = float(delta_of(lam, c)[fit_cold].mean())
                if g > best_g:
                    best_c, best_g = float(c), g
            d = delta_of(lam, best_c)
            d0 = delta_of(lam)
            read = db != fit_b
            cold_vs = float((d - d0)[cold_m & read].mean()) if np.any(cold_m & read) else 0.0
            all_vs = float((d - d0)[read].mean()) if np.any(read) else 0.0
            sides.append(cold_vs >= 0.0001 and all_vs >= -1e-12)
            cold_lams.append(best_c)
        use_cold = all(sides)
    return {
        'lambda': chosen,
        'day_A': a,
        'day_B': b,
        'mean': 0.5 * (a + b),
        'cold_lambda': cold_lams if use_cold else None,
        'use_cold': use_cold,
    }


def new_worlds_win(new_delta: tuple[float, float], old_delta: tuple[float, float]) -> bool:
    """new_delta / old_delta are (day A, day B) NDCG gains of that head family."""
    gap = (new_delta[0] - old_delta[0], new_delta[1] - old_delta[1])
    return 0.5 * (gap[0] + gap[1]) >= 0.0003 and min(gap) >= -0.0001


def a16_band(val_gain: float) -> tuple[float, float]:
    """Public forecast for a new input: 0.95 × the coverage-adjusted val gain × [0.6, 1.2]."""
    scaled = 0.95 * float(val_gain)
    return scaled * 0.6, scaled * 1.2


def clears_submit_bar(val_gain: float, top1_share: float, se_unit: float = 0.0018) -> bool:
    """The low end of the forecast clears about two paired Public SE. `top1_share` is the share of Public feeds whose top-1 moves."""
    lo, _ = a16_band(val_gain)
    se = se_unit * float(np.sqrt(max(top1_share, 0.0)))
    return lo >= 2.0 * se


def covered_from_names(x: np.ndarray, names: list[str]) -> np.ndarray:
    if 'next_lgap' not in names:
        raise ValueError('need next_lgap to know which rows observed a later show')
    return np.isfinite(x[:, names.index('next_lgap')])


def prepare_horizon(
    x: np.ndarray, future_idx: np.ndarray, covered: np.ndarray, horizon: str | None, seed: int
) -> np.ndarray:
    """`None` keeps the world as built (the old-world control). public / private thin the readable future to that test share."""
    if horizon is None:
        return x
    if horizon not in HORIZON_COVERAGE:
        raise ValueError(f'horizon must be public, private or None, got {horizon!r}')
    return thin_to_coverage(x, future_idx, covered, HORIZON_COVERAGE[horizon], np.random.default_rng(seed))


def fit_heads(
    x: np.ndarray,
    target: np.ndarray,
    feed: np.ndarray,
    future_idx: np.ndarray,
    *,
    seeds: tuple[int, ...],
    covered: np.ndarray | None = None,
    horizon: str | None = None,
    horizon_seed: int = 0,
    **train_kw,
) -> list[FutureHead]:
    """One head per seed, on the whole given world. The trunk is not an argument: nothing here can unfreeze it."""
    xx = x if covered is None else prepare_horizon(x, future_idx, covered, horizon, horizon_seed)
    heads = []
    for s in seeds:
        head, _ = train_head(xx, target, feed, future_idx, seed=int(s), **train_kw)
        heads.append(head)
    return heads


def mean_residual(heads: list[FutureHead], x: np.ndarray, future_idx: np.ndarray, device: str = 'cpu') -> np.ndarray:
    if not heads:
        raise ValueError('no heads')
    return np.mean([residual(h, x, future_idx, device) for h in heads], axis=0)


def oof_residual(
    x: np.ndarray,
    target: np.ndarray,
    feed: np.ndarray,
    future_idx: np.ndarray,
    *,
    n_folds: int = 3,
    seeds: tuple[int, ...] = (0,),
    **train_kw,
) -> np.ndarray:
    """A head never scores a feed it trained on. Fold is feed_id % n_folds, the same split the FX inputs use."""
    if n_folds < 2:
        raise ValueError('n_folds must be >= 2')
    fold = np.asarray(feed) % n_folds
    out = np.full(len(x), np.nan, dtype=np.float64)
    for k in range(n_folds):
        tr, te = fold != k, fold == k
        if not np.any(tr) or not np.any(te):
            raise ValueError(f'fold {k} is empty; feed ids do not cover {n_folds} folds')
        acc = [
            residual(train_head(x[tr], target[tr], feed[tr], future_idx, seed=int(s), **train_kw)[0], x[te], future_idx)
            for s in seeds
        ]
        out[te] = np.mean(acc, axis=0)
    return out


def compare_families(
    base: np.ndarray,
    target: np.ndarray,
    feed: np.ndarray,
    day_b: np.ndarray,
    cold: np.ndarray,
    new_extra: np.ndarray,
    old_extra: np.ndarray,
    **lambda_kw,
) -> dict:
    """Val decision. Both families are mixed on top of the current score; the existing future layer is left inside `base`."""
    new = choose_lambda(base, new_extra, target, feed, day_b, cold, **lambda_kw)
    old = choose_lambda(base, old_extra, target, feed, day_b, cold, **lambda_kw)
    return {
        'new': new,
        'old': old,
        'adopt_new': new_worlds_win((new['day_A'], new['day_B']), (old['day_A'], old['day_B'])),
    }


def save_heads(path: Path, heads: list[FutureHead], names: list[str]) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        'names': list(names),
        'n_in': int(heads[0].net[0].in_features),
        'hidden': int(heads[0].net[0].out_features),
        'n': len(heads),
    }
    (path / 'meta.json').write_text(json.dumps(meta, indent=1))
    for i, h in enumerate(heads):
        torch.save(h.state_dict(), path / f'head_{i}.pt')


def load_heads(path: Path) -> tuple[list[FutureHead], list[str]]:
    path = Path(path)
    meta = json.loads((path / 'meta.json').read_text())
    heads = []
    for i in range(meta['n']):
        h = FutureHead(meta['n_in'], meta['hidden'])
        h.load_state_dict(torch.load(path / f'head_{i}.pt', map_location='cpu', weights_only=True))
        h.eval()
        heads.append(h)
    return heads, list(meta['names'])


def train_from_cache(
    cache: Path,
    worlds: list[int],
    out: Path,
    *,
    horizon: str | None,
    seeds: tuple[int, ...],
    steps: int | None = None,
    epochs: int = 0,
    hidden: int = 32,
    horizon_seed: int = 0,
    batch_feeds: int = 64,
) -> dict:
    """Fit one family on cached world matrices (FEATURES order, from future_model.build_worlds). Does not rebuild them.
    `epochs` counts passes over the feeds when `steps` is omitted."""
    from ..future_model import FEATURES, load_worlds

    X, y, feed = load_worlds(Path(cache), worlds)
    x, names, future_idx = legal_view(X, list(FEATURES))
    covered = covered_from_names(x, names)
    xx = prepare_horizon(x, future_idx, covered, horizon, horizon_seed)
    n_feeds = int(len(np.unique(feed)))
    if steps is None:
        steps = max(1, int(np.ceil(n_feeds / batch_feeds)) * max(epochs, 1))
    print(
        f'fm-head: {len(y):,} rows, {n_feeds:,} feeds, {steps} steps, later show {float(np.mean(covered)):.1%} -> '
        f'{float(np.mean(covered_from_names(xx, names))):.1%} after horizon {horizon}, seeds {list(seeds)}',
        flush=True,
    )
    heads = fit_heads(
        xx,
        y,
        feed,
        future_idx,
        seeds=seeds,
        steps=steps,
        hidden=hidden,
        batch_feeds=batch_feeds,
        log_every=max(1, steps // 20),
    )
    save_heads(Path(out), heads, names)
    return {
        'rows': int(len(y)),
        'clicks': int(np.sum(y)),
        'feeds': n_feeds,
        'steps': int(steps),
        'covered': float(np.mean(covered)),
        'trained_covered': float(np.mean(covered_from_names(xx, names))),
        'horizon': horizon,
        'worlds': list(worlds),
        'seeds': list(seeds),
        'features': names,
    }
