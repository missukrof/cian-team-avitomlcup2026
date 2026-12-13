from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .feeds import FeedStore
from .histories import HistoryStore
from .production import POS_DEFAULTS, production_order_loss
from .ranker import FeedBatcher, FeedRanker, listwise_loss, score_store
from .replay import REPLAY_SEED

POS_MODES = ('perm', 'fill-batch')
MODES = ('val-a', 'val-b', 'all')


@dataclass
class FinetuneResult:
    epochs: list[dict] = field(default_factory=list)
    base_heldout: np.ndarray | None = None
    heldout: np.ndarray | None = None
    seconds: float = 0.0

    @property
    def delta(self) -> tuple[float, float] | None:
        if self.base_heldout is None or self.heldout is None:
            return None
        d = self.heldout - self.base_heldout
        return float(d.mean()), float(d.std() / np.sqrt(len(d)))


def split_feeds(day: np.ndarray, val_b_from_day: int, mode: str) -> tuple[np.ndarray, np.ndarray | None]:
    """(train feed indices, held-out feed indices or None) of a val store for a fine-tuning mode. val-A = every feed before
    val_b_from_day (val-A-ft and val-A-es together: early stopping is not used here)."""
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}')
    a = np.flatnonzero(day < val_b_from_day)
    b = np.flatnonzero(day >= val_b_from_day)
    return {'val-a': (a, b), 'val-b': (b, a), 'all': (np.arange(len(day)), None)}[mode]


def replay_loss(
    model: FeedRanker, t: dict[str, torch.Tensor], position: dict, device: torch.device, amp: bool = False
) -> torch.Tensor:
    """The nn-train loss of one train batch for a recipe WITHOUT a teacher, through the same calls as the training step of
    ranker.train_ranker: one pass of the trunk (outputs), the click logits at the batch's true display positions (click_logits: for a
    tower model the score plus the exposure term, with the recipe's observation dropout; for a position-input model the score read the
    position itself), the listwise click loss in fp32 and, when the model has the production-order head, + aux_weight * its loss.
    position: the checkpoint's {pos_dropout, aux_weight, aux_depth} (production.pos_hparams)."""
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        out = model.outputs(t)
        logits = model.click_logits(out['score'], t, position['pos_dropout'])
    loss = listwise_loss(logits.float(), t['target'], t['valid'])
    if out['aux'] is not None:
        loss = loss + position['aux_weight'] * production_order_loss(
            out['aux'].float(), t['pos_rel'], t['m'], t['valid'], position['aux_depth']
        )
    return loss


def finetune(
    model: FeedRanker,
    store: FeedStore,
    hist: HistoryStore | None,
    train_feeds: np.ndarray,
    heldout: np.ndarray | None,
    fills: list[float],
    device: torch.device,
    masked: list[str] | None = None,
    epochs: int = 3,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    batch_feeds: int = 32,
    pos_mode: str = 'fill-batch',
    seed: int = 0,
    batcher: FeedBatcher | None = None,
    log=print,
    amp: bool = False,
    score_batch_feeds: int = 32,
    replay: dict | None = None,
    warmup_share: float = 0.0,
) -> FinetuneResult:
    """Fine-tune `model` in place on `train_feeds` of `store`; report held-out NDCG before and after each epoch (diagnostic only).
    replay: {"batcher": FeedBatcher of a train store, "feeds": its feed indices, "position": the checkpoint's position settings} -
    every epoch the batches of those train feeds (batch_feeds each, a new order per epoch) are shuffled in between the val batches
    and trained with replay_loss at their stored display positions. The replay has its own random stream: the val batches, their
    order and their position fills are the ones of the run without replay. None = val only, as before.
    warmup_share: the learning rate rises linearly over the first share of all steps, then stays at `lr`; 0 = constant, as before."""
    if pos_mode not in POS_MODES:
        raise ValueError(f'pos_mode must be one of {POS_MODES}')
    if len(train_feeds) == 0:
        raise ValueError('no feeds to fine-tune on')
    if not 0.0 <= warmup_share < 1.0:
        raise ValueError(f'warmup_share must be in [0, 1), got {warmup_share}')
    if replay is not None and not len(replay['feeds']):
        raise ValueError('replay without feeds: pass None for the run without replay')
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)
    b = batcher or FeedBatcher(store, device, hist, masked)
    res = FinetuneResult()
    if heldout is not None:
        res.base_heldout = _per_feed(store, heldout, score_store(model, b, heldout, fills, score_batch_feeds, amp))
        log(f'  before: held-out NDCG {res.base_heldout.mean():.5f} ({len(heldout):,} feeds) {time.time() - t0:.0f}s')
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    r_feeds = None if replay is None else np.asarray(replay['feeds'], dtype=np.int64)
    r_rng = np.random.default_rng(seed + REPLAY_SEED + 1)
    r_pos = None if replay is None else {**POS_DEFAULTS, **(replay.get('position') or {})}
    n_val, n_rep = -(-len(train_feeds) // batch_feeds), 0 if replay is None else -(-len(r_feeds) // batch_feeds)
    warm = int(np.ceil(warmup_share * epochs * (n_val + n_rep)))
    steps = 0

    def next_lr() -> None:
        """Before every optimizer step: count it and, during the warm-up, set its learning rate."""
        nonlocal steps
        steps += 1
        if warm:
            for g in opt.param_groups:
                g['lr'] = lr * min(1.0, steps / warm)

    def replay_steps(batches: list[np.ndarray]) -> list[float]:
        """One optimizer step per batch of recent train feeds, at their stored (true) display positions, trained as in nn-train."""
        done = []
        for r_batch in batches:
            r_loss = replay_loss(model, replay['batcher'].batch(r_batch), r_pos, device, amp)
            next_lr()
            opt.zero_grad(set_to_none=True)
            r_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            done.append(float(r_loss.detach()))
        return done

    for ep in range(epochs):
        model.train()
        order = rng.permutation(train_feeds)
        losses = []
        r_losses, r_plan = [], [[] for _ in range(n_val + 1)]
        if replay is not None:
            r_order = r_feeds[r_rng.permutation(len(r_feeds))]
            is_replay = r_rng.permutation(np.r_[np.zeros(n_val, dtype=bool), np.ones(n_rep, dtype=bool)])
            for j, a in zip(np.cumsum(~is_replay)[is_replay], range(0, len(r_order), batch_feeds)):
                r_plan[j].append(r_order[a : a + batch_feeds])
        for i in range(0, len(order), batch_feeds):
            r_losses += replay_steps(r_plan[i // batch_feeds])
            feeds = order[i : i + batch_feeds]
            if pos_mode == 'perm':
                t = b.batch(feeds, pos_rng=rng)
            else:
                t = b.batch(feeds, pos_fill=float(rng.choice(fills)))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                scores = model.score(t)
            loss = listwise_loss(scores.float(), t['target'], t['valid'])
            next_lr()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        r_losses += replay_steps(r_plan[n_val])
        row = {'epoch': ep + 1, 'loss': round(float(np.mean(losses)), 4), 'seconds': round(time.time() - t0)}
        if replay is not None:
            row.update(replay_loss=round(float(np.mean(r_losses)), 4), replay_batches=len(r_losses))
            log(
                f'  epoch {ep + 1}: replay loss {row["replay_loss"]:.4f} ({len(r_losses)} batches of train feeds between {n_val} val batches)'
            )
        if heldout is not None:
            res.heldout = _per_feed(store, heldout, score_store(model, b, heldout, fills, score_batch_feeds, amp))
            d = res.heldout - res.base_heldout
            row.update(
                heldout=round(float(res.heldout.mean()), 5),
                delta=round(float(d.mean()), 5),
                delta_se=round(float(d.std() / np.sqrt(len(d))), 5),
            )
            log(
                f'  epoch {ep + 1}: loss {row["loss"]:.4f}  held-out {row["heldout"]:.5f}  Δ {row["delta"]:+.4f} ± {row["delta_se"]:.4f}  {row["seconds"]}s'
            )
        else:
            log(f'  epoch {ep + 1}: loss {row["loss"]:.4f}  {row["seconds"]}s')
        res.epochs.append(row)
    model.eval()
    res.seconds = time.time() - t0
    return res


def _per_feed(store: FeedStore, feeds: np.ndarray, scores: np.ndarray) -> np.ndarray:
    from ..metrics import per_feed_ndcg_fast

    rows = np.concatenate([np.arange(store.offsets[g], store.offsets[g + 1]) for g in feeds])
    feed_of_row = np.repeat(store.feed_id[feeds], np.diff(store.offsets)[feeds])
    _, per = per_feed_ndcg_fast(feed_of_row, store.target[rows], scores[rows])
    return per


__all__ = ['FinetuneResult', 'MODES', 'POS_MODES', 'finetune', 'replay_loss', 'split_feeds']
