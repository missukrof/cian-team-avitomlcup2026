from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

KD_DEFAULTS = {
    'teacher': None,
    'kd_weight': 0.0,
    'kd_temp': 1.0,
    'kd_target': 'click',
    'kd_transform': 'softmax',
    'kd_margin': 2.0,
    'kd_within': 1.0,
}
KD_TARGETS = ('click', 'relevance')
KD_TRANSFORMS = ('softmax', 'affine')
COMBINE = 'mean_log_softmax'


def store_fingerprint(feed_id: np.ndarray, offsets: np.ndarray, item_id: np.ndarray) -> str:
    h = hashlib.sha1()
    for a in (feed_id, offsets, item_id):
        h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
    return h.hexdigest()


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def per_feed_log_softmax(scores: np.ndarray, offsets: np.ndarray, chunk_feeds: int = 200_000) -> np.ndarray:
    if len(scores) != offsets[-1]:
        raise ValueError(f'{len(scores)} scores for {offsets[-1]} rows')
    if not np.isfinite(scores).all():
        raise ValueError('scores contain NaN / inf')
    if (np.diff(offsets) <= 0).any():
        raise ValueError('empty feeds are not supported')
    out = np.empty(len(scores), np.float32)
    n_feeds = len(offsets) - 1
    for a in range(0, n_feeds, chunk_feeds):
        b = min(a + chunk_feeds, n_feeds)
        lo, hi = offsets[a], offsets[b]
        s = scores[lo:hi].astype(np.float64)
        starts = offsets[a:b] - lo
        lengths = np.diff(offsets[a : b + 1])
        mx = np.repeat(np.maximum.reduceat(s, starts), lengths)
        lse = np.repeat(np.log(np.add.reduceat(np.exp(s - mx), starts)), lengths)
        out[lo:hi] = s - mx - lse
    return out


def combine_members(member_scores: list[np.ndarray], offsets: np.ndarray) -> np.ndarray:
    if not member_scores:
        raise ValueError('no teacher members')
    acc = np.zeros(offsets[-1], np.float64)
    for s in member_scores:
        acc += per_feed_log_softmax(s, offsets)
    return per_feed_log_softmax(acc / len(member_scores), offsets)


def save_teacher(path: Path, logp: np.ndarray, meta: dict) -> None:
    np.save(path, logp.astype(np.float32))
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1))


def teacher_path(out_dir: Path, name: str, split: str) -> Path:
    return out_dir / f'teacher_{name}_{split}.npy'


def load_teacher(path: Path, feed_id: np.ndarray, offsets: np.ndarray, item_id: np.ndarray) -> tuple[np.ndarray, dict]:
    """(per-row log-probabilities, meta) of a teacher file, checked against the store it will be used with."""
    meta_path = path.with_suffix('.json')
    if not path.exists() or not meta_path.exists():
        raise FileNotFoundError(f'{path} (+ .json) not found: build it with nn-teacher')
    meta = json.loads(meta_path.read_text())
    if meta.get('fingerprint') != store_fingerprint(feed_id, offsets, item_id):
        raise ValueError(
            f'{path.name} was built on another store (feeds / rows / candidates differ): rebuild it with nn-teacher'
        )
    logp = np.load(path, mmap_mode='r')
    if logp.shape != (offsets[-1],):
        raise ValueError(f'{path.name}: {logp.shape} values for {offsets[-1]} rows')
    return np.asarray(logp, dtype=np.float32), meta


def kd_hparams(settings: dict | None) -> dict:
    settings = settings or {}
    extra = set(settings) - set(KD_DEFAULTS)
    if extra:
        raise ValueError(f'unknown distillation keys: {sorted(extra)}')
    s = {**KD_DEFAULTS, **settings}
    s['kd_weight'], s['kd_temp'], s['kd_margin'] = float(s['kd_weight']), float(s['kd_temp']), float(s['kd_margin'])
    s['kd_within'] = float(s['kd_within'])
    if s['kd_within'] < 0:
        raise ValueError(f'kd_within must be >= 0, got {s["kd_within"]}')
    if s['kd_within'] != 1.0 and s['kd_transform'] != 'softmax':
        raise ValueError('kd_within applies to the softmax labels (kd_transform softmax)')
    if not 0.0 <= s['kd_weight'] <= 1.0:
        raise ValueError(f'kd_weight must be in [0, 1], got {s["kd_weight"]}')
    if s['kd_temp'] <= 0:
        raise ValueError(f'kd_temp must be > 0, got {s["kd_temp"]}')
    if s['kd_target'] not in KD_TARGETS:
        raise ValueError(f'kd_target must be one of {KD_TARGETS}, got {s["kd_target"]!r}')
    if s['kd_transform'] not in KD_TRANSFORMS:
        raise ValueError(f'kd_transform must be one of {KD_TRANSFORMS}, got {s["kd_transform"]!r}')
    if not s['kd_margin'] > 0:
        raise ValueError(f'kd_margin must be > 0, got {s["kd_margin"]}')
    if s['kd_transform'] == 'affine' and s['kd_temp'] != 1.0:
        raise ValueError('kd_transform affine has no temperature: leave kd_temp at 1')
    if s['kd_weight'] > 0 and not s['teacher']:
        raise ValueError('kd_weight > 0 needs a teacher')
    return s


def distill_loss(
    logits: torch.Tensor,
    teacher_logp: torch.Tensor,
    valid: torch.Tensor,
    temperature: float = 1.0,
    cat: torch.Tensor | None = None,
    within: float = 1.0,
) -> torch.Tensor:
    t = float(temperature)
    neg = torch.finfo(logits.dtype).min / 4
    log_q = F.log_softmax((logits / t).masked_fill(~valid, neg), dim=-1)
    log_p = F.log_softmax((teacher_logp / t).masked_fill(~valid, neg), dim=-1)
    p = log_p.exp() * valid
    kl = (p * (log_p - log_q)).masked_fill(~valid, 0.0).sum(-1)
    if within != 1.0:
        if cat is None:
            raise ValueError("within-category weighting of the KL needs the candidates' categories")
        same = (cat[:, :, None] == cat[:, None, :]) & valid[:, None, :] & valid[:, :, None]
        lpc = torch.logsumexp(log_p[:, None, :].expand_as(same).masked_fill(~same, neg), -1)
        lqc = torch.logsumexp(log_q[:, None, :].expand_as(same).masked_fill(~same, neg), -1)
        kl_cat = (p * (lpc - lqc)).masked_fill(~valid, 0.0).sum(-1)
        kl = kl_cat + float(within) * (kl - kl_cat)
    keep = valid.sum(-1) >= 2
    if not keep.any():
        return logits.sum() * 0.0
    return kl[keep].mean() * t * t


def affine_labels(teacher_logp: torch.Tensor, valid: torch.Tensor, margin: float) -> torch.Tensor:
    top = teacher_logp.masked_fill(~valid, float('-inf')).amax(-1, keepdim=True)
    top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
    y = torch.where(valid, (float(margin) + teacher_logp - top).clamp_min(0.0), torch.zeros_like(teacher_logp))
    return y / y.sum(-1, keepdim=True).clamp_min(torch.finfo(y.dtype).tiny)


def affine_distill_loss(
    logits: torch.Tensor, teacher_logp: torch.Tensor, valid: torch.Tensor, margin: float
) -> torch.Tensor:
    neg = torch.finfo(logits.dtype).min / 4
    log_q = F.log_softmax(logits.masked_fill(~valid, neg), dim=-1)
    y = affine_labels(teacher_logp, valid, margin)
    kl = (torch.xlogy(y, y) - y * log_q).masked_fill(~valid, 0.0).sum(-1)
    keep = valid.sum(-1) >= 2
    if not keep.any():
        return logits.sum() * 0.0
    return kl[keep].mean()


def kd_term(
    logits: torch.Tensor, teacher_logp: torch.Tensor, valid: torch.Tensor, kd: dict, cat: torch.Tensor | None = None
) -> torch.Tensor:
    if kd['kd_transform'] == 'affine':
        return affine_distill_loss(logits, teacher_logp, valid, kd['kd_margin'])
    return distill_loss(logits, teacher_logp, valid, kd['kd_temp'], cat, kd.get('kd_within', 1.0))


def softness(logp: np.ndarray, target: np.ndarray, offsets: np.ndarray) -> dict:
    m = np.diff(offsets)
    p = np.exp(logp.astype(np.float64))
    pos = (target > 0).astype(np.float64)
    mass = np.add.reduceat(p * pos, offsets[:-1])
    ent = -np.add.reduceat(p * logp, offsets[:-1])
    has = np.add.reduceat(pos, offsets[:-1]) > 0
    return {
        'click_mass': float(mass[has].mean()),
        'uniform_mass': float((np.add.reduceat(pos, offsets[:-1]) / m)[has].mean()),
        'entropy': float(ent[has].mean()),
        'log_m': float(np.log(m)[has].mean()),
    }


def build_teacher(
    out_dir: Path,
    name: str,
    checkpoints: list[Path],
    split: str,
    fills: list[float],
    device: str,
    batch_feeds: int = 128,
    amp: bool = False,
    prefetch: int = 0,
    log=print,
    target: str = 'click',
    length_sort: bool = False,
    term: np.ndarray | None = None,
    term_info: dict | None = None,
) -> dict:
    from ..rescore import masked_columns_of
    from .extra import attach_extra, extra_path
    from .feeds import FeedStore
    from .histories import HistoryStore
    from .pretrain import pick_device
    from .ranker import FeedBatcher, load_ranker_checkpoint, ranker_from_hparams, score_store

    if not checkpoints:
        raise ValueError('no teacher members')
    if target not in KD_TARGETS:
        raise ValueError(f'target must be one of {KD_TARGETS}, got {target!r}')
    stored = split == 'train' and target == 'click'
    stems = [c.stem for c in checkpoints]
    if len(set(stems)) != len(stems):
        raise ValueError(f'duplicate teacher members: {stems}')
    dev = pick_device(device)
    store = FeedStore.load(out_dir / f'feeds_{split}.npz')
    fp = store_fingerprint(store.feed_id, store.offsets, store.item_id)
    base_columns, attached = list(store.columns), ()
    positions = 'stored' if stored else f'fills {list(fills)}'
    output = 'click' if stored else 'score'
    cache_dir = out_dir / 'teacher_cache'
    cache_dir.mkdir(exist_ok=True)
    hists: dict[str, HistoryStore] = {}
    members, member_meta = {}, []
    for ckpt in checkpoints:
        sha = file_sha1(ckpt)
        cpath = cache_dir / f'{ckpt.stem}_{split}.npy'
        want = {'checkpoint_sha1': sha, 'fingerprint': fp, 'positions': positions, 'output': output}
        hp, state = load_ranker_checkpoint(ckpt)
        ext = tuple(hp.get('extra') or ())
        if ext:
            want['extra'] = [
                [b, extra_path(out_dir, split, b).stat().st_size, extra_path(out_dir, split, b).stat().st_mtime_ns]
                for b in ext
            ]
        if hp.get('cv_bias'):
            from .attn_bias import cvb_path

            cp_ = cvb_path(out_dir, split, hp.get('hist_suffix', ''))
            want['cvb'] = (
                [cp_.name, cp_.stat().st_size, cp_.stat().st_mtime_ns] if cp_.exists() else [cp_.name, None, None]
            )
        if (
            cpath.exists()
            and cpath.with_suffix('.json').exists()
            and json.loads(cpath.with_suffix('.json').read_text()) == want
        ):
            scores = np.load(cpath)
            log(f'  {ckpt.stem}: cached scores ({cpath.name})')
        else:
            import time

            t0 = time.time()
            if ext != attached:
                store.x_extra, store.columns = None, list(base_columns)
                attach_extra(store, out_dir, split, list(ext))
                attached = ext
            if store.columns != list(hp['columns']):
                raise ValueError(
                    f'{ckpt.name}: feature columns differ from {out_dir}/feeds_{split}.npz - a teacher member must '
                    f'have been trained on these stores'
                )
            masked = masked_columns_of(hp, store.columns, None, ckpt)
            hist = None
            if hp.get('history'):
                suffix = hp.get('hist_suffix', '')
                if suffix not in hists:
                    hists[suffix] = HistoryStore.load(out_dir / f'hist_{split}{suffix}.npz')
                hist = hists[suffix]
            model = ranker_from_hparams(hp, state, hist.max_len if hist is not None else None).to(dev).eval()
            if hp.get('cv_bias'):
                from .attn_bias import attach_cv_bias

                attach_cv_bias(store, out_dir, split, hp.get('hist_suffix', ''), hist.max_len)
            batcher = FeedBatcher(store, dev, hist, masked, release_host=False, cv_bias=bool(hp.get('cv_bias')))
            scores = score_store(
                model,
                batcher,
                None,
                None if stored else fills,
                batch_feeds=batch_feeds,
                amp=amp,
                prefetch=prefetch,
                output=output,
                sort_by_length=length_sort,
            )
            del model, batcher
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
            if not np.isfinite(scores).all():
                raise ValueError(f'{ckpt.name}: non-finite scores on {split}')
            np.save(cpath, scores)
            cpath.with_suffix('.json').write_text(json.dumps(want, indent=1))
            log(f'  {ckpt.stem}: scored {split} ({output} at {positions}) in {time.time() - t0:.0f}s')
        members[ckpt.stem] = scores
        member_meta.append({'checkpoint': str(ckpt), 'sha1': sha})
    if attached:
        store.x_extra, store.columns = None, list(base_columns)
    logp = combine_members(list(members.values()), store.offsets)
    if term is not None:
        term = np.asarray(term, np.float64)
        if term.shape != (int(store.offsets[-1]),) or not np.isfinite(term).all():
            raise ValueError(
                f'term: {term.shape} values (finite: {bool(np.isfinite(term).all())}) for {store.offsets[-1]} rows'
            )
        logp = per_feed_log_softmax(logp.astype(np.float64) + term, store.offsets)
    meta = {
        'name': name,
        'split': split,
        'combine': COMBINE,
        'target': target if split == 'train' else 'relevance',
        'positions': positions,
        'output': output,
        'members': member_meta,
        'fingerprint': fp,
        'n_rows': int(store.offsets[-1]),
        'n_feeds': int(store.n_feeds),
    }
    if term is not None:
        meta['term'] = {
            **(term_info or {}),
            'nonzero_share': float((term != 0).mean()),
            'mean_abs': float(np.abs(term).mean()),
        }
    path = teacher_path(out_dir, name, split)
    save_teacher(path, logp, meta)
    return {'path': path, 'meta': meta, 'members': members, 'logp': logp, 'store': store}


__all__ = [
    'COMBINE',
    'KD_DEFAULTS',
    'KD_TARGETS',
    'KD_TRANSFORMS',
    'affine_distill_loss',
    'affine_labels',
    'build_teacher',
    'combine_members',
    'distill_loss',
    'file_sha1',
    'kd_hparams',
    'kd_term',
    'load_teacher',
    'per_feed_log_softmax',
    'save_teacher',
    'softness',
    'store_fingerprint',
    'teacher_path',
]
