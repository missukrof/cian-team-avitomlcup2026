from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import cluster as CL
from . import data as D
from .feats import build_inputs
from .model import Ranker, click_target, feed_corr, lambda_loss, listwise, lr_at, n_params, order_target
from .optim import make_optimisers
from . import x2 as X2

REGIMES = ('fresh', 'k4', 'k7')


def args_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['fit', 'score', 'teacher', 'ft'])
    ap.add_argument('--store')
    ap.add_argument('--data')
    ap.add_argument('--assets')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tags', default='', help='train stores to load, comma separated (default: all 16)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=951)
    ap.add_argument('--width', type=int, default=192)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--retr', type=int, default=16)
    ap.add_argument('--drop', type=float, default=0.1)
    ap.add_argument('--epochs', type=float, default=10.0)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--max-feeds', type=int, default=512)
    ap.add_argument('--budget', type=int, default=32768)
    ap.add_argument('--warm', type=int, default=500)
    ap.add_argument('--cool', type=float, default=0.2)
    ap.add_argument('--cool-dose', type=float, default=0.02)
    ap.add_argument('--pool-p', type=float, default=0.5, help='random-order pool: train feeds with p above this')
    ap.add_argument(
        '--pool-min-m', type=int, default=50, help='random-order pool: only feeds with at least this many candidates'
    )
    ap.add_argument('--aux', type=float, default=0.5)
    ap.add_argument('--aux-end', type=float, default=0.1)
    ap.add_argument('--teacher', default='')
    ap.add_argument('--kd', type=float, default=0.5)
    ap.add_argument(
        '--pmi', action='store_true', help='cluster-transition statistics (failed check P1, off by default)'
    )
    ap.add_argument('--no-expo', action='store_true')
    ap.add_argument('--no-muon', action='store_true')
    ap.add_argument(
        '--host-data',
        action='store_true',
        help='item tables and stores stay in host memory, only batches go to the device '
        '(a card with < 40 GB, e.g. L4); the recipe and the random streams are unchanged; not with --pmi / --full',
    )
    ap.add_argument(
        '--full',
        action='store_true',
        help='R44-FULL: item-level statistics with an honest age (needs STORE/<tag>/hitem.npy)',
    )
    ap.add_argument('--k1', type=int, default=128)
    ap.add_argument('--k2', type=int, default=128)
    ap.add_argument('--window', type=int, default=5)
    ap.add_argument('--holdout', type=int, default=30000)
    ap.add_argument('--eval-every', type=int, default=5000)
    ap.add_argument('--ckpt-every', type=int, default=2000)
    ap.add_argument('--max-steps', type=int, default=0, help='stop after this many steps (smoke runs)')
    ap.add_argument(
        '--guard',
        type=float,
        default=0.002,
        help='use the best hold-out state when the last step is worse by more than this',
    )
    ap.add_argument(
        '--dump-train', action='store_true', help='score mode: also write the scores of all train rows (teacher member)'
    )
    ap.add_argument('--members', default='')
    ap.add_argument('--no-test', action='store_true')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--ft-seeds', type=int, default=3)
    ap.add_argument('--ft-epochs', type=float, default=4.0)
    ap.add_argument('--ft-lr', type=float, default=5e-5)
    ap.add_argument('--regimes', default=','.join(REGIMES))

    g = ap.add_argument_group('which train feeds are fitted')
    g.add_argument('--only-pool', action='store_true', help='fit only the random-order pool (--pool-p, --pool-min-m)')
    g.add_argument(
        '--fit-days', default='', help='LO:HI, train days counted from the first one (0..13), both ends included'
    )
    g.add_argument(
        '--user-fold', default='', help='K:k:in fits only the users of fold k of K; K:k:out fits all the others'
    )
    g.add_argument('--fit-m', default='', help='LO:HI, only feeds with this many candidates')
    g.add_argument('--fit-h', default='', help='LO:HI, history length')
    g.add_argument(
        '--feed-w', default='', help='npz (feed_id, w): weight of each train feed in the click loss (ln.mkweights)'
    )
    g = ap.add_argument_group('how a batch is shown (training only, except --no-hist)')
    g.add_argument(
        '--age-aug', action='store_true', help='statistics of a random older corpus instead of the newest allowed one'
    )
    g.add_argument(
        '--cold-sim', type=float, default=0.0, help='share of candidates read as never shown (exposure set to 0)'
    )
    g.add_argument(
        '--cand-drop', type=float, default=0.0, help='share of the not-clicked candidates hidden at each step'
    )
    g.add_argument(
        '--hist-cut', type=float, default=0.0, help='share of feeds whose 1-8 newest history events are hidden'
    )
    g.add_argument('--no-hist', action='store_true', help='the member never sees the history (training and scoring)')
    g.add_argument(
        '--chrono',
        action='store_true',
        help='each pass goes through the train days in the order of time (use whole --epochs)',
    )
    g.add_argument(
        '--cool-recent', type=int, default=0, help='in the cooldown half of the batches come from the last N train days'
    )
    g = ap.add_argument_group('what is optimised')
    g.add_argument(
        '--ref', default='', help='reference scores of the train rows (npy) for --ncl / --boost; must be out of fold'
    )
    g.add_argument(
        '--ncl', type=float, default=0.0, help='weight of the penalty on the within-feed correlation with --ref'
    )
    g.add_argument(
        '--ncl-floor',
        type=float,
        default=0.0,
        help='the penalty acts only on the part of the correlation above this level',
    )
    g.add_argument(
        '--boost',
        type=float,
        default=0.0,
        help='the click loss is taken on score + BOOST * ref (the member learns what ref lacks)',
    )
    g.add_argument(
        '--boost-own', type=float, default=0.5, help="with --boost: weight of the click loss on the member's own score"
    )
    g.add_argument(
        '--lam-w', type=float, default=0.0, help='share of the NDCG-weighted pairwise loss in the click loss'
    )
    g.add_argument(
        '--dump-order',
        action='store_true',
        help='score mode: also write the production-order head on val (fresh) and test, '
        'read in the production-order domain (where it was trained) and in float32',
    )
    g.add_argument(
        '--oof',
        default='',
        help='teacher mode: K:in / K:out - members are user-fold runs; every row takes a member that did not fit its user',
    )
    g = ap.add_argument_group('future-impression inputs (X2)')
    g.add_argument(
        '--x2',
        action='store_true',
        help="41 label-free inputs from the later / earlier appearances of the candidate's item in "
        'other feeds of the same part (ln/x2.py); the pool and the horizon of a train feed are drawn anew at every epoch',
    )
    g.add_argument(
        '--x2-super-pool',
        type=float,
        default=0.08,
        help='share of train feeds kept in memory as the source of the pools',
    )
    g.add_argument(
        '--x2-probe', type=int, default=128, help='train index: appearances of an item inspected in each direction'
    )
    g.add_argument(
        '--x2-probe-eval', type=int, default=160, help='val / test index: the same (every feed is in the pool there)'
    )
    g.add_argument(
        '--x2-rand-p',
        type=float,
        default=0.5,
        help='a train query feed with rand_p above this takes the pool share of '
        'random-order feeds (twice the share of the others, check R57)',
    )
    g.add_argument(
        '--x2-val-source', default='val+test', choices=['val+test', 'val'], help='feeds that form the pool of val rows'
    )
    g.add_argument(
        '--x2-mult',
        default='0.6:1.6',
        help='LO:HI log-uniform density multiplier of the train pools (R65 F3.1: a denser arm '
        'reads the trace of a click as strong as on val; the super-pool must hold BASE_RANDOM * HI)',
    )
    g.add_argument(
        '--hist-restore',
        default='',
        help='folder with <tag>.npz (pos, src, loc): history events without a vector get the vector '
        'of the same item from the own part (src 0) or the train table (src 1) - ln/hist_restore.py, R65 F10.1',
    )
    g.add_argument(
        '--x2-lr-mult',
        type=float,
        default=1.0,
        help='learning-rate multiplier of the X2 tower and of its direct path '
        '(1 from scratch; about 10 when a trained member is continued with --init-from at a small --lr)',
    )
    g = ap.add_argument_group('behavioural item tables (cf/)')
    g.add_argument(
        '--cf',
        default='',
        help='comma-separated cf_<name>.pt tables (python -m cf.embed): item vectors per causal corpus as '
        'tokens, their cosines as attention priors and a dense block; needs STORE/<tag>/hitem.npy',
    )
    g.add_argument(
        '--cf-drop',
        default='0',
        help='training only: share of warm candidates read as cold (no free vector, no co-visitation '
        "of their own, no own audience; a twin may still lend its evidence), or 'auto': 1 - warm share of test rows / warm share "
        'of train rows, measured at start, so that train rows show as many warm candidates as test',
    )
    g.add_argument(
        '--cf-only',
        action='store_true',
        help="arm A2-cf: the first table's cosines REPLACE the content cosines in the "
        'attention priors and the retrieval',
    )
    g.add_argument(
        '--cf-count',
        action='store_true',
        help='also feed log(1 + count of the item in its corpus) (a popularity input)',
    )
    g.add_argument(
        '--cf-covis',
        default='',
        help='covis.pt (python -m cf.covis): exact co-visitation per causal corpus as a dense block '
        'and an attention-prior channel',
    )
    g.add_argument(
        '--cf-twins',
        default='',
        help='twins.pt (python -m cf.twins): a cold candidate borrows the free vector, co-visitation '
        'and audience of its near-duplicate warm twin of the same corpus',
    )
    g.add_argument(
        '--cf-audience',
        default='',
        help='audience.pt (python -m cf.audience): cos(audience profile of the candidate, user)',
    )
    g.add_argument(
        '--cf-period',
        action='store_true',
        help='transductive channel: co-visitation and audience also read the period slice of '
        'the row (train rows of corpus c: donor snapshots after its cut-off; val / test: snapshots of val + test, the earliest '
        'per user) - needs covis.pt / audience.pt built with their period slices',
    )
    g = ap.add_argument_group('continuation')
    g.add_argument(
        '--init-from',
        default='',
        help='fit: start from the weights of this member (final.pt); X2 parameters may be newly initialized',
    )
    g.add_argument(
        '--dump-x2-adj',
        action='store_true',
        help='score mode: also write the scores with the X2 inputs switched off '
        '(the evidence columns zeroed, the observation window kept; score - that = the counterfactual layer of the network, '
        'exactly 0 for a row with nothing to read)',
    )
    g.add_argument(
        '--dump-hold',
        action='store_true',
        help='score mode: write the scores of the hold-out train feeds (with --x2: under the '
        'Public-like and the Private-like horizon policy) and their keys, labels and horizons - the instrument of X2',
    )
    return ap


def _rng(spec: str) -> tuple[float, float]:
    lo, hi = spec.split(':')
    return float(lo), float(hi)


X2_ARGS = ('x2', 'x2_super_pool', 'x2_probe', 'x2_probe_eval', 'x2_rand_p', 'x2_val_source', 'x2_mult')
CF_ARGS = ('cf', 'cf_only', 'cf_count', 'cf_covis', 'cf_twins', 'cf_audience', 'cf_period')


class Log:
    def __init__(self, out: Path):
        self.f, self.t0 = out / 'log.txt', time.time()

    def __call__(self, *a):
        s = f'[{time.time() - self.t0:7.0f}s] ' + ' '.join(str(x) for x in a)
        print(s, flush=True)
        with open(self.f, 'a') as fh:
            fh.write(s + '\n')


def load_rand_p(assets: Path, tr) -> np.ndarray | None:
    """probability that a train feed was shown in random order (assets/rand_p.npz), aligned to the feeds of the split; None = no file"""
    rp = Path(assets) / 'rand_p.npz'
    if not rp.exists():
        return None
    z = np.load(rp)
    k = np.searchsorted(z['feed_id'], tr.feed_id).clip(0, len(z['feed_id']) - 1)
    return np.where(z['feed_id'][k] == tr.feed_id, np.nan_to_num(z['p'][k]), 0.0).astype(np.float32)


def hold_feeds(tr, p: np.ndarray, holdout: int) -> np.ndarray:
    """The hold-out of train: random-order feeds (p > 0.9, at least 50 candidates) that no member fits.  The choice depends only on the
    loaded feeds and on --holdout, so every member (and every tool) with the same stores has the same hold-out."""
    cand = np.flatnonzero((p > 0.9) & (tr.M_np >= 50))
    cand = cand[np.argsort(tr.feed_id[cand])]
    n_hold = min(int(round(holdout * tr.nf / 3_151_208)), len(cand) // 2)
    return (
        np.sort(np.random.default_rng(12345).choice(cand, n_hold, replace=False))
        if n_hold > 0
        else np.zeros(0, np.int64)
    )


class World:
    """Tables, splits, cluster statistics and per-feed side tables on the device."""

    def __init__(self, a, log, need=('train', 'val', 'test')):
        self.a, self.dev = a, torch.device(a.device)
        dev = self.dev
        assert not (getattr(a, 'host_data', False) and (a.pmi or a.full)), (
            '--host-data supports the exposure statistics only (no --pmi / --full)'
        )
        ddev = torch.device('cpu') if getattr(a, 'host_data', False) else dev
        assets = Path(a.assets)
        assets.mkdir(parents=True, exist_ok=True)
        self.use_stats = a.pmi or not a.no_expo or a.full
        tags = a.tags.split(',') if a.tags else D.train_tags()
        key = (f'{a.k1}x{a.k2}_w{a.window}' if a.pmi else 'expo') + f'_{len(tags)}'
        cache = assets / f'stats_{key}.pt'
        need = list(need)
        fcache = assets / f'stats_full_{len(tags)}.pt'
        if a.full and not fcache.exists() and 'train' not in need:
            need = ['train'] + list(need)
        if self.use_stats and not cache.exists() and 'train' not in need:
            need = ['train'] + need
        parts = [p for p in ('train', 'val', 'test') if p in need]
        self.tab = D.Tables(a.data, parts, ddev)
        log('item tables on', ddev, {p: self.tab.off[p] for p in parts}, 'rows', self.tab.n)
        self.split = {}
        for p in parts:
            rs = getattr(a, 'hist_restore', '') or ''
            self.split[p] = D.Split(
                a.store,
                tags if p == 'train' else [p],
                self.tab.off[p],
                ddev,
                with_hitem=a.full or bool(getattr(a, 'cf', '')) or bool(getattr(a, 'cf_covis', '')),
                restore=(rs, self.tab.off) if rs else None,
            )
            log(
                f'{p}: feeds {self.split[p].nf}, candidates {self.split[p].nc}, history events {self.split[p].nh}'
                + (f', restored history vectors {getattr(self.split[p], "n_restored", 0)}' if rs else '')
            )
        self.stats, self.iidx = None, {p: None for p in parts}
        if self.use_stats:
            if cache.exists():
                st = torch.load(cache, map_location='cpu', weights_only=False)
                codes = CL.assign_codes(self.tab, st['C1'].to(dev), st['C2'].to(dev)) if a.pmi else None
                self.stats = CL.ClusterStats(
                    st['K'], codes, st['pmi'].to(dev), st['uni'].to(dev), st['expo'].to(dev), st['items']
                )
                log('statistics: loaded', cache.name)
            else:
                C1 = C2 = codes = None
                if a.pmi:
                    C1, C2 = CL.fit_codebooks(
                        self.tab,
                        self.tab.off['train'],
                        self.tab.off['train'] + len(D.open_table(a.data, 'train')),
                        a.k1,
                        a.k2,
                    )
                    codes = CL.assign_codes(self.tab, C1, C2)
                self.stats = CL.ClusterStats.build(self.tab, self.split['train'], codes, a.k1 * a.k2, a.window, log=log)
                tmp = cache.with_suffix('.tmp')
                torch.save(
                    dict(
                        C1=None if C1 is None else C1.cpu(), C2=None if C2 is None else C2.cpu(), **self.stats.state()
                    ),
                    tmp,
                )
                os.replace(tmp, cache)
                log('statistics: built and saved', cache.name)
            if ddev != dev:
                st_ = self.stats
                st_.pmi, st_.uni, st_.expo = st_.pmi.to(dev), st_.uni.to(dev), st_.expo.to(dev)
            self.iidx = {p: self.stats.item_index(self.split[p]).to(dev) for p in parts}
        self.full, self.fidx = None, {p: None for p in parts}
        if a.full:
            from .fullstats import FullStats

            if fcache.exists():
                self.full = FullStats.load(torch.load(fcache, map_location='cpu', weights_only=False), dev)
                log('full statistics: loaded', fcache.name)
            else:
                other = [np.load(Path(a.store) / p / 'cand.npz')['item'] for p in ('val', 'test')]
                self.full = FullStats.build(self.split['train'], other, log=log)
                tmp = fcache.with_suffix('.tmp')
                torch.save(self.full.state(), tmp)
                os.replace(tmp, fcache)
                log('full statistics: built and saved', fcache.name)
            self.fidx = {p: self.full.index(self.split[p]) for p in parts}
        if 'train' in self.split:
            tr = self.split['train']
            self.day = torch.from_numpy(tr.day_np).to(dev)
            p = load_rand_p(assets, tr)
            if p is None:
                p = np.zeros(tr.nf, np.float32)
                log('WARNING: no rand_p.npz in assets - every train feed is treated as production order')
            p_raw = p.copy()
            self.p_raw_np = p_raw
            p[tr.M_np < min(50, a.pool_min_m)] = 0.0
            self.p_np, self.p = p, torch.from_numpy(p).to(dev)
            self.hold = hold_feeds(tr, p, a.holdout)
            keep = np.ones(tr.nf, bool)
            keep[self.hold] = False
            if a.fit_days:
                lo, hi = _rng(a.fit_days)
                keep &= (tr.day_np - D.DAY0 >= lo) & (tr.day_np - D.DAY0 <= hi)
            if a.user_fold:
                K, k, mode = a.user_fold.split(':')
                assert mode in ('in', 'out') and 0 <= int(k) < int(K)
                f = D.user_fold(tr.user_id, tr.feed_id, int(K))
                keep &= (f == int(k)) if mode == 'in' else (f != int(k))
            if a.fit_m:
                lo, hi = _rng(a.fit_m)
                keep &= (tr.M_np >= lo) & (tr.M_np <= hi)
            if a.fit_h:
                lo, hi = _rng(a.fit_h)
                keep &= (tr.H_np >= lo) & (tr.H_np <= hi)
            self.fit_feeds = np.flatnonzero(keep)
            self.pool = np.flatnonzero(keep & (p_raw > a.pool_p) & (tr.M_np >= a.pool_min_m))
            if a.only_pool:
                self.fit_feeds = self.pool
            assert len(self.fit_feeds), 'no train feed is left to fit'
            self.recent = (
                self.fit_feeds[tr.day_np[self.fit_feeds] > D.LAST_DAY - a.cool_recent]
                if a.cool_recent
                else np.zeros(0, np.int64)
            )
            self.fw = None
            if a.feed_w:
                z = np.load(a.feed_w)
                k = np.searchsorted(z['feed_id'], tr.feed_id).clip(0, len(z['feed_id']) - 1)
                fw = np.where(z['feed_id'][k] == tr.feed_id, z['w'][k], 1.0).astype(np.float64)
                assert np.isfinite(fw).all() and (fw >= 0).all(), 'feed weights must be finite and non-negative'
                clicks = np.add.reduceat(tr.c_tgt.cpu().numpy(), tr.c_off_np[:-1], dtype=np.int32)
                ff = self.fit_feeds[clicks[self.fit_feeds] > 0]
                assert len(ff) and fw[ff].mean() > 0, 'the feed weights leave no fitted feed with a click'
                fw = fw / fw[ff].mean()
                self.fw = torch.from_numpy(fw.astype(np.float32)).to(dev)
                log(
                    f'feed weights {a.feed_w}: matched {int((z["feed_id"][k] == tr.feed_id).sum())} of {tr.nf} feeds, '
                    f'effective share of the fitted feeds with a click {fw[ff].sum() ** 2 / (fw[ff] ** 2).sum() / len(ff):.3f}'
                )
            log(
                f'train feeds for fitting {len(self.fit_feeds)}, hold-out {len(self.hold)}, random-order pool {len(self.pool)}, mean p {p.mean():.4f}'
            )
        self.cf = []
        if getattr(a, 'cf', ''):
            from cf.tables import CFTables

            for path in a.cf.split(','):
                T = CFTables.from_state(torch.load(path, map_location='cpu', weights_only=False), dev)
                self.cf.append(T)
                nb = sum(
                    int(x.numel() * x.element_size())
                    for x in {id(v): v for v in (T.dU, T.dV, T.count, T.items)}.values()
                )
                log(
                    f'CF table {T.name} ({path}): {nb / 2**30:.2f} GiB on {dev}, {len(T.items)} vocabulary items, d {T.d}, min count {T.min_count}, warm per corpus '
                    + ' '.join(str(int((T.count[c] >= T.min_count).sum())) for c in range(1, 5))
                )
            assert len({T.d for T in self.cf}) == 1, 'CF tables must share the vector size'
            assert len({T.name for T in self.cf}) == len(self.cf), 'CF tables need distinct names'
        self.covis = None
        if getattr(a, 'cf_covis', ''):
            from cf.covis import Covis

            self.covis = Covis.from_state(torch.load(a.cf_covis, map_location='cpu', weights_only=False), dev)
            log(
                f'CF co-visitation ({a.cf_covis}): {len(self.covis.keys)} pairs (window {self.covis.window}, n >= {self.covis.min_n}), '
                f'{self.covis.nbytes() / 2**30:.2f} GiB on {dev}'
                + (
                    f', period slices {len(self.covis.period.keys)} pairs'
                    if self.covis.period is not None
                    else ', no period slices'
                )
            )
            assert not (getattr(a, 'cf_period', False) and self.covis.period is None), (
                '--cf-period needs covis.pt with period slices'
            )
        self.twins = self.audience = None
        if getattr(a, 'cf_twins', ''):
            from cf.twins import Twins

            self.twins = Twins.from_state(torch.load(a.cf_twins, map_location='cpu', weights_only=False), dev)
            log(
                f'CF twins ({a.cf_twins}): {len(self.twins.items)} candidate items, tau {self.twins.tau}, with a twin per corpus '
                + ' '.join(f'{float((self.twins.twin[c] > 0).float().mean()):.3f}' for c in range(4))
                + f', {self.twins.nbytes() / 2**30:.2f} GiB'
            )
        if getattr(a, 'cf_audience', ''):
            from cf.audience import Audience

            self.audience = Audience.from_state(torch.load(a.cf_audience, map_location='cpu', weights_only=False), dev)
            log(
                f'CF audience ({a.cf_audience}): {len(self.audience.items)} items, k {self.audience.P.shape[1]}, >= {self.audience.amin} users, '
                f'{self.audience.nbytes() / 2**30:.2f} GiB'
                + (', period slices' if self.audience.period is not None else '')
            )
            assert not (getattr(a, 'cf_period', False) and self.audience.period is None), (
                '--cf-period needs audience.pt with period slices'
            )
        self.cf_drop_p = 0.0
        if self.cf or self.covis is not None:
            self.cf_drop_p = (
                self.auto_drop(log)
                if str(getattr(a, 'cf_drop', '0')) == 'auto'
                else float(getattr(a, 'cf_drop', 0) or 0)
            )
        self.x2, self.x2_epoch, self.x2_hold_policy, self.x2_rand = {}, 0, 'natural', None
        if getattr(a, 'x2', False):
            sp_ = self.split
            if 'train' in sp_:
                self.x2['train'] = X2.Engine.build(
                    [sp_['train']],
                    device=dev,
                    train=True,
                    super_pool=a.x2_super_pool,
                    probe=a.x2_probe,
                    mult=_rng(getattr(a, 'x2_mult', '') or '0.6:1.6'),
                )
                self.x2_rand = self.p_raw_np > a.x2_rand_p
            bank = X2.horizon_bank(sp_['test'].ts, sp_['test'].user_id) if 'test' in sp_ else None
            if 'val' in sp_:
                src = [sp_['val']] + ([sp_['test']] if ('test' in sp_ and a.x2_val_source == 'val+test') else [])
                self.x2['val'] = X2.Engine.build(src, device=dev, train=False, probe=a.x2_probe_eval, bank=bank)
                if bank is None:
                    log(
                        'X2 WARNING: test is not loaded - val rows use their own part and the natural horizon (not the delivery policies)'
                    )
            if 'test' in sp_:
                self.x2['test'] = X2.Engine.build([sp_['test']], device=dev, train=False, probe=a.x2_probe_eval)
            for part, e in self.x2.items():
                log(
                    f'X2 {part}: {e.n} pool rows on {e.device}, probe {e.probe}, data days {int(e.cal.has.sum())}'
                    + (
                        f', super-pool {e.super_pool}, random-order query feeds {float(self.x2_rand.mean()):.4f}'
                        if part == 'train'
                        else ''
                    )
                    + (f', horizon bank { ({k: len(v) for k, v in e.bank.items()}) }' if e.bank else '')
                )

    def warm_share(self, part: str, feeds: np.ndarray, cid_of) -> float:
        """share of real candidate rows that are warm in the corpus their feed reads (first table, else co-visitation)"""
        sp, warm, tot = self.split[part], 0.0, 0.0
        for i in range(0, len(feeds), 512):
            f = feeds[i : i + 512]
            b = sp.gather(torch.from_numpy(f).to(sp.device))
            cid = cid_of(f).to(self.dev)
            ci, cm = b['citem'].to(self.dev), b['cm'].to(self.dev)
            if self.cf:
                w = self.cf[0].lookup(ci, cid)[1]
            else:
                w = (self.covis.item_count(ci, cid[:, None]) > 0) & (cid[:, None] > 0)
            m = cm & (cid[:, None] > 0)
            warm += float((w & m).sum())
            tot += float(m.sum())
        return warm / max(tot, 1.0)

    def auto_drop(self, log) -> float:
        """--cf-drop auto: train rows read corpora 1-7 days old, test rows corpus 4 at 7-10 days, so train rows see more warm
        candidates; hide 1 - share_test / share_train of them at random (seeded, measured on 20 000 fitted feeds and all test feeds)"""
        assert 'train' in self.split, '--cf-drop auto is a training switch'
        rng = np.random.default_rng(1234)
        tr_f = np.sort(rng.choice(self.fit_feeds, min(20_000, len(self.fit_feeds)), replace=False))
        g = torch.Generator().manual_seed(1234)
        cid_tr = lambda f: CL.corpus_of_day(
            torch.from_numpy(self.split['train'].day_np[f]), torch.rand(len(f), generator=g) < 0.5
        )
        cid_te = lambda f: torch.full((len(f),), CL.REGIME['fresh'], dtype=torch.long)
        s_tr = self.warm_share('train', tr_f, cid_tr)
        if 'test' in self.split:
            s_te = self.warm_share('test', np.arange(self.split['test'].nf), cid_te)
        else:
            ti = torch.from_numpy(np.load(Path(self.a.store) / 'test' / 'cand.npz')['item'].astype(np.int64)).to(
                self.dev
            )
            c4 = torch.full((1,), CL.REGIME['fresh'], dtype=torch.long, device=self.dev)
            warm = 0
            for i in range(0, len(ti), 1_000_000):
                x = ti[i : i + 1_000_000][None]
                w = self.cf[0].lookup(x, c4)[1] if self.cf else (self.covis.item_count(x, c4[:, None]) > 0)
                warm += int(w.sum())
            s_te = warm / max(len(ti), 1)
        p = float(np.clip(1.0 - s_te / max(s_tr, 1e-9), 0.0, 0.9))
        log(
            f'CF cold simulation (auto): warm share of candidate rows - train {s_tr:.4f} (rows with a corpus), test {s_te:.4f} -> drop {p:.3f}'
        )
        return p

    def prep(self, part: str, feeds: np.ndarray, regime: str = 'fresh', train_mode: bool = False):
        sp, a, dev = self.split[part], self.a, self.dev
        fi = torch.from_numpy(np.asarray(feeds, dtype=np.int64)).to(dev)
        B = len(fi)
        fs = fi.to(sp.device)
        hskip = None
        if a.no_hist:
            hskip = sp.H[fs]
        elif train_mode and a.hist_cut > 0:
            hskip = (torch.randint(1, 9, (B,), device=dev) * (torch.rand(B, device=dev) < a.hist_cut)).to(sp.device)
        b = sp.gather(fs, hskip)
        if sp.device != dev:
            b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
        if train_mode and a.cand_drop > 0:
            keep = (torch.rand(b['cm'].shape, device=dev) >= a.cand_drop) | (b['tgt'] > 0)
            keep = keep | ((keep & b['cm']).sum(1, keepdim=True) < 4)
            b = D.drop_candidates(b, keep)
        if part == 'train':
            coin = (torch.rand(B, device=dev) < 0.5) if train_mode else (fi % 2 == 0)
            cid = CL.corpus_of_day(self.day[fi], coin)
            if train_mode and a.age_aug:
                cid = CL.older_corpus(CL.corpus_of_day(self.day[fi], torch.ones_like(coin)), torch.rand(B, device=dev))
        else:
            cid = torch.full((B,), CL.REGIME[regime], dtype=torch.long, device=dev)
        cid_cf = cid
        if not self.use_stats:
            cid = torch.zeros_like(cid)
        drop = (torch.rand(b['cm'].shape, device=dev) < a.cold_sim) if (train_mode and a.cold_sim > 0) else None
        t = build_inputs(
            b, self.tab, self.stats, cid, self.iidx[part], a.pmi, not a.no_expo, self.full, self.fidx[part], drop
        )
        if self.cf or self.covis is not None:
            from cf.feats import cf_inputs, merge

            cdrop = (
                (torch.rand(b['cm'].shape, device=dev) < self.cf_drop_p)
                if (train_mode and self.cf_drop_p > 0)
                else None
            )
            tw = self.twins.lookup(b['citem'], cid_cf)[0] if self.twins is not None else None
            sid = None
            if getattr(a, 'cf_period', False):
                sid = cid_cf.clone() if part == 'train' else torch.full_like(cid_cf, 4)
            cfi = cf_inputs(b, t, self.cf, cid_cf, cdrop, a.cf_count, tw) if self.cf else None
            cvi = None
            if self.covis is not None:
                from cf.covis import covis_inputs

                cvi = covis_inputs(b, self.covis, cid_cf, tw, cdrop, sid)
            extra = []
            if self.audience is not None:
                from cf.audience import audience_inputs

                extra.append(audience_inputs(b, self.audience, cid_cf, tw, cdrop, sid))
            t = merge(t, cfi, a.cf_only, cvi, extra)
        if a.x2:
            eng, ro = self.x2[part], None
            if part == 'train':
                policy, ro = (
                    ('train' if train_mode else self.x2_hold_policy),
                    self.x2_rand[np.asarray(feeds, dtype=np.int64)],
                )
            elif part == 'val' and eng.bank:
                policy = {'fresh': 'test', 'k4': 'public', 'k7': 'private'}[regime]
            else:
                policy = 'natural'
            b['x2'] = eng.batch(sp, b, policy=policy, epoch=self.x2_epoch, random_order=ro, out_device=dev)
        return b, t


def make_model(a, w: World, log) -> Ranker:
    torch.manual_seed(a.seed)
    part = 'train' if 'train' in w.split else 'val'
    feeds = w.fit_feeds if part == 'train' else np.arange(w.split[part].nf)
    plan = D.epoch_plan(w.split[part].M_np, feeds, 0, a.max_feeds, a.budget)[:40]
    Xs = []
    for f in plan:
        b, t = w.prep(part, f, train_mode=False)
        Xs.append(t['X'][b['cm']])
    names = t['names']
    model = Ranker(
        len(names),
        a.width,
        a.heads,
        a.drop,
        retr=a.retr,
        x2_dim=X2.N_FEATURES if a.x2 else 0,
        cf_n=len(w.cf),
        cf_d=w.cf[0].d if w.cf else 0,
        cf_np=len(w.cf) + int(w.covis is not None),
    ).to(w.dev)
    X = torch.cat(Xs)
    model.set_norm(X, torch.ones(len(X), dtype=torch.bool, device=X.device))
    log(f'model: {n_params(model)} parameters, dense block {len(names)} columns, width {a.width}')
    return model


@torch.no_grad()
def evaluate(
    model: Ranker,
    w: World,
    part: str,
    feeds: np.ndarray,
    regime: str = 'fresh',
    dom: float | None = 1.0,
    amp: bool = False,
    head: str = 'click',
    x2_off: bool = False,
) -> np.ndarray:
    """click scores of the given feeds as a flat array over ALL candidate rows of the split (NaN where not scored).
    dom = None: the train domain mix (1 - p, p) - used when a member scores train rows for the teacher.
    head = "order": the production-order head instead of the click head."""
    sp = w.split[part]
    model.eval()
    out = torch.full((sp.nc,), float('nan'), device=w.dev)
    for f in D.epoch_plan(sp.M_np, np.asarray(feeds), 0, 1024, 65536):
        b, t = w.prep(part, f, regime, train_mode=False)
        if x2_off and 'x2' in b:
            b['x2'] = X2.switch_off(b['x2'])
        dom_p = w.p[b['fi']] if dom is None else torch.full((len(f),), dom, device=w.dev)
        s, o = model(b, t, dom_p, amp)
        out[b['ci'][b['cm']]] = (s if head == 'click' else o)[b['cm']]
    return out.cpu().numpy()


def read_ndcg(score: np.ndarray, sp: D.Split, feeds: np.ndarray) -> float:
    if not hasattr(sp, 'tgt_np'):
        sp.tgt_np = sp.c_tgt.cpu().numpy()
    tgt, off = sp.tgt_np, sp.c_off_np
    disc = 1.0 / np.log2(np.arange(2, int(sp.M_np.max()) + 2))
    tot = 0.0
    for i in feeds:
        y = tgt[off[i] : off[i + 1]].astype(np.float32)
        k = int(y.sum())
        tot += (
            (y[np.argsort(-score[off[i] : off[i + 1]], kind='stable')] * disc[: len(y)]).sum() / disc[:k].sum()
            if k
            else 1.0
        )
    return tot / max(len(feeds), 1)


def fit(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out)
    log('args', json.dumps(vars(a)))
    assert not (a.cold_sim > 0 and (a.full or a.no_expo)), (
        '--cold-sim hides the exposure count only: it needs it (no --no-expo) and cannot hide the --full statistics'
    )
    w = World(a, log, need=('train', 'val', 'test') if a.x2 else ('train', 'val'))
    dev, tr = w.dev, w.split['train']
    amp = dev.type == 'cuda'
    model = make_model(a, w, log)
    x2_mult = None
    if a.x2 and a.x2_lr_mult != 1.0:
        x2_mult = {id(p): a.x2_lr_mult for p in list(model.x2.parameters()) + list(model.x2_skip.parameters())}
    opts = make_optimisers(model, a.lr, muon=not a.no_muon, mult=x2_mult)
    if a.init_from and not (out / 'ckpt.pt').exists():
        st0 = torch.load(a.init_from, map_location=dev, weights_only=False)
        missing, unexpected = model.load_state_dict(st0['model'], strict=False)
        assert not unexpected and all(k.startswith(('x2.', 'x2_skip.')) for k in missing), (
            f'--init-from does not fit this model: missing {missing}, unexpected {unexpected}'
        )
        log(
            f'initialised from {a.init_from} (step {st0.get("picked_step", st0.get("step"))}); new parameters: {missing if missing else "none"}'
        )
    teacher = None
    if a.teacher:
        t_np = np.load(a.teacher)
        assert len(t_np) == tr.nc, f'teacher has {len(t_np)} rows, the loaded train stores have {tr.nc}'
        teacher = torch.from_numpy(t_np.astype(np.float16)).to(dev)
        log(f'teacher {a.teacher}: weight {a.kd}')
    ref = None
    if a.ncl > 0 or a.boost > 0:
        assert a.ref, '--ncl / --boost need --ref'
        assert not (a.ncl > 0 and a.boost > 0), '--ncl and --boost are two different uses of --ref: pick one'
        r_np = np.load(a.ref)
        assert len(r_np) == tr.nc, f'reference has {len(r_np)} rows, the loaded train stores have {tr.nc}'
        assert np.isfinite(r_np.astype(np.float16)).all(), 'the reference holds values that are not finite in float16'
        ref = torch.from_numpy(r_np.astype(np.float16)).to(dev)
        log(f'reference {a.ref}: ncl {a.ncl}, boost {a.boost} (own {a.boost_own})')

    def plan_of(seed: int) -> list:
        if a.chrono:
            return D.epoch_plan_chrono(tr.M_np, w.fit_feeds, tr.day_np, seed, a.max_feeds, a.budget)
        return D.epoch_plan(tr.M_np, w.fit_feeds, seed, a.max_feeds, a.budget)

    per_epoch = len(plan_of(0))
    total = int(round(a.epochs * per_epoch))
    cool_start = int(total * (1.0 - a.cool))
    step, ck, resumed_rng = 0, out / 'ckpt.pt', None
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st['model'])
        for o, s in zip(opts, st['opts']):
            o.load_state_dict(s)
        step = st['step']
        resumed_rng = st.get('rng')
        log(f'resumed from step {step}')
    val_feeds = np.flatnonzero(D.scored_mask(w.split['val'].user_id, w.split['val'].ts))
    hold_read = w.hold[:15000]
    pool_rng, pool_plan = np.random.default_rng(a.seed + 1), []
    rec_rng, rec_plan = np.random.default_rng(a.seed + 2), []
    if resumed_rng:
        pool_rng.bit_generator.state, rec_rng.bit_generator.state = resumed_rng['pool'], resumed_rng['rec']
    stop = min(total, a.max_steps) if a.max_steps else total
    log(f'steps: {per_epoch} per pass, {total} in all, cooldown from {cool_start}; start at {step}, stop at {stop}')
    t0, seen, acc = time.time(), 0, np.zeros(4)
    best = dict(hold=-1.0, step=0, state=None)
    last_hold = None
    if (out / 'best_hold.pt').exists():
        best = torch.load(out / 'best_hold.pt', map_location='cpu', weights_only=False)
    while step < stop:
        ep = step // per_epoch
        w.x2_epoch = ep
        plan = plan_of(a.seed * 1000 + ep)
        for feeds in plan[step - ep * per_epoch :]:
            if step >= stop:
                break
            lr, left = lr_at(step, total, a.lr, a.warm, a.cool)
            aux_w = a.aux if step < cool_start else a.aux_end + (a.aux - a.aux_end) * left
            if step >= cool_start and len(w.pool) and pool_rng.random() < a.cool_dose:
                if not pool_plan:
                    pool_plan = D.epoch_plan(tr.M_np, w.pool, int(pool_rng.integers(1 << 30)), a.max_feeds, a.budget)
                feeds = pool_plan.pop()
            elif step >= cool_start and len(w.recent) and rec_rng.random() < 0.5:
                if not rec_plan:
                    rec_plan = D.epoch_plan(tr.M_np, w.recent, int(rec_rng.integers(1 << 30)), a.max_feeds, a.budget)
                feeds = rec_plan.pop()
            model.train()
            b, t = w.prep('train', feeds, train_mode=True)
            p = w.p[b['fi']]
            score, order = model(b, t, p, amp)
            y, has = click_target(b['tgt'], b['cm'], None if teacher is None else teacher[b['ci']].float(), a.kd)
            r = None if ref is None else ref[b['ci']].float() * b['cm'].float()
            if a.boost > 0:
                per = listwise(score + a.boost * r, y, b['cm']) + a.boost_own * listwise(score, y, b['cm'])
            else:
                per = listwise(score, y, b['cm'])
            if a.lam_w > 0:
                per = (1.0 - a.lam_w) * per + a.lam_w * lambda_loss(score, b['tgt'], b['cm'])
            if w.fw is not None:
                per = per * w.fw[b['fi']]
            main = per.sum() / a.max_feeds
            corr = torch.zeros((), device=dev)
            if a.ncl > 0:
                c_f = feed_corr(score, r, b['cm']) * has
                corr = c_f.sum() / has.sum().clamp_min(1)
                main = main + a.ncl * ((c_f - a.ncl_floor).clamp_min(0) * has).sum() / a.max_feeds
            wo = 1.0 - p
            aux = (listwise(order, order_target(b['pos'], b['cm']), b['cm']) * wo).sum() / wo.sum().clamp_min(1e-6)
            loss = main + aux_w * aux
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                for g in o.param_groups:
                    g['lr'] = lr * g.get('mult', 1.0)
                o.step()
            step += 1
            seen += 1
            acc += np.array(
                [float(main.detach()) * a.max_feeds / len(feeds), float(aux.detach()), 1.0, float(corr.detach())]
            )
            if not math.isfinite(float(loss.detach())):
                raise RuntimeError(f'loss is not finite at step {step}')
            if step % 200 == 0:
                log(
                    f'step {step}/{total} lr {lr:.2e} click {acc[0] / acc[2]:.4f} order {acc[1] / acc[2]:.4f} aux_w {aux_w:.2f}'
                    + (f' corr_ref {acc[3] / acc[2]:.4f}' if a.ncl > 0 else '')
                    + f' | {seen / (time.time() - t0):.2f} steps/s'
                )
                acc[:] = 0
            if step % a.ckpt_every == 0 or step == stop:
                tmp = out / 'ckpt.tmp'
                torch.save(
                    dict(
                        model=model.state_dict(),
                        opts=[o.state_dict() for o in opts],
                        step=step,
                        args=vars(a),
                        rng=dict(pool=pool_rng.bit_generator.state, rec=rec_rng.bit_generator.state),
                    ),
                    tmp,
                )
                os.replace(tmp, ck)
            if step % a.eval_every == 0 or step == stop:
                sv = evaluate(model, w, 'val', val_feeds, 'fresh', amp=amp)
                msg = f'EVAL step {step}: val {read_ndcg(sv, w.split["val"], val_feeds):.5f}'
                if len(hold_read):
                    last_hold = read_ndcg(evaluate(model, w, 'train', hold_read, amp=amp), tr, hold_read)
                    msg += f' hold {last_hold:.5f}'
                    if last_hold > best['hold'] and step >= 0.1 * total:
                        best = dict(
                            hold=last_hold,
                            step=step,
                            state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        )
                        tmp = out / 'best_hold.tmp'
                        torch.save(best, tmp)
                        os.replace(tmp, out / 'best_hold.pt')
                log(msg)
                if a.x2:
                    log(
                        'X2 since the last read (train batches + hold-out):',
                        w.x2['train'].stats(),
                        '| val:',
                        w.x2['val'].stats(),
                    )
    if step >= stop:
        picked = step
        if best['state'] is not None and last_hold is not None and best['hold'] - last_hold > a.guard:
            log(
                f'GUARD: the last step reads {last_hold:.5f} on the hold-out, step {best["step"]} read {best["hold"]:.5f} - the member is the state of step {best["step"]}'
            )
            model.load_state_dict(best['state'])
            picked = best['step']
        torch.save(
            dict(model=model.state_dict(), step=step, picked_step=picked, complete=step >= total, args=vars(a)),
            out / 'final.pt',
        )
        if step >= total:
            (out / 'DONE').write_text(str(step))
        peak = f', peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB' if dev.type == 'cuda' else ''
        log(
            f'FINAL: final.pt written at step {step} of {total}'
            + ('' if step >= total else ' (stopped early by --max-steps)')
            + peak
        )


def load_member(a, w: World, log, path: Path) -> Ranker:
    st = torch.load(path, map_location=w.dev, weights_only=False)
    for k in ('width', 'heads', 'retr', 'drop') + X2_ARGS + CF_ARGS:
        setattr(a, k, st['args'].get(k, getattr(a, k)))
    model = make_model(a, w, log)
    model.load_state_dict(st['model'])
    return model


def run_args(a) -> None:
    """a scoring / fine-tune run reads the input switches of the member it loads"""
    st = torch.load(Path(a.out) / 'final.pt', map_location='cpu', weights_only=False)['args']
    for k in (
        (
            'pmi',
            'no_expo',
            'full',
            'no_hist',
            'k1',
            'k2',
            'window',
            'tags',
            'max_feeds',
            'budget',
            'holdout',
            'hist_restore',
        )
        + X2_ARGS
        + CF_ARGS
    ):
        setattr(a, k, st.get(k, getattr(a, k, False)))


def save_rows(out: Path, name: str, part: str, sp: D.Split, score: np.ndarray) -> None:
    """scores of every candidate row of a split, in store order; the row keys (feed_id, item_id) are written once next to the run folders"""
    rows = out.parent / f'rows_{part}.npz'
    if not rows.exists():
        tmp = out.parent / f'rows_{part}.tmp.npz'
        np.savez(tmp, feed_id=np.repeat(sp.feed_id, sp.M_np), item_id=sp.item)
        os.replace(tmp, rows)
    assert np.isfinite(score).all(), f'{name}: non-finite scores'
    np.save(out / f'{name}.npy', score.astype(np.float32))


def score(a):
    out = Path(a.out)
    log = Log(out)
    run_args(a)
    need = ['val'] + ([] if a.no_test else ['test']) + (['train'] if a.dump_train or a.holdout else [])
    assert not (a.x2 and a.no_test), (
        'a member with --x2 needs the test split (pool of val rows and the horizon policies)'
    )
    w = World(a, log, need=need)
    amp = w.dev.type == 'cuda'
    model = load_member(a, w, log, out / 'final.pt')
    va = w.split['val']
    vf = np.flatnonzero(D.scored_mask(va.user_id, va.ts))
    res = {}
    for r in a.regimes.split(','):
        s = evaluate(model, w, 'val', np.arange(va.nf), r, amp=amp)
        save_rows(out, f'val_{r}', 'val', va, s)
        res[f'val_{r}'] = read_ndcg(s, va, vf)
        if a.dump_x2_adj and a.x2:
            save_rows(
                out, f'val_{r}_x2off', 'val', va, evaluate(model, w, 'val', np.arange(va.nf), r, amp=amp, x2_off=True)
            )
    if a.dump_order:
        save_rows(
            out,
            'oval_fresh',
            'val',
            va,
            evaluate(model, w, 'val', np.arange(va.nf), 'fresh', dom=0.0, amp=False, head='order'),
        )
    if 'test' in w.split:
        te = w.split['test']
        save_rows(out, 'test', 'test', te, evaluate(model, w, 'test', np.arange(te.nf), 'fresh', amp=amp))
        if a.dump_x2_adj and a.x2:
            save_rows(
                out,
                'test_x2off',
                'test',
                te,
                evaluate(model, w, 'test', np.arange(te.nf), 'fresh', amp=amp, x2_off=True),
            )
        if a.dump_order:
            save_rows(
                out,
                'otest',
                'test',
                te,
                evaluate(model, w, 'test', np.arange(te.nf), 'fresh', dom=0.0, amp=False, head='order'),
            )
    if 'train' in w.split:
        tr = w.split['train']
        if len(w.hold):
            res['hold'] = read_ndcg(evaluate(model, w, 'train', w.hold, amp=amp), tr, w.hold)
            if a.dump_hold:
                res.update(dump_hold(a, w, model, out, amp, log))
        if a.dump_train:
            s = evaluate(model, w, 'train', np.arange(tr.nf), dom=None, amp=amp)
            assert np.isfinite(s).all()
            np.save(out / 'train_scores.npy', s.astype(np.float16))
    (out / 'scores.json').write_text(json.dumps(res, indent=1))
    log('SCORES', json.dumps(res))


def dump_hold(a, w: World, model: Ranker, out: Path, amp: bool, log) -> dict:
    """The instrument of X2: scores of the hold-out train feeds (random order, never fitted by any member with the same --holdout).
    hold_rows.npz: keys and labels of their candidate rows + per feed: time, room to the island's edges (seconds, at most 96 h) and
    the future horizon each policy asks for (a feed with room_future >= hor_<policy> reads the exact geometry of a test feed).
    A member with --x2 is read under the Public-like and the Private-like horizon policy (hold_public.npy, hold_private.npy; the pool
    draw is fixed, so all members read the same pool) and, under the SAME policy, with the evidence switched off (hold_x2off_<policy>.npy:
    the observation-window columns stay those of the policy, so score - off is exactly the contribution of the evidence) plus the
    flags of rows with a later appearance (hold_cov_<policy>.npy) and with any evidence (hold_ev_<policy>.npy); a member without X2 gives
    hold_natural.npy."""
    tr, hold, res = w.split['train'], w.hold, {}
    rows = tr.rows_of(hold)
    cal = X2.Calendar(tr.ts)
    lo, hi = cal.island(tr.ts[hold])
    np.savez(
        out / 'hold_rows.npz',
        feed_id=np.repeat(tr.feed_id[hold], tr.M_np[hold]),
        item_id=tr.item[rows],
        target=tr.c_tgt[torch.from_numpy(rows).to(tr.c_tgt.device)].cpu().numpy().astype(np.int8),
        feed=tr.feed_id[hold],
        ts=tr.ts[hold],
        M=tr.M_np[hold],
        user_id=tr.user_id[hold],
        room_future=np.clip(hi - tr.ts[hold], 0, X2.H96),
        room_past=np.clip(tr.ts[hold] - lo, 0, X2.H96),
        hor_public=X2.policy_horizon(tr.feed_id[hold], 'public'),
        hor_private=X2.policy_horizon(tr.feed_id[hold], 'private'),
    )
    for pol in ('public', 'private') if a.x2 else ('natural',):
        w.x2_hold_policy = pol
        if a.x2:
            w.x2['train'].stats()
        s = evaluate(model, w, 'train', hold, amp=amp)
        np.save(out / f'hold_{pol}.npy', s[rows].astype(np.float32))
        res[f'hold_{pol}'] = read_ndcg(s, tr, hold)
        if a.x2:
            log(f'hold-out under the {pol} policy: {w.x2["train"].stats()}')
            cov, ev = [], []
            for i in range(0, len(hold), 256):
                f = hold[i : i + 256]
                bb = tr.gather(torch.from_numpy(f).to(tr.device))
                x = w.x2['train'].batch(tr, bb, policy=pol, random_order=w.x2_rand[f])[bb['cm'].to(w.dev)]
                cov.append(x[:, X2.FI['x2_covered']].cpu().numpy().astype(np.uint8))
                ev.append((x[:, X2.N_OBS :] != 0).any(1).cpu().numpy().astype(np.uint8))
            np.save(out / f'hold_cov_{pol}.npy', np.concatenate(cov))
            np.save(out / f'hold_ev_{pol}.npy', np.concatenate(ev))
            w.x2['train'].stats()
            s = evaluate(model, w, 'train', hold, amp=amp, x2_off=True)
            np.save(out / f'hold_x2off_{pol}.npy', s[rows].astype(np.float32))
            res[f'hold_x2off_{pol}'] = read_ndcg(s, tr, hold)
    w.x2_hold_policy = 'natural'
    return res


def teacher(a):
    members = [m for m in a.members.split(',') if m]
    if a.oof:
        return teacher_oof(a, members)
    acc = None
    for m in members:
        s = np.load(Path(m) / 'train_scores.npy').astype(np.float64)
        acc = s if acc is None else acc + s
    np.save(a.out, (acc / len(members)).astype(np.float16))
    print(f'teacher: mean of {len(members)} members, {len(acc)} rows -> {a.out}')


def teacher_oof(a, members: list[str]) -> None:
    """Out-of-fold reference for the train rows: member i is the run of user fold i (--user-fold K:i:in or K:i:out).
    out: the row of a user of fold f takes member f (the one that left f out).   in: it takes the mean of the members of the OTHER folds.
    The fold of every run is checked against its saved arguments."""
    K, mode = a.oof.split(':')
    K = int(K)
    assert mode in ('in', 'out') and K >= 2 and len(members) == K, (
        '--oof K:mode needs K >= 2 and exactly K members, in fold order'
    )
    for i, m in enumerate(members):
        ma = torch.load(Path(m) / 'final.pt', map_location='cpu', weights_only=False)['args']
        uf = ma.get('user_fold', '')
        assert uf == f'{K}:{i}:{mode}', f"member {m} was fitted with --user-fold '{uf}', expected '{K}:{i}:{mode}'"
        assert not ma.get('teacher') and not ma.get('ref'), (
            f'member {m} learned from a teacher / reference file: its scores are not out of fold'
        )
    tags = a.tags.split(',') if a.tags else D.train_tags()
    uid, fid, M = [], [], []
    for t in tags:
        with np.load(Path(a.store) / t / 'feeds.npz') as f:
            uid.append(f['user_id'].astype(np.int64))
            fid.append(f['feed_id'].astype(np.int64))
            M.append(np.diff(f['c_off']))
    fold = np.repeat(D.user_fold(np.concatenate(uid), np.concatenate(fid), K), np.concatenate(M))
    out = np.zeros(len(fold), np.float64)
    for i, m in enumerate(members):
        s = np.load(Path(m) / 'train_scores.npy')
        assert len(s) == len(fold), f'{m}: {len(s)} train scores, the stores have {len(fold)} rows'
        if mode == 'out':
            out[fold == i] = s[fold == i]
        else:
            sel = fold != i
            out[sel] += s[sel].astype(np.float64) / (K - 1)
    assert np.isfinite(out).all()
    np.save(a.out, out.astype(np.float16))
    print(f'teacher (out of fold, {K} folds, mode {mode}): {len(out)} rows -> {a.out}')


def ft(a):
    """Out-of-fold fine-tune on val: folds hold whole users (each anonymous feed is its own group); several seeds per fold; clicks only;
    all weights, AdamW, warm-up then cosine to zero, exponential average of the weights from the middle of the first pass."""
    out = Path(a.out)
    log = Log(out)
    run_args(a)
    w = World(a, log, need=['val'] + ([] if a.no_test else ['test']))
    amp = w.dev.type == 'cuda'
    base = load_member(a, w, log, out / 'final.pt')
    va = w.split['val']
    rng = np.random.default_rng(777)
    grp = np.where(va.user_id == 0, -1 - np.arange(va.nf), va.user_id)
    ug = np.unique(grp)
    fold = dict(zip(ug.tolist(), rng.integers(0, a.folds, len(ug)).tolist()))
    fold = np.array([fold[g] for g in grp.tolist()])
    has_click = np.add.reduceat(va.c_tgt.cpu().numpy().astype(np.int64), va.c_off_np[:-1]) > 0
    vf = np.flatnonzero(D.scored_mask(va.user_id, va.ts))
    res = {}
    for r in a.regimes.split(','):
        oof = np.zeros(va.nc, np.float64)
        test_sum, n_models = None, 0
        for k in range(a.folds):
            tr_feeds, ho_feeds = np.flatnonzero((fold != k) & has_click), np.flatnonzero(fold == k)
            for s in range(a.ft_seeds):
                torch.manual_seed(1000 * k + s)
                model = copy.deepcopy(base)
                ema = copy.deepcopy(base)
                opt = torch.optim.AdamW(model.parameters(), lr=a.ft_lr, weight_decay=0.02)
                per = len(D.epoch_plan(va.M_np, tr_feeds, 0, 128, 8192))
                total, step = int(a.ft_epochs * per), 0
                while step < total:
                    for feeds in D.epoch_plan(va.M_np, tr_feeds, 1000 * k + s + 17 * (step // per), 128, 8192):
                        if step >= total:
                            break
                        lr = (
                            a.ft_lr * (step + 1) / 30
                            if step < 30
                            else a.ft_lr * 0.5 * (1 + math.cos(math.pi * (step - 30) / max(1, total - 30)))
                        )
                        for g in opt.param_groups:
                            g['lr'] = lr
                        model.train()
                        b, t = w.prep('val', feeds, r)
                        sc, _ = model(b, t, torch.ones(len(feeds), device=w.dev), amp)
                        y, has = click_target(b['tgt'], b['cm'], None, 0.0)
                        loss = listwise(sc, y, b['cm']).sum() / has.sum().clamp_min(1)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        step += 1
                        with torch.no_grad():
                            d = 0.99 if step > per // 2 else 0.0
                            for pe, pm in zip(ema.parameters(), model.parameters()):
                                pe.mul_(d).add_(pm.detach(), alpha=1.0 - d)
                sv = evaluate(ema, w, 'val', ho_feeds, r, amp=amp)
                rows = va.rows_of(ho_feeds)
                oof[rows] += sv[rows] / a.ft_seeds
                if r == 'fresh' and 'test' in w.split:
                    st = evaluate(ema, w, 'test', np.arange(w.split['test'].nf), 'fresh', amp=amp).astype(np.float64)
                    test_sum = st if test_sum is None else test_sum + st
                    n_models += 1
            log(f'ft {r}: fold {k} done')
        save_rows(out, f'ft_val_{r}', 'val', va, oof)
        res[f'ft_val_{r}'] = read_ndcg(oof, va, vf)
        if test_sum is not None:
            save_rows(out, 'ft_test', 'test', w.split['test'], test_sum / n_models)
        log(f'ft {r}: out-of-fold val {res[f"ft_val_{r}"]:.5f}')
    (out / 'ft_scores.json').write_text(json.dumps(res, indent=1))


def main():
    a = args_parser().parse_args()
    {'fit': fit, 'score': score, 'teacher': teacher, 'ft': ft}[a.mode](a)


if __name__ == '__main__':
    main()
