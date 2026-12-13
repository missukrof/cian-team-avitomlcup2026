from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time

import numpy as np
import polars as pl
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.infer import autocast, frame, ordered_map, pick_device, write_submission
from avito_ranker_v2.model import Store, kd_loss, production_order_loss, store_kwargs, to_device
from avito_ranker_v7.train import (
    MAX_SKIPS,
    ema_update,
    evaluate,
    guarded_step,
    lr_at,
    plan_batches,
    safe_listwise,
    score_store,
)

from .agepop import META as AGE_META
from .crosspop import half
from .domain import cool_plan, hold_metrics, load_hold, plan_view, reference_lengths
from .gen import gen_rows_den
from .e4 import (
    E4,
    E4Store,
    augment,
    click_vs_negatives,
    order_loss,
    order_loss_den,
    within_category_den,
    within_category_loss,
)
from .crosspop import COUNTS
from .e5 import GATES, Contour, FusionRanker
from .e7 import GroupDRO, click_per_feed, ndcg_lambda_den, ndcg_lambda_loss, regime_groups
from .joint import JointRanker
from .losses import pairwise_order_loss
from .model import SFR
from .ncl import DuoRanker, anchor_hard_loss, ncl_divergence
from .s10 import privileged_kd


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', action='append', help='train store tag of avito-ranker-v2 (repeat)')
    ap.add_argument('--predict_e4', metavar='TAG', help='export members from a saved E4 checkpoint')
    ap.add_argument(
        '--init_e4', metavar='PATH', help='initialize E4 from matching model weights with a fresh optimizer'
    )
    ap.add_argument('--tag', default='pilot')
    ap.add_argument(
        '--arch',
        choices=['sfr', 'e4', 'jx', 'e5'],
        default='sfr',
        help='jx = statistics-free joint ranker with typed relational attention (joint.py, I441); '
        'e5 = E4 + JX contours in one network with a per-candidate maturity gate (e5.py, I472)',
    )
    ap.add_argument(
        '--e5_gate', choices=list(GATES), default='maturity', help='E5: per-candidate gate or one learned scalar'
    )
    ap.add_argument(
        '--e5_deep', type=float, default=1.0, help="E5: weight of each contour's own click loss (deep supervision)"
    )
    ap.add_argument('--e5_gate_hidden', type=int, default=32)
    ap.add_argument(
        '--feature_mixer',
        type=int,
        default=0,
        help='E4 / JX / E5 (I473): RankMixer-style candidate feature tower with this many feature tokens (0 = MLP)',
    )
    ap.add_argument(
        '--jx_layers', type=int, default=4, help='E5: depth of the content (JX) contour; --layers = E4 encoder depth'
    )
    ap.add_argument(
        '--relation_form',
        choices=['typed', 'shared'],
        default='typed',
        help='JX: relation-to-head mixing per token-type pair (typed) or one for all pairs (shared)',
    )
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--d', type=int, default=256)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--lmax', type=int, default=128, help='newest history events in the sequence')
    ap.add_argument(
        '--metrics', type=int, default=0, help='learned metrics 128x128 (identity at start); 0 = raw cosine only'
    )
    ap.add_argument('--nearest', type=int, default=0, help='k nearest history events in a separate attention; 0 = off')
    ap.add_argument('--no_cos_bias', action='store_true', help='no raw-cosine bias on the attention logits')
    ap.add_argument('--metric_bias', action='store_true', help='+ cosine in learned metric 0 on the attention logits')
    ap.add_argument('--budget', type=int, default=22000, help='tokens per batch: feeds x (1 + Lmax + Mmax)')
    ap.add_argument('--max_b', type=int, default=256, help='feeds per batch at most')
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--cycles', type=int, default=3)
    ap.add_argument('--peak_decay', type=float, default=0.7)
    ap.add_argument(
        '--cycle_len', type=float, default=1.0, help='share of the train feeds in a cycle (smoke / pilot runs)'
    )
    ap.add_argument('--warmup', type=int, default=2000)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--aux', type=float, default=0.5, help='weight of the production-order loss (0 = no second head)')
    ap.add_argument('--aux_form', default='pl', choices=['pl', 'pair', 'listsm'])
    ap.add_argument('--aux_tau', type=float, default=10.0)
    ap.add_argument(
        '--aux_prefix', action='store_true', help='listwise order supervision only before the last positive'
    )
    ap.add_argument(
        '--click_form',
        choices=['listwise', 'vs_negatives'],
        default='listwise',
        help='click objective; vs_negatives normalizes each positive against negatives only',
    )
    ap.add_argument('--decoder_layers', type=int, default=2, help='E4 decoder depth; --layers sets encoder depth')
    ap.add_argument(
        '--slate_geometry', action='store_true', help='E4 candidate peer similarities and relative statistics'
    )
    ap.add_argument('--item_mlp', action='store_true', help='E4 nonlinear content projection')
    ap.add_argument('--cross_relations', action='store_true', help='E4 per-head bias from candidate/history relations')
    ap.add_argument('--separate_order_head', action='store_true', help='E4 independent MLP for the order task')
    ap.add_argument('--metric_dim', type=int, default=0, help='E4 independent low-rank cosine projections; 0 = square')
    ap.add_argument('--numeric_encoding', action='store_true', help='E4 harmonic features for f1–f5')
    ap.add_argument('--time_context', action='store_true', help='E4 cyclic local time context in the user token')
    ap.add_argument('--calibrated', action='store_true', help='E4 calibrated token inputs and per-metric slate context')
    ap.add_argument(
        '--category_loss', type=float, default=0.0, help='E4 weight for conditional click CE within categories'
    )
    ap.add_argument('--stats', action='store_true', help='E4 causal v2 item statistics')
    ap.add_argument('--crosspop', action='store_true', help='E4 user-cross-fitted train-only popularity cache')
    ap.add_argument(
        '--offset', default=None, help='RES-0 (I478): E4 learns a residual over offset_<name>.npy of every store'
    )
    ap.add_argument(
        '--future', action='store_true', help='E4-F (I475 H1): future-model block future.npy of avito_ranker_v8.future'
    )
    ap.add_argument(
        '--hyper',
        type=int,
        default=0,
        help='G1 (I513): rank of the personal hypernetwork gains of the E4 head; 0 = off',
    )
    ap.add_argument(
        '--intents', type=int, default=0, help='E7 module I (I514): mixture of K softmaxes over the feed; 0 = off'
    )
    ap.add_argument(
        '--refine_k', type=int, default=0, help='E7-v2 module T (I516): in-network re-ranker of the top K; 0 = off'
    )
    ap.add_argument('--refine_layers', type=int, default=2, help='E7-v2 module T: self-attention layers over the top K')
    ap.add_argument(
        '--ens_heads',
        type=int,
        default=0,
        help='E7-v2 module M (I516): members of the masked in-model ensemble; 0 = off',
    )
    ap.add_argument(
        '--ens_keep', type=float, default=0.75, help='E7-v2 module M: share of hidden units each member keeps'
    )
    ap.add_argument(
        '--ens_member_loss',
        type=float,
        default=1.0,
        help="E7-v2 module M: weight of the mean of the members' click losses",
    )
    ap.add_argument(
        '--dro',
        type=float,
        default=0.0,
        help='E7 module D (I514): share alpha of group-DRO feed weights over regimes; 0 = off',
    )
    ap.add_argument(
        '--dro_tau', type=float, default=1.0, help='E7 module D: softmax temperature over normalised regime losses'
    )
    ap.add_argument(
        '--ndcg_loss',
        type=float,
        default=0.0,
        help='E7 module O (I514): weight of the NDCG-weighted pairwise term; 0 = off',
    )
    ap.add_argument(
        '--sibling',
        action='store_true',
        help='S9 (I530): inputs relative to same-category candidates (needs --group_tokens)',
    )
    ap.add_argument(
        '--group_tokens',
        type=int,
        default=0,
        help='S9: width of the semantic feature tokens (content / stats / relations / '
        'siblings) replacing the feature MLP; 0 = off',
    )
    ap.add_argument(
        '--hier_slate',
        action='store_true',
        help='S9: same-category attention + category-token attention after each decoder block',
    )
    ap.add_argument(
        '--hyper_blocks',
        type=int,
        default=0,
        help='S9: rank of personal gains on the FFN of every decoder block; 0 = off',
    )
    ap.add_argument(
        '--cat_head',
        action='store_true',
        help='S9: factorised score = item + per-category logit (user, category tokens)',
    )
    ap.add_argument(
        '--content_hyper',
        type=int,
        default=0,
        help='S10 (I531): rank of G1 gains in the E5 content contour head; 0 = off',
    )
    ap.add_argument(
        '--pi_kd',
        type=float,
        default=0.0,
        help='S10: weight of KL(fused score detached || content score) per feed; 0 = off',
    )
    ap.add_argument(
        '--complement',
        type=float,
        default=0.0,
        help='E9 (I554): weight of the click loss of stopgrad(collab score) + content score - the content contour learns what the '
        'statistics contour gets wrong; 0 = off',
    )
    ap.add_argument(
        '--content_deep',
        type=float,
        default=None,
        help="E9: weight of the content contour's own click loss (default: --e5_deep, the old arithmetic)",
    )
    ap.add_argument(
        '--accum',
        type=int,
        default=1,
        help='SF-398 (I564): split every planned batch into N row chunks (feeds), sum their gradients weighted by the '
        'feed share, one optimizer step - same batch plan and update, peak memory / N; 1 = the old path bit for bit',
    )
    ap.add_argument('--jx_d', type=int, default=0, help='SF-398: width of the E5 content contour (0 = --d)')
    ap.add_argument('--jx_heads', type=int, default=0, help='SF-398: heads of the E5 content contour (0 = --heads)')
    ap.add_argument(
        '--gen_head',
        choices=['diff', 'nce'],
        default=None,
        help='E10-GEN (I614, head of I515): training-only generative head on the user token of the (collaborative) history '
        'encoder (gen.py): diff = denoising of u5, nce = batch InfoNCE; None = off',
    )
    ap.add_argument(
        '--gen_w', type=float, default=0.02, help='E10-GEN: weight of the generative x0 MSE term (diff only)'
    )
    ap.add_argument(
        '--gen_disc', type=float, default=0.1, help='E10-GEN: weight of the discriminative term of the generative head'
    )
    ap.add_argument(
        '--content_sibling',
        action='store_true',
        help='SF-398: S9 sibling inputs from f1-f5 + content in the E5 content contour',
    )
    ap.add_argument(
        '--content_intents',
        type=int,
        default=0,
        help='SF-398: mixture of K softmaxes in the E5 content contour; 0 = off',
    )
    ap.add_argument('--stats_drop', type=float, default=0.0)
    ap.add_argument(
        '--pop_age',
        type=int,
        nargs='*',
        default=None,
        help='E4-AGE (I463): causal POP6 caches of agepop.py at these ages for train feeds (e.g. 2 4 6 8 10), the age as '
        'an input; val / test read the k0 cut and the export adds val_k4 / val_k7 for the judge JP-0',
    )
    ap.add_argument('--cdrop', type=float, default=0.0, help='E4 upper bound on training negative-candidate dropout')
    ap.add_argument('--score_budget', type=int, default=None, help='tokens per eval batch (E4: 16000; SFR: 48000)')
    ap.add_argument(
        '--official_eval', action='store_true', help='evaluate FP32 scores with full NDCG and pessimistic ties'
    )
    ap.add_argument(
        '--bf16_seeded_eval',
        action='store_true',
        help='also score EMA with BF16, seeded random ties and zero for clickless feeds',
    )
    ap.add_argument(
        '--aged_scores', action='store_true', help='export +2/+5 day val predictions for E4 with statistics'
    )
    ap.add_argument(
        '--aux_depth',
        type=int,
        default=0,
        help="slots used by the order loss; 0 = the form's default (pl 30, pair 300)",
    )
    ap.add_argument('--pos_dropout', type=float, default=0.3)
    ap.add_argument('--continuous_lr', action='store_true', help='one warm-up and cosine across all cycles')
    ap.add_argument(
        '--teacher',
        default=None,
        help='distil from teacher_<name>.npy of the v2 train stores (17 Nov, I431); None = off',
    )
    ap.add_argument(
        '--kd',
        type=float,
        default=0.0,
        help='weight w: loss = (1 - w) * click CE + w * T^2 KL(teacher || softmax(s0 / T))',
    )
    ap.add_argument('--kd_temp', type=float, default=1.0)
    ap.add_argument(
        '--kd_mix',
        action='store_true',
        help='I568 ensemble teacher: loss = (every other term) + kd * (KL(teacher || fused) - fused click CE), i.e. the share kd '
        'of the fused click loss moves to the teacher and deep supervision / members / order / complement are KEPT '
        '(the old --kd form replaces the whole loss)',
    )
    ap.add_argument(
        '--boost',
        type=float,
        default=0.0,
        help='I585 дополнитель: the click loss of (own score + boost * teacher log-probability) is added, i.e. the net learns '
        "the correction to the ensemble teacher (--teacher NAME); the exported score is the net's own score; 0 = off",
    )
    ap.add_argument(
        '--boost_own',
        type=float,
        default=0.5,
        help="I585: weight of the net's own click loss next to the boosted one (the own score stays a ranker, as E9 content_deep)",
    )
    ap.add_argument(
        '--kd_deep',
        type=float,
        default=0.0,
        help='I568, --arch e5 with --kd_mix: + w * (KL(teacher || collab contour) + KL(teacher || content contour))',
    )
    ap.add_argument(
        '--anchor',
        default=None,
        help='Анти-якорь (I570): anchor_<name>.npy of every train store = out-of-fold score of a frozen E4 per row (anchor.py)',
    )
    ap.add_argument(
        '--duo',
        action='store_true',
        help='Дуэт (I561 / I570): two towers of --arch e4 / e5 with different starts, no shared weights; output = z-mean',
    )
    ap.add_argument(
        '--ncl',
        type=float,
        default=0.0,
        help='I570: lambda of the negative-correlation term, loss - lambda * var_negatives(z(score) - z(reference)); the '
        'reference is the anchor (--anchor) or the other tower (--duo); 0 = the term is only logged',
    )
    ap.add_argument(
        '--ncl_topk', type=int, default=0, help="I570: count only the reference's top-k negatives (0 = all negatives)"
    )
    ap.add_argument(
        '--anchor_hard',
        type=float,
        default=0.0,
        help='I578 (needs --anchor): + w * click CE against only the negatives the anchor put at or above its best click '
        '(ncl.anchor_hard_loss); 0 = off',
    )
    ap.add_argument(
        '--order_weights',
        default=None,
        help='I568: per-feed weight of the production-order loss from order_w_<name>.npy of every train store '
        '(random_order_detector.py: 1 - P(random order)); None = all feeds weight 1 (the old arithmetic)',
    )
    ap.add_argument(
        '--domain',
        default=None,
        help='E11 (I616, domain.py): dom_<name>.npy of every train store = P(the feed is test-domain) as a zero-initialised '
        'input of both contours and of the E5 gate; val / test read --domain_eval; None = off',
    )
    ap.add_argument(
        '--domain_eval', type=float, default=1.0, help='E11: the domain input of val / test / hold-out feeds'
    )
    ap.add_argument(
        '--predict_dom',
        type=float,
        default=None,
        help='E11, with --predict_e4: export the members read at this domain input instead of the trained one, under the '
        'tag <tag>_d<100 x value> (mechanism check: does the network use the label?); the standard files are untouched',
    )
    ap.add_argument(
        '--mass_flags',
        action='store_true',
        help='E11: floor / ceiling / «no data» flags of f1-f5 as a zero-initialised input',
    )
    ap.add_argument(
        '--dom_cdrop',
        action='store_true',
        help='E11 (needs --domain, --cdrop): negative dropout of a feed x (1 - its dom) - test-domain feeds keep full lists',
    )
    ap.add_argument(
        '--holdout',
        default=None,
        help='E11: hold_<name>.npy of every train store = feeds never trained on (random-order feeds: a judge without val '
        'labels); scored at the end of every cycle and exported as <arch>_<tag>_hold.parquet',
    )
    ap.add_argument(
        '--cool', type=float, default=0.0, help='E11: share of the last steps that form the cool-down; 0 = off'
    )
    ap.add_argument(
        '--cool_aux', type=float, default=0.2, help='E11: multiplier of the order-loss weight inside the cool-down'
    )
    ap.add_argument(
        '--cool_dose',
        type=float,
        default=0.02,
        help='E11 (needs --domain): share of the cool-down batches replaced by batches of test-domain feeds only',
    )
    ap.add_argument(
        '--cool_min', type=float, default=0.5, help='E11: a feed is test-domain for the dose when its dom >= this'
    )
    ap.add_argument(
        '--xhist',
        default=None,
        help="E11: xhist_<name>.npz of every store = history events recovered from the user's earlier train feeds (xhist.py), "
        'appended to the history of both contours; None = off',
    )
    ap.add_argument('--xlen', type=int, default=128, help='E11: recovered events per feed at most')
    ap.add_argument(
        '--xcand',
        default=None,
        help='E11: xcand_<name>.npy of every store = extra per-candidate columns, a zero-initialised input of the '
        'collaborative contour only; None = off',
    )
    ap.add_argument('--eval_every', type=int, default=10000)
    ap.add_argument('--ckpt_every', type=int, default=2000)
    ap.add_argument(
        '--gate', type=float, default=0.0, help='stop after cycle 1 if the EMA mean of the val days is below this'
    )
    ap.add_argument('--max_feeds', type=int, default=0)
    ap.add_argument('--max_steps', type=int, default=0)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--amp', default='off', choices=['off', 'bf16'])
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--proc_workers', action='store_true')
    ap.add_argument('--score_test', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument(
        '--stop_at', type=int, default=0, help='exit right after the checkpoint at this step (tests of --resume)'
    )
    ap.add_argument(
        '--user_half',
        type=int,
        default=-1,
        choices=[-1, 0, 1],
        help='train on one fold of train only (fold = crosspop.half of the user, anonymous feeds by feed id) and, '
        'with --score_test, write out-of-fold scores of the other fold: <arch>_<tag>_oof_<store>.parquet',
    )
    return ap


def train_fold(st) -> np.ndarray:
    """fold 0 / 1 of every feed of a train store: the POP6 half of its user (crosspop.half - the same split, so out-of-fold feeds
    read POP6 counted on the training fold only), anonymous feeds (user 0, all in one POP6 half) by a hash of the feed id"""
    users = np.asarray(st.user_id).astype(np.int64)
    by_feed = half(np.asarray(st.feed_id).astype(np.int64))
    return np.where(users == 0, by_feed, half(users)).astype(np.uint8)


def score_feeds(model, st, feeds, device, amp, workers, budget, dom=None) -> pl.DataFrame:
    """scores of the candidate rows of the given feeds only (as v7 score_store, a feed's score does not depend on its batch).
    dom (E11): the domain input of these feeds is set to this value (hold-out feeds are read as the test is read)"""
    was = model.training
    model.eval()
    feeds = np.sort(np.asarray(feeds))
    lo, hi = st.c_off[feeds], st.c_off[feeds + 1]
    rows = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if len(feeds) else np.zeros(0, np.int64)
    pos = np.full(len(st.item), -1, np.int64)
    pos[rows] = np.arange(len(rows))
    S = np.full(len(rows), np.nan, np.float32)
    bl = plan_batches(plan_view(st), budget, feeds=feeds, max_b=512)
    with torch.no_grad(), autocast(device, amp):
        for bi, nb in zip(bl, ordered_map(st.batch_np, bl, workers)):
            batch = to_device(nb, device)
            if dom is not None and 'dom' in batch:
                batch['dom'] = torch.full_like(batch['dom'], float(dom))
            alt = batch.pop('xc_alt', None)
            s = model(batch).float()
            if alt is not None:
                batch['xc'] = alt
                s = (s + model(batch).float()) * 0.5
            s = s.cpu().numpy()
            for r, f in enumerate(bi):
                S[pos[st.c_off[f] : st.c_off[f + 1]]] = s[r, : st.M[f]]
    model.train(was)
    assert np.isfinite(S).all(), 'non-finite or missing out-of-fold scores'
    return pl.DataFrame(
        {
            'feed_id': np.repeat(np.asarray(st.feed_id)[feeds], st.M[feeds]).astype(np.int64),
            'item_id': np.asarray(st.item)[rows].astype(np.int64),
            'score': S,
            'target': np.asarray(st.tgt)[rows].astype(np.int8),
        }
    )


def split_batch(b: dict, n: int) -> list:
    """SF-398 --accum: [(feed share, sub-batch)] - n contiguous row chunks of the batch; every tensor of the batch is per feed
    (first dimension = feeds), anything else is shared. Scores of a feed do not depend on its batch (tests of E4 / JX / E5), so the
    chunks give the same per-feed scores as the whole batch."""
    feeds = b['c_valid'].shape[0]
    out = []
    for idx in np.array_split(np.arange(feeds), min(int(n), feeds)):
        rows = torch.as_tensor(idx, device=b['c_valid'].device)
        sub = {}
        for key, value in b.items():
            if torch.is_tensor(value) and value.dim() >= 1:
                if value.shape[0] != feeds:
                    raise ValueError(f'batch key {key} is not per feed ({tuple(value.shape)} vs {feeds} feeds)')
                sub[key] = value.index_select(0, rows)
            else:
                sub[key] = value
        out.append((len(idx) / feeds, sub))
    return out


def accum_step(b: dict, step_loss, n: int, opt, m_par: list, skipped: list, step: int, log, norms=None):
    """SF-398 --accum: backward of every chunk's loss x its feed share, then ONE clipped optimizer step (the semantics of
    guarded_step: a non-finite loss or gradient skips the whole step). Losses that are means over the batch's feeds (the click
    losses) give exactly the whole-batch gradient; losses normalised by a count of informative feeds (order) give it up to that
    count's split. -> (loss, logged terms, moved)"""
    opt.zero_grad(set_to_none=True)
    total, sums, weights, ok = 0.0, {}, {}, True
    whole = norms(b) if norms is not None else {}
    for w, sub in split_batch(b, n):
        if whole:
            part = norms(sub)
            sub['_f'] = {k: (part[k] / (whole[k] * w) if whole[k] > 0 else 1.0) for k in whole}
        loss, terms = step_loss(sub)
        if not bool(torch.isfinite(loss)):
            ok = False
            break
        (loss * w).backward()
        total += float(loss.detach()) * w
        for key, value in terms.items():
            sums[key] = sums.get(key, 0.0) + w * value
            weights[key] = weights.get(key, 0.0) + w
    terms = {key: sums[key] / weights[key] for key in sums}
    if ok:
        ok = bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(m_par, 1.0)))
    if ok:
        opt.step()
        return torch.tensor(total), terms, True
    opt.zero_grad(set_to_none=True)
    skipped.append(step)
    log(f'WARNING: step {step} skipped - non-finite loss or gradient ({len(skipped)} skipped so far)')
    if len(skipped) >= MAX_SKIPS:
        raise RuntimeError(f'{len(skipped)} non-finite steps (first {skipped[:5]}): the run is stopped')
    return torch.tensor(float('nan')), terms, False


def duo_step(b, b2, step_loss, model, opt, skipped: list, step: int, log, last: dict, dev, amp):
    """I570 Дуэт: tower A's loss against tower B's detached score (a no-grad pass of B on B's view), backward; tower B's loss against A's
    detached training score, backward; each tower's gradient clipped on its own (no coupling of the towers through the clip); ONE
    optimizer step. A non-finite loss or gradient skips the whole step (guarded_step semantics). -> (loss, logged terms, moved)"""
    opt.zero_grad(set_to_none=True)
    with torch.no_grad(), autocast(dev, amp):
        ref_b = model.b(b2).float()
    la, ta = step_loss(b, net=model.a, ref=ref_b, ref_valid=b2['c_valid'])
    lb, tb = torch.tensor(float('nan')), {}
    ok = bool(torch.isfinite(la))
    if ok:
        la.backward()
        lb, tb = step_loss(b2, net=model.b, ref=last['s0'], ref_valid=b['c_valid'])
        ok = bool(torch.isfinite(lb))
        if ok:
            lb.backward()
    for tower in model.towers:
        if ok:
            ok = bool(
                torch.isfinite(torch.nn.utils.clip_grad_norm_([p for p in tower.parameters() if p.requires_grad], 1.0))
            )
    terms = {
        'click': ta.get('click', float('nan')),
        **{f'a_{k}': v for k, v in ta.items()},
        **{f'b_{k}': v for k, v in tb.items()},
    }
    if ok:
        opt.step()
        return torch.tensor(float(la.detach()) + float(lb.detach())), terms, True
    opt.zero_grad(set_to_none=True)
    skipped.append(step)
    log(f'WARNING: step {step} skipped - non-finite loss or gradient ({len(skipped)} skipped so far)')
    if len(skipped) >= MAX_SKIPS:
        raise RuntimeError(f'{len(skipped)} non-finite steps (first {skipped[:5]}): the run is stopped')
    return torch.tensor(float('nan')), terms, False


def hold_frames(model, stores, holds, device, workers, budget, dom) -> list:
    """E11: FP32 scores of the hold-out feeds of every train store, read with the domain input of the test"""
    return [
        score_feeds(model, st, np.flatnonzero(h), device, 'off', workers, budget, dom=dom)
        for st, h in zip(stores, holds)
        if h.any()
    ]


def make_opt(model: SFR, lr: float, wd: float):
    """AdamW; weight decay on the 2-D weight matrices of linear layers only (not on the learned metrics - their scale is divided out
    by the unit norm, decay would only shrink them towards 0 -, nor on embeddings, norms, biases, scales)"""
    lin = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Linear)}
    dec = [p for p in model.parameters() if id(p) in lin and p.requires_grad]
    rest = [p for p in model.parameters() if id(p) not in lin and p.requires_grad]
    return torch.optim.AdamW(
        [{'params': dec, 'weight_decay': wd}, {'params': rest, 'weight_decay': 0.0}], lr=lr, betas=(0.9, 0.98)
    )


def save_model(model: SFR, cfg: dict, path) -> None:
    torch.save({'state': model.state_dict(), 'cfg': cfg}, path)


def evaluate_bf16_seeded(model, store, device, workers, budget):
    scores = score_store(model, store, device, 'bf16', workers, budget)
    feeds = np.repeat(store.feed_id, store.M)
    order = np.argsort(store.feed_id, kind='stable')
    counts = np.add.reduceat(store.tgt.astype(np.int64), store.c_off[:-1])[order]
    days = store.ts[order].astype(np.int64) // 86400
    late = days > np.median(np.unique(days))
    ndcg = C.ndcg_per_feed(feeds, scores, store.tgt, full_depth=True)
    ndcg[counts == 0] = 0.0
    return {
        'bf16_ndcg_all': float(ndcg.mean()),
        'bf16_ndcg_early': float(ndcg[~late].mean()) if (~late).any() else None,
        'bf16_ndcg_late': float(ndcg[late].mean()) if late.any() else None,
    }


def load_model(tag: str, device) -> tuple[SFR, dict]:
    obj = torch.load(C.ART / f'model_{tag}.pt', map_location='cpu', weights_only=False)
    cls = {'e4': E4, 'jx': JointRanker, 'e5': FusionRanker, 'duo': DuoRanker}.get(obj['cfg'].get('arch'), SFR)
    model = cls.from_cfg(obj['cfg'])
    model.load_state_dict(obj['state'])
    return model.to(device), obj['cfg']


def write_scores(
    model: SFR,
    tag: str,
    stores: dict,
    dev,
    log=print,
    workers: int = 6,
    budget: int = 48000,
    prefix: str = 'v8',
    with_submission: bool = True,
) -> None:
    """member files v8_<tag>_{val,test}.parquet (+ _val_s2 / _val_s5 copies: no aged input) and the checked submission, float32"""
    for split, st in stores.items():
        fr = frame(st, score_store(model, st, dev, 'off', workers, budget))
        p = C.art(f'{prefix}_{tag}_{split}.parquet')
        tmp = p.with_suffix('.tmp')
        fr.write_parquet(tmp)
        os.replace(tmp, p)
        if split == 'val' and st.stats is None and getattr(st, 'crosspop', None) is None:
            for k in (2, 5):
                shutil.copyfile(p, C.art(f'{prefix}_{tag}_val_s{k}.parquet'))
        if split == 'test' and with_submission:
            write_submission(fr, C.art(f'sub_v8_{tag}.parquet'))
        log(f'{split}: {fr.height} rows -> {p.name}')


def main(argv=None) -> dict:
    ap = parser()
    a = ap.parse_args(argv)
    if a.predict_e4 is not None:
        if a.train or a.init_e4:
            ap.error('--predict_e4 cannot be combined with --train or --init_e4')
        if a.score_budget is not None and a.score_budget <= 0:
            ap.error('--score_budget must be positive')
        dev = pick_device(a.device)
        model, cfg = load_model(a.predict_e4, dev)
        if not isinstance(model, (E4, FusionRanker)) or (a.aged_scores and not cfg['stats']):
            ap.error('--predict_e4 needs an E4 checkpoint; aged scores require a checkpoint with statistics')
        out_tag = a.predict_e4
        if a.predict_dom is not None:
            if not cfg.get('domain') or not 0 <= a.predict_dom <= 1:
                ap.error('--predict_dom needs a checkpoint trained with --domain and a value in [0, 1]')
            cfg, out_tag = {**cfg, 'dom_eval': a.predict_dom}, f'{a.predict_e4}_d{round(100 * a.predict_dom):03d}'
        export_e4(model, cfg, out_tag, dev, a.workers, a.score_budget or 16000, a.aged_scores)
        return {}
    if not a.train:
        ap.error('specify --train or --predict_e4')
    if a.predict_dom is not None:
        ap.error('--predict_dom goes with --predict_e4')
    e4 = a.arch in ('e4', 'jx', 'e5')
    jx = a.arch == 'jx'
    e5 = a.arch == 'e5'
    if e5 and not (a.calibrated and a.metrics and a.metric_dim and a.crosspop and not a.stats):
        ap.error('--arch e5 needs --calibrated --metrics K --metric_dim D --crosspop (POP6 only, no --stats)')
    if e5 and (
        a.nearest
        or a.slate_geometry
        or a.separate_order_head
        or a.decoder_layers < 1
        or a.jx_layers < 1
        or a.e5_deep < 0
        or a.e5_gate_hidden < 1
    ):
        ap.error('--arch e5: no --nearest / --slate_geometry / --separate_order_head, positive depths, --e5_deep >= 0')
    if a.init_e4 and not e4:
        ap.error('--init_e4 requires --arch e4 or jx')
    if jx and not (a.calibrated and a.metrics and a.metric_dim):
        ap.error('--arch jx needs --calibrated --metrics K --metric_dim D')
    if jx and (a.nearest or a.cross_relations or a.slate_geometry or a.separate_order_head):
        ap.error('--arch jx replaces --nearest, --cross_relations, --slate_geometry and --separate_order_head')
    if not (jx or e5) and a.relation_form != 'typed':
        ap.error('--relation_form applies to --arch jx / e5')
    if a.feature_mixer and (not e4 or a.feature_mixer < 2 or 64 % a.feature_mixer):
        ap.error('--feature_mixer needs --arch e4 / jx / e5 and a token count in {2, 4, 8, 16, 32, 64}')
    if not (a.d > 0 and a.heads > 0 and a.d % a.heads == 0 and a.layers > 0 and a.lmax > 0):
        ap.error('positive widths and depths required; --d must be divisible by --heads')
    if a.nearest and a.d % 4:
        ap.error('--nearest requires --d divisible by 4')
    if a.aux < 0 or a.category_loss < 0 or a.aux_tau <= 0 or not (0 <= a.cdrop < 1 and 0 <= a.stats_drop < 1):
        ap.error('non-negative losses, positive temperature, dropout rates in [0, 1)')
    if not e4 and (
        a.stats
        or a.crosspop
        or a.cdrop
        or a.category_loss
        or a.slate_geometry
        or a.item_mlp
        or a.cross_relations
        or a.separate_order_head
        or a.metric_dim
        or a.numeric_encoding
        or a.time_context
        or a.calibrated
    ):
        ap.error('E4 features and augmentations require --arch e4 or jx')
    if (a.future or a.offset) and a.arch != 'e4':
        ap.error('--future / --offset need --arch e4')
    if a.hyper and (a.arch not in ('e4', 'e5') or not 1 <= a.hyper <= 64):
        ap.error('--hyper needs --arch e4 / e5 (E5: in the collaborative contour) and a rank in [1, 64]')
    if (a.intents or a.dro or a.ndcg_loss) and a.arch not in ('e4', 'e5'):
        ap.error('--intents / --dro / --ndcg_loss need --arch e4 / e5')
    if a.intents and (not a.calibrated or not 2 <= a.intents <= 16):
        ap.error('--intents needs --calibrated and 2..16 components')
    if (a.refine_k or a.ens_heads) and (a.arch not in ('e4', 'e5') or not a.calibrated):
        ap.error('--refine_k / --ens_heads need --arch e4 / e5 and --calibrated')
    if a.refine_k and not (4 <= a.refine_k <= 128 and 1 <= a.refine_layers <= 4):
        ap.error('--refine_k in [4, 128], --refine_layers in [1, 4]')
    if a.ens_heads and (
        not 2 <= a.ens_heads <= 8 or not 0.3 <= a.ens_keep < 1 or a.ens_member_loss < 0 or a.pos_dropout < 1
    ):
        ap.error('--ens_heads: 2..8 members, --ens_keep in [0.3, 1), --pos_dropout 1')
    if (a.dro or a.ndcg_loss) and a.click_form != 'vs_negatives':
        ap.error('--dro / --ndcg_loss need --click_form vs_negatives')
    if a.dro and (not a.crosspop or not 0 < a.dro <= 1 or a.dro_tau <= 0):
        ap.error('--dro needs --crosspop (cold regime), alpha in (0, 1] and a positive --dro_tau')
    if a.ndcg_loss < 0:
        ap.error('--ndcg_loss must be non-negative')
    s9 = a.sibling or a.group_tokens or a.hier_slate or a.hyper_blocks or a.cat_head
    if s9 and (a.arch not in ('e4', 'e5') or not a.calibrated):
        ap.error(
            'S9 modules (--sibling / --group_tokens / --hier_slate / --hyper_blocks / --cat_head) need --arch e4 / e5 --calibrated'
        )
    if a.sibling and not a.group_tokens:
        ap.error('--sibling needs --group_tokens (the siblings are one of its tokens)')
    if a.group_tokens and ((a.feature_mixer and a.arch != 'e5') or a.group_tokens < 8 or a.group_tokens % 12):
        ap.error(
            '--group_tokens: no --feature_mixer (except --arch e5: mixer stays in the content contour), width >= 8 and divisible by 12'
        )
    if (a.complement or a.content_deep is not None) and (
        a.arch != 'e5' or a.complement < 0 or (a.content_deep or 0) < 0
    ):
        ap.error('--complement / --content_deep need --arch e5 and non-negative weights')
    if (a.content_hyper or a.pi_kd) and a.arch != 'e5':
        ap.error('--content_hyper / --pi_kd need --arch e5 (the content contour is the S10 single)')
    if a.content_hyper and not 1 <= a.content_hyper <= 64 or a.pi_kd < 0:
        ap.error('--content_hyper rank in [1, 64], --pi_kd non-negative')
    if a.accum < 1 or (a.accum > 1 and a.dro):
        ap.error('--accum >= 1; chunked steps are not implemented with --dro (its group weights are per batch)')
    if (
        (a.kd_mix and a.kd <= 0)
        or (a.kd_deep and not (a.kd_mix and a.arch == 'e5'))
        or a.kd_deep < 0
        or not 0 <= a.kd <= 1
    ):
        ap.error(
            '--kd_mix needs --kd > 0 (and --teacher); --kd_deep needs --kd_mix and --arch e5; 0 <= --kd <= 1, --kd_deep >= 0'
        )
    if a.boost and (a.arch != 'e4' or a.boost < 0 or a.boost_own < 0 or not a.teacher or a.kd or a.duo or a.dro):
        ap.error(
            '--boost needs --arch e4, --teacher NAME, no --kd / --duo / --dro, and non-negative --boost / --boost_own'
        )
    if a.anchor and a.duo:
        ap.error('--anchor and --duo are two forms of the same term: choose one')
    if (a.ncl or a.ncl_topk) and not (a.anchor or a.duo) or a.ncl < 0 or a.ncl_topk < 0:
        ap.error('--ncl / --ncl_topk need --anchor or --duo; non-negative values')
    if a.anchor_hard and not a.anchor or a.anchor_hard < 0:
        ap.error('--anchor_hard needs --anchor and a non-negative weight')
    if (a.anchor or a.duo) and a.arch not in ('e4', 'e5'):
        ap.error('--anchor / --duo need --arch e4 / e5')
    if a.duo and (a.accum > 1 or a.dro or a.kd or a.pos_dropout < 1 or a.user_half >= 0 or a.init_e4):
        ap.error(
            '--duo: no --accum / --dro / --kd / --user_half / --init_e4, and --pos_dropout 1 (tower steps are separate)'
        )
    if a.order_weights and (a.arch not in ('e4', 'jx', 'e5') or a.aux <= 0 or a.aux_form != 'listsm'):
        ap.error('--order_weights needs --arch e4 / jx / e5 and the listwise order loss (--aux > 0 --aux_form listsm)')
    if (a.jx_d or a.jx_heads) and (
        a.arch != 'e5' or a.jx_d < 0 or a.jx_heads < 0 or (a.jx_d or a.d) % (a.jx_heads or a.heads)
    ):
        ap.error('--jx_d / --jx_heads need --arch e5; the content width must be divisible by its heads')
    if (a.content_sibling or a.content_intents) and (
        a.arch != 'e5' or not (a.content_intents == 0 or 2 <= a.content_intents <= 16)
    ):
        ap.error('--content_sibling / --content_intents need --arch e5; --content_intents in 2..16')
    if a.gen_head and (
        a.arch not in ('e4', 'e5') or a.duo or a.boost or a.gen_w < 0 or a.gen_disc < 0 or a.gen_w + a.gen_disc == 0
    ):
        ap.error(
            '--gen_head needs --arch e4 / e5 (E5: the collaborative contour), no --duo / --boost, non-negative weights, not both 0'
        )
    if a.hyper_blocks and not 1 <= a.hyper_blocks <= 64:
        ap.error('--hyper_blocks rank must be in [1, 64]')
    e11 = a.domain or a.mass_flags or a.xhist or a.xcand
    if e11 and (a.arch not in ('e4', 'e5') or not a.calibrated or a.duo):
        ap.error('--domain / --mass_flags / --xhist / --xcand need --arch e4 / e5 --calibrated and no --duo')
    if (
        not 0 <= a.domain_eval <= 1
        or not 0 <= a.cool < 1
        or a.cool_aux < 0
        or not 0 <= a.cool_dose <= 1
        or not 0 <= a.cool_min <= 1
    ):
        ap.error('--domain_eval, --cool_dose, --cool_min in [0, 1]; --cool in [0, 1); --cool_aux non-negative')
    if a.dom_cdrop and not (a.domain and a.cdrop):
        ap.error('--dom_cdrop needs --domain and --cdrop')
    if a.cool and a.cool_dose and not a.domain:
        ap.error(
            'the cool-down dose draws test-domain feeds: --cool with --cool_dose > 0 needs --domain (or pass --cool_dose 0)'
        )
    if (a.holdout or a.cool) and (a.arch not in ('e4', 'jx', 'e5') or a.user_half >= 0 or a.duo):
        ap.error('--holdout / --cool need --arch e4 / jx / e5, no --user_half and no --duo')
    if a.xhist and not 1 <= a.xlen <= 256:
        ap.error('--xlen in [1, 256]')
    if a.separate_order_head and a.aux == 0:
        ap.error('--separate_order_head requires --aux > 0')
    if not 0 <= a.pos_dropout <= 1:
        ap.error('--pos_dropout must be in [0, 1]')
    if (a.stats_drop and not (a.stats or a.crosspop)) or (a.aged_scores and not a.stats):
        ap.error('--stats_drop needs statistics; --aged_scores needs temporally indexed --stats')
    if a.pop_age is not None and (a.arch not in ('e4', 'e5') or not a.crosspop or not a.pop_age or min(a.pop_age) < 1):
        ap.error('--pop_age needs --arch e4 / e5, --crosspop and positive ages')
    if (a.aux_prefix and a.aux_form != 'listsm') or (a.arch == 'e4' and a.decoder_layers < 1):
        ap.error('--aux_prefix requires --aux_form listsm; E4 requires a positive decoder depth')
    score_budget = a.score_budget if a.score_budget is not None else (16000 if e4 else 48000)
    if min(score_budget, a.budget, a.eval_every, a.ckpt_every, a.cycles, a.max_b) <= 0:
        ap.error('budgets, intervals, batch size and cycles must be positive')
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = pick_device(a.device)
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    depth = a.aux_depth or (30 if a.aux_form == 'pl' else 300)
    kw = store_kwargs({'stats': a.stats})
    if e4:
        kw['crosspop'] = a.crosspop
        if a.future:
            kw['future'] = True
        if a.offset:
            kw['offset'] = a.offset
        if a.pop_age:
            kw['pop_age'] = tuple(sorted(a.pop_age))
        if a.domain:
            kw.update(domain=a.domain, dom_eval=a.domain_eval)
        if a.xhist:
            kw.update(xhist=a.xhist, xlen=a.xlen)
        if a.xcand:
            kw['xcand'] = a.xcand
    assert (a.teacher is None) == (a.kd == 0 and a.boost == 0), '--teacher goes with --kd or --boost'
    cls, store = ((FusionRanker if e5 else JointRanker if jx else E4), E4Store) if e4 else (SFR, Store)
    tkw = {'order_w': a.order_weights} if a.order_weights else {}
    if a.anchor:
        tkw['anchor'] = a.anchor
    trs = [store(C.STORE / t, a.lmax, seed=a.seed, teacher=a.teacher, **kw, **tkw) for t in a.train]
    va = store(C.STORE / 'val', a.lmax, **kw)
    cfg = {
        'stats': a.stats,
        'n_x': int(va.n_x),
        'd': a.d,
        'heads': a.heads,
        'layers': a.layers,
        'dropout': a.dropout,
        'lmax': a.lmax,
        'metrics': a.metrics,
        'nearest': a.nearest,
        'cos_bias': not a.no_cos_bias,
        'metric_bias': a.metric_bias,
        'aux': a.aux > 0,
    }
    if e4:
        cfg.update({'future': True} if a.future else {}, **({'offset': a.offset} if a.offset else {}))
        if a.hyper:
            cfg['hyper'] = a.hyper
        if a.refine_k:
            cfg.update(refine_k=a.refine_k, refine_layers=a.refine_layers)
        if a.ens_heads:
            cfg.update(ens_heads=a.ens_heads, ens_keep=a.ens_keep)
        if a.intents:
            cfg['intents'] = a.intents
        if a.gen_head:
            cfg['gen_head'] = a.gen_head
        for key in ('sibling', 'group_tokens', 'hier_slate', 'hyper_blocks', 'cat_head'):
            if getattr(a, key):
                cfg[key] = getattr(a, key)
        data_cfg = {}
        if a.domain:
            data_cfg.update(domain=True, dom_eval=a.domain_eval)
        if a.mass_flags:
            data_cfg['mass_flags'] = True
        if a.xhist:
            data_cfg.update(xhist=a.xlen, xhist_name=a.xhist)
        if a.xcand:
            data_cfg.update(xcand=int(va.xcand.shape[1]), xcand_name=a.xcand)
        cfg.update(data_cfg)
        cfg.update(
            arch=a.arch,
            crosspop=a.crosspop,
            decoder_layers=0 if jx else a.decoder_layers,
            slate_geometry=a.slate_geometry,
            item_mlp=a.item_mlp,
            cross_relations=a.cross_relations,
            separate_order_head=a.separate_order_head,
            metric_dim=a.metric_dim,
            numeric_encoding=a.numeric_encoding,
            time_context=a.time_context,
            calibrated=a.calibrated,
        )
        if a.feature_mixer:
            cfg['feature_mixer'] = a.feature_mixer
        if a.pop_age:
            cfg.update(pop_age=True, pop_ages=sorted(a.pop_age))
        if jx:
            cfg['relation_form'] = a.relation_form
        if e5:
            e4_cfg = {**cfg, 'arch': 'e4'}
            if a.group_tokens:
                e4_cfg.pop('feature_mixer', None)
            for key in ('refine_k', 'refine_layers'):
                e4_cfg.pop(key, None)
            jx_cfg = {
                'arch': 'jx',
                'n_x': 5,
                'd': a.jx_d or a.d,
                'heads': a.jx_heads or a.heads,
                'layers': a.jx_layers,
                'dropout': a.dropout,
                'lmax': a.lmax,
                'metrics': a.metrics,
                'nearest': 0,
                'metric_bias': a.metric_bias,
                'aux': a.aux > 0,
                'item_mlp': a.item_mlp,
                'metric_dim': a.metric_dim,
                'numeric_encoding': a.numeric_encoding,
                'time_context': a.time_context,
                'calibrated': True,
                'relation_form': a.relation_form,
                'feature_mixer': a.feature_mixer,
            }
            if a.content_hyper:
                jx_cfg['hyper'] = a.content_hyper
            if a.content_sibling:
                jx_cfg['content_sibling'] = True
            if a.content_intents:
                jx_cfg['intents'] = a.content_intents
            jx_cfg.update({k: v for k, v in data_cfg.items() if k in ('domain', 'mass_flags', 'xhist')})
            cfg = {
                'arch': 'e5',
                'stats': False,
                'crosspop': True,
                'n_x': int(va.n_x),
                'lmax': a.lmax,
                'e4': e4_cfg,
                'jx': jx_cfg,
                'gate': a.e5_gate,
                'gate_hidden': a.e5_gate_hidden,
                'pop_age': bool(a.pop_age),
                'e5_deep': a.e5_deep,
            }
            if a.pop_age:
                cfg['pop_ages'] = sorted(a.pop_age)
            if a.refine_k:
                cfg.update(refine_k=a.refine_k, refine_layers=a.refine_layers)
            cfg.update(data_cfg)
    if a.duo:
        cfg = {'arch': 'duo', 'tower': cfg, 'seed_b': a.seed * 7919 + 17}
        cls = DuoRanker
    model = cls.from_cfg(cfg).to(dev)
    log(
        f'train feeds {sum(s.n for s in trs)} in {len(trs)} stores, val {va.n}, device {dev}, amp {a.amp}, inputs per candidate '
        f'{va.n_x} ({a.arch}, stats={a.stats}, crosspop={a.crosspop}), '
        f'params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M (d {a.d}, {a.layers} layers, '
        f'{a.heads} heads, history {a.lmax}); metrics {a.metrics}, nearest {a.nearest}, cos bias {not e4 and not a.no_cos_bias}, metric bias '
        f'{a.metric_bias}, relations {("joint " + a.relation_form) if jx else a.cross_relations}; '
        f'order head {a.aux_form} x {a.aux} (depth {depth}), '
        f'separate MLP {a.separate_order_head or a.calibrated}; pos dropout {a.pos_dropout}; '
        f'official FP32 eval {a.official_eval}; BF16 seeded-tie eval {a.bf16_seeded_eval}'
    )
    if a.complement or a.content_deep is not None:
        log(
            f'E9 complement (I554): complement {a.complement}, content deep {a.e5_deep if a.content_deep is None else a.content_deep}, '
            f'collab deep {a.e5_deep}'
        )
    if a.accum > 1 or a.jx_d or a.content_sibling or a.content_intents:
        log(
            f'SF-398 modules (I564): accum {a.accum}, content contour d {a.jx_d or a.d} / heads {a.jx_heads or a.heads}, '
            f'content_sibling {a.content_sibling}, content_intents {a.content_intents}'
        )
    if e11 or a.holdout or a.cool or a.dom_cdrop:
        log(
            f'E11 data recipe (I616): domain {a.domain} (eval {a.domain_eval}), mass_flags {a.mass_flags}, dom_cdrop {a.dom_cdrop}, '
            f'order weights {a.order_weights}, holdout {a.holdout}, cool {a.cool} (aux x{a.cool_aux}, dose {a.cool_dose}, '
            f'dom >= {a.cool_min}), xhist {a.xhist} (<= {a.xlen}), xcand {a.xcand}'
        )
    if a.gen_head:
        gm = model.collab if e5 else model
        log(
            f'E10-GEN generative head {a.gen_head} (I614): gen_w {a.gen_w}, gen_disc {a.gen_disc}, on the '
            f'{"collaborative contour" if e5 else "E4"} user token, {sum(p.numel() for p in gm.gen.parameters()) / 1e6:.2f}M training-only params'
        )
    if a.anchor or a.duo:
        log(
            f'I570 NCL: {"Дуэт (two towers, seed_b " + str(cfg["seed_b"]) + ")" if a.duo else "Анти-якорь, anchor " + a.anchor}, '
            f'lambda {a.ncl}, topk {a.ncl_topk}, anchor_hard {a.anchor_hard}'
        )
    if a.boost:
        log(
            f'I585 modules: boost {a.boost} over teacher {a.teacher}, own click weight {a.boost_own}; exported score = own score'
        )
    if a.order_weights or a.kd_mix:
        log(
            f'I568 modules: order weights {a.order_weights}, teacher {a.teacher} kd {a.kd} (mix {a.kd_mix}, deep {a.kd_deep}, '
            f'temp {a.kd_temp})'
        )
    if a.content_hyper or a.pi_kd:
        log(
            f'S10 modules (I531): content_hyper {a.content_hyper}, pi_kd {a.pi_kd}; collab hyper {a.hyper}; exported single = e5j_{a.tag}'
        )
    if s9:
        log(
            'S9 modules (I530): '
            + ', '.join(
                f'{k}={getattr(a, k)}' for k in ('sibling', 'group_tokens', 'hier_slate', 'hyper_blocks', 'cat_head')
            )
            + f'; category_loss {a.category_loss}, '
            f'ndcg_loss {a.ndcg_loss}, hyper {a.hyper}'
        )
    ckpt_path = C.art(f'ckpt_{a.tag}.pt')
    resuming = a.resume and ckpt_path.exists()
    if a.init_e4 and not resuming:
        if os.path.realpath(a.init_e4) == os.path.realpath(C.ART / f'model_{a.tag}.pt'):
            ap.error('--init_e4 must use a different checkpoint from the output model')
        source = torch.load(a.init_e4, map_location='cpu', weights_only=True)
        different = sorted(key for key, value in cfg.items() if source['cfg'].get(key, False) != value)
        if different:
            ap.error(f'--init_e4 model configuration differs in {", ".join(different)}')
        model.load_state_dict(source['state'])
        del source
        log(f'initialized E4 weights from {a.init_e4}')
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    m_par = [p for p in model.parameters() if p.requires_grad]
    e_par = [p for p, q in zip(ema.parameters(), model.parameters()) if q.requires_grad]
    kp = C.ART / 'key8_val.parquet'
    val_key = pl.read_parquet(kp) if kp.exists() else None

    if a.user_half >= 0 and not e4:
        ap.error('--user_half is implemented for --arch e4 / jx')
    folds = [train_fold(st) for st in trs] if a.user_half >= 0 else None
    if folds is not None:
        n_in = sum(int((f == a.user_half).sum()) for f in folds)
        log(f'user_half {a.user_half}: training on {n_in} of {sum(s.n for s in trs)} train feeds')
    holds = [load_hold(C.STORE / t, a.holdout, st) for t, st in zip(a.train, trs)] if a.holdout else None
    if holds is not None:
        log(f'holdout {a.holdout}: {sum(int(h.sum()) for h in holds)} train feeds are never trained on')
    rng = np.random.default_rng(a.seed)
    plan, bounds = [], []
    for ep in range(a.cycles):
        cyc = []
        for i, st in enumerate(trs):
            pool = np.flatnonzero(folds[i] == a.user_half) if folds is not None else np.arange(st.n)
            if holds is not None:
                pool = pool[~holds[i][pool]]
            feeds = (
                rng.choice(pool, min(a.max_feeds, len(pool)), replace=False)
                if a.max_feeds
                else (pool if folds is not None or holds is not None else None)
            )
            bl = plan_batches(plan_view(st), a.budget, rng, feeds=feeds, max_b=a.max_b)
            cyc += [(i, bb, ep) for bb in bl[: max(1, int(len(bl) * a.cycle_len))]]
        plan += [cyc[i] for i in rng.permutation(len(cyc))]
        bounds.append(len(plan))
    if a.max_steps and a.max_steps < len(plan):
        if a.max_steps < a.cycles:
            ap.error('--max_steps must allow at least one step per cycle')

        old_start = new_start = 0
        short_plan, short_bounds = [], []
        for i, old_end in enumerate(bounds):
            ideal = round(old_end * a.max_steps / len(plan))
            low = max(new_start + 1, a.max_steps - (len(plan) - old_end))
            high = min(new_start + old_end - old_start, a.max_steps - (a.cycles - i - 1))
            new_end = min(high, max(low, ideal))
            short_plan.extend(plan[old_start : old_start + new_end - new_start])
            short_bounds.append(len(short_plan))
            old_start, new_start = old_end, new_end
        plan, bounds = short_plan, short_bounds
    total = len(plan)
    cool_from = total + 1
    if a.cool:
        cool_from, plan, n_dose = cool_plan(
            plan, trs, holds, a.cool, a.cool_dose, a.cool_min, a.budget, a.max_b, a.seed, plan_batches
        )
        log(
            f'cool-down from step {cool_from} of {total}: order weight x{a.cool_aux}, {n_dose} batches of test-domain feeds only'
        )
    ref_m = reference_lengths() if holds is not None else None
    lr_bounds = [total] if a.continuous_lr else bounds
    opt = make_opt(model, a.lr, a.wd)
    dro = GroupDRO(a.dro, a.dro_tau) if a.dro else None
    start, cyc_res, skipped = 0, {}, []
    if resuming:
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        keys = [
            k
            for k in vars(a)
            if k
            not in (
                'resume',
                'stop_at',
                'workers',
                'proc_workers',
                'device',
                'score_test',
                'eval_every',
                'ckpt_every',
                'gate',
                'bf16_seeded_eval',
                'accum',
            )
        ]
        diff = [k for k in keys if ck['args'].get(k, ap.get_default(k)) != getattr(a, k)]
        assert ck['total'] == total and not diff, f'checkpoint of another run (differs in {diff or "the batch plan"})'
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['torch_rng'])
        start, cyc_res = ck['step'], ck['cycles']
        skipped = ck.get('skipped_updates', [])
        if dro is not None:
            dro.load(ck['dro'])
        if dev.type == 'cuda' and ck.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(ck['cuda_rng'], dev)
        log(f'resumed from step {start}')
    log(
        f'steps {total} in {a.cycles} cycles (ends {bounds}), from {start}; feeds per step {sum(len(p[1]) for p in plan) / max(total, 1):.1f}'
    )

    def checkpoint(step):
        tmp = ckpt_path.with_suffix('.tmp')
        torch.save(
            {
                'model': model.state_dict(),
                'ema': ema.state_dict(),
                'opt': opt.state_dict(),
                'step': step,
                'total': total,
                'torch_rng': torch.get_rng_state(),
                'args': vars(a),
                'cycles': cyc_res,
                'skipped_updates': skipped,
                'dro': dro.state() if dro is not None else None,
                'cuda_rng': torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None,
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    te = None
    feed = ordered_map(
        lambda x: trs[x[0]].batch_np(x[1], epoch=x[2]), plan[start:], a.workers, processes=a.proc_workers
    )
    gen = torch.Generator(device=dev)
    run, res = {}, {}
    t_run, n_run, t_side = time.time(), 0, 0.0
    for step in range(start + 1, total + 1):
        b = to_device(next(feed), dev)
        gen.manual_seed(a.seed * 1000003 + step)
        for g in opt.param_groups:
            g['lr'] = lr_at(step, lr_bounds, a.lr, a.peak_decay, a.warmup)
        if dro is not None:
            grp = regime_groups(
                b['c_valid'],
                b['tgt'],
                b['c_cat'],
                b['h_cat'],
                b.get('h_any', b['h_valid']),
                b['xc'][..., -len(COUNTS) :],
            )
        b2 = dict(b) if a.duo else None
        if a.cdrop or a.stats_drop:
            augment(b, a.cdrop, a.stats_drop, gen, b['dom'] if a.dom_cdrop else None)
            if b2 is not None:
                gen.manual_seed(a.seed * 1000003 + step + 500009)
                augment(b2, a.cdrop, a.stats_drop, gen)
        last = {}
        aux_w = a.aux * a.cool_aux if step >= cool_from else a.aux

        def step_loss(b, grp=None, net=None, ref=None, ref_valid=None):
            """the loss of one (sub-)batch and its logged terms; the body of the step, unchanged (SF-398 --accum splits a batch).
            I570: net = the network to train (default the model; a tower of the Дуэт), ref = the reference score of the NCL term
            (default the anchor scores of the batch), ref_valid = the reference's candidate mask (the term uses the intersection)"""
            net = model if net is None else net
            cv = b['c_valid']
            fnorm = b.get('_f') or {}
            with autocast(dev, a.amp):
                if e5:
                    parts = net.parts(b)
                    s0, aux = parts['score'], parts['order_e']
                else:
                    s0, aux = net(b, use_pos=False, return_aux=True)
                s = s0.float()
                if a.pos_dropout < 1:
                    gpos = net.pos(b['pos']).squeeze(-1)
                    if a.pos_dropout > 0:
                        gpos = gpos * (torch.rand(gpos.shape, device=dev, generator=gen) >= a.pos_dropout)
                    s = (s0 + gpos).float()
                click_fn = (
                    (lambda x: click_vs_negatives(x, b['tgt'], cv))
                    if a.click_form == 'vs_negatives'
                    else (lambda x: safe_listwise(x, b))
                )
                if dro is not None or a.ndcg_loss:
                    fw = dro.weights(grp) if dro is not None else None

                    def click_fn(x, fw=fw):
                        per = click_per_feed(x, b['tgt'], cv)
                        c = per.mean() if fw is None else (per * fw).mean()
                        return (
                            c + a.ndcg_loss * fnorm.get('ndcg', 1.0) * ndcg_lambda_loss(x, b['tgt'], cv)
                            if a.ndcg_loss
                            else c
                        )

                click = click_fn(s)
                loss = click
                terms = {'click': float(click.detach())}
                if a.boost:
                    bc = click_fn(s + a.boost * b['kd'].float())
                    loss = a.boost_own * click + bc
                    terms['boost'] = float(bc.detach())
                if a.ens_heads and a.ens_member_loss:
                    ml = torch.stack([click_fn(m.float()) for m in (net.collab if e5 else net)._member_scores]).mean()
                    loss = loss + a.ens_member_loss * ml
                    terms['members'] = float(ml.detach())
                if dro is not None:
                    dro.update(grp, click_per_feed(s.detach(), b['tgt'], cv), cv, b['tgt'])
                    terms['dro_qmax'] = float(dro.q().max())
                if e5:
                    ce_, cj_ = click_fn(parts['s_e'].float()), click_fn(parts['s_j'].float())
                    if a.content_deep is None:
                        loss = loss + a.e5_deep * (ce_ + cj_)
                    else:
                        loss = loss + a.e5_deep * ce_ + a.content_deep * cj_
                    terms.update(click_e=float(ce_.detach()), click_j=float(cj_.detach()))
                    if a.complement:
                        cm = click_fn(parts['s_e'].detach().float() + parts['s_j'].float())
                        loss = loss + a.complement * cm
                        terms['complement'] = float(cm.detach())
                    if a.pi_kd:
                        pk = privileged_kd(parts['score'], parts['s_j'], cv)
                        loss = loss + a.pi_kd * pk
                        terms['pi_kd'] = float(pk.detach())
                    with torch.no_grad():
                        g = parts['gate'].float()
                        cold = (b['xc'][..., 5:].float().abs().sum(-1) == 0) & cv
                        warm = ~cold & cv
                        if bool(cold.any()):
                            terms['g_cold'] = float(g[cold].mean())
                        if bool(warm.any()):
                            terms['g_warm'] = float(g[warm].mean())
                if a.kd > 0 and a.kd_mix:
                    kdl = kd_loss(s0.float(), b['kd'], cv, a.kd_temp)
                    loss = loss + a.kd * (kdl - click)
                    terms['kd'] = float(kdl.detach())
                    if a.kd_deep:
                        kdd = kd_loss(parts['s_e'].float(), b['kd'], cv, a.kd_temp) + kd_loss(
                            parts['s_j'].float(), b['kd'], cv, a.kd_temp
                        )
                        loss = loss + a.kd_deep * kdd
                        terms['kd_deep'] = float(kdd.detach())
                elif a.kd > 0:
                    kdl = kd_loss(s0.float(), b['kd'], cv, a.kd_temp)
                    loss = (1 - a.kd) * click + a.kd * kdl
                    terms['kd'] = float(kdl.detach())
                if a.category_loss:
                    cc = within_category_loss(s0, b['c_cat'], b['tgt'], cv)
                    if 'cat' in fnorm:
                        cc = cc * fnorm['cat']
                    loss = loss + a.category_loss * cc
                    terms['within_category'] = float(cc.detach())
                if a.aux > 0:
                    if a.aux_form == 'listsm':
                        po = order_loss(aux, b['pos'], cv, b['tgt'], a.aux_tau, a.aux_prefix, b.get('ow'))
                        if 'order' in fnorm:
                            po = po * fnorm['order']
                    elif a.aux_form == 'pair':
                        po = pairwise_order_loss(aux.float(), b['pos'], cv, depth)
                    else:
                        po = production_order_loss(aux.float(), b['pos'], cv, depth)
                    loss = loss + aux_w * po
                    terms['order'] = float(po.detach())
                    if e5:
                        oj = parts['order_j']
                        if a.aux_form == 'listsm':
                            poj = order_loss(oj, b['pos'], cv, b['tgt'], a.aux_tau, a.aux_prefix, b.get('ow'))
                            if 'order' in fnorm:
                                poj = poj * fnorm['order']
                        elif a.aux_form == 'pair':
                            poj = pairwise_order_loss(oj.float(), b['pos'], cv, depth)
                        else:
                            poj = production_order_loss(oj.float(), b['pos'], cv, depth)
                        loss = loss + aux_w * poj
                        terms['order_j'] = float(poj.detach())
                if a.gen_head:
                    gm = net.collab if e5 else net
                    gst, gce = gm._gen_ctx
                    gm._gen_ctx = None
                    gt = gm.gen(gst, gce, b, gen)
                    gf = fnorm.get('gen', 1.0)
                    loss = loss + gf * (a.gen_w * gt['gen'] + a.gen_disc * gt['disc'])
                    terms.update(gen=float(gt['gen'].detach()), gen_disc=float(gt['disc'].detach()))
            r = ref if ref is not None else b.get('anc')
            if r is not None:
                div = ncl_divergence(s0, r, cv if ref_valid is None else cv & ref_valid, b['tgt'], a.ncl_topk)
                if a.ncl:
                    loss = loss - a.ncl * div
                terms['ncl_div'] = float(div.detach())
            if a.anchor_hard:
                ah, ah_share = anchor_hard_loss(s0, b['anc'], cv, b['tgt'])
                loss = loss + a.anchor_hard * ah
                terms['ah'] = float(ah.detach())
                terms['ah_share'] = float(ah_share)
            last['s0'] = s0.detach().float()
            return loss, terms

        def batch_norms(b):
            """I613 exact --accum: the denominators of the terms normalised by a count of informative feeds (not by the batch's feeds)"""
            cv, y, out = b['c_valid'], b['tgt'], {}
            if a.ndcg_loss:
                out['ndcg'] = float(ndcg_lambda_den(y, cv))
            if a.aux > 0 and a.aux_form == 'listsm':
                out['order'] = float(order_loss_den(b['pos'], cv, y, a.aux_prefix, b.get('ow')))
            if a.category_loss:
                out['cat'] = float(within_category_den(b['c_cat'], y, cv))
            if a.gen_head:
                out['gen'] = float(gen_rows_den(b))
            return out

        if a.duo:
            loss, terms, moved = duo_step(b, b2, step_loss, model, opt, skipped, step, log, last, dev, a.amp)
        elif a.accum == 1:
            loss, terms = step_loss(b, grp if dro is not None else None)
            moved = guarded_step(loss, opt, m_par, skipped, step, log)
        else:
            loss, terms, moved = accum_step(b, step_loss, a.accum, opt, m_par, skipped, step, log, norms=batch_norms)
        cv = b['c_valid']
        if moved:
            ema_update(e_par, m_par, a.ema, step)
            with torch.no_grad():
                keep = b['tgt'].sum(-1) > 0
                terms['rel'] = (
                    terms['click'] - float(torch.log(cv.sum(-1)[keep].float()).mean()) if bool(keep.any()) else 0.0
                )
            for k, v in terms.items():
                run[k] = v if k not in run else 0.98 * run[k] + 0.02 * v
        n_run += 1
        if step % 200 == 0:
            sps = n_run / max(time.time() - t_run - t_side, 1e-6)
            log(
                f'step {step}/{total} '
                + ' '.join(f'{k} {v:.4f}' for k, v in run.items())
                + f' | lr {opt.param_groups[0]["lr"]:.2e} | {sps:.2f} steps/s, ETA {(total - step) / sps / 60:.0f} min'
            )
        t1 = time.time()
        at_end = step in bounds
        if at_end or step % a.eval_every == 0:
            eval_kwargs = {'workers': a.workers, 'budget': score_budget, 'official': a.official_eval}
            r = {
                'ema': evaluate(ema, va, dev, a.amp, val_key, final=at_end, **eval_kwargs),
                'raw': evaluate(model, va, dev, a.amp, val_key, **eval_kwargs),
            }
            if a.bf16_seeded_eval:
                r['ema'].update(evaluate_bf16_seeded(ema, va, dev, a.workers, score_budget))
            if a.duo and at_end:
                for key, tower in (('ema_a', ema.a), ('ema_b', ema.b)):
                    r[key] = evaluate(tower, va, dev, a.amp, val_key, final=False, **eval_kwargs)
            if e5 and at_end and not a.duo:
                for key, which in (('ema_collab', 'collab'), ('ema_content', 'content')):
                    r[key] = evaluate(Contour(ema, which), va, dev, a.amp, val_key, final=False, **eval_kwargs)
            if holds is not None and at_end:
                r['ema_hold'] = hold_metrics(
                    hold_frames(ema, trs, holds, dev, a.workers, score_budget, a.domain_eval), ref_m
                )
            extra = ''.join(f' | {k} {json.dumps(v)}' for k, v in r.items() if k.startswith('ema_'))
            log(
                f'eval step {step}: ema {json.dumps(r["ema"])} | raw {json.dumps(r["raw"])}{extra} ({time.time() - t1:.0f}s)'
            )
            if at_end:
                c = bounds.index(step) + 1
                cyc_res[f'c{c}'] = r
                save_model(ema, cfg, C.art(f'model_{a.tag}_c{c}.pt'))
                if a.score_test and not e4:
                    te = te or store(C.STORE / 'test', a.lmax, **kw)
                    write_scores(ema, f'{a.tag}_c{c}', {'val': va, 'test': te}, dev, log, a.workers, score_budget)
                log(f'CYCLE {c} (ema) {json.dumps(r["ema"])}')
                gate_score = r['ema'].get('all', r['ema'].get('mean', 1.0))
                if c == 1 and a.gate > 0 and step < total and gate_score < a.gate:
                    res = {'stopped_by_gate': a.gate}
                    log(f'GATE: cycle 1 EMA {gate_score} < {a.gate} - stopped')
                    break
        if step % a.ckpt_every == 0 and step < total:
            checkpoint(step)
            if a.stop_at and step >= a.stop_at:
                log(f'stopped at step {step} (--stop_at)')
                feed.close()
                return {'stopped_at': step}
        t_side += time.time() - t1
    feed.close()
    last = cyc_res[max(cyc_res, key=lambda k: int(k[1:]))]['ema'] if cyc_res else {}
    res = {**last, 'weights': 'ema', 'cycles': cyc_res, 'skipped_updates': skipped, **res}
    save_model(ema, cfg, C.art(f'model_{a.tag}.pt'))
    if e4 and a.score_test:
        passed_gate = 'stopped_by_gate' not in res
        export_e4(
            ema,
            cfg,
            a.tag,
            dev,
            a.workers,
            score_budget,
            a.aged_scores and passed_gate,
            log,
            va,
            kw,
            include_test=passed_gate,
        )
        if holds is not None and passed_gate:
            views = (
                (('e5', ema), ('e5c', Contour(ema, 'collab')), ('e5j', Contour(ema, 'content')))
                if e5
                else ((cfg['arch'], ema),)
            )
            for prefix, net in views:
                frames = hold_frames(net, trs, holds, dev, a.workers, score_budget, a.domain_eval)
                out = C.art(f'{prefix}_{a.tag}_hold.parquet')
                if not frames:
                    log(f'hold-out {prefix}: no hold-out feed in these stores - no file')
                    continue
                pl.concat(frames).write_parquet(out.with_suffix('.tmp'))
                os.replace(out.with_suffix('.tmp'), out)
                hm = hold_metrics(frames, ref_m)
                res[f'hold_{prefix}'] = hm
                log(f'hold-out {prefix}: {json.dumps(hm)} -> {out.name}')
        if folds is not None and passed_gate:
            for t, st, f in zip(a.train, trs, folds):
                out = C.art(f'{cfg["arch"]}_{a.tag}_oof_{t}.parquet')
                fr = score_feeds(ema, st, np.flatnonzero(f != a.user_half), dev, 'off', a.workers, score_budget)
                fr.write_parquet(out.with_suffix('.tmp'))
                os.replace(out.with_suffix('.tmp'), out)
                log(f'out-of-fold {t}: {fr["feed_id"].n_unique()} feeds, {fr.height} rows -> {out.name}')
    C.art(f'result_{a.tag}.json').write_text(json.dumps({**vars(a), **res}, indent=1))
    ckpt_path.unlink(missing_ok=True)
    log(f'FINAL (ema) {json.dumps(last)}')
    log('done')
    return res


def export_e4(model, cfg, tag, dev, workers, budget, aged, log=print, val=None, kw=None, include_test=True):
    if cfg.get('arch') == 'duo':
        tower = cfg['tower']
        _export(model, {**tower, 'arch': 'duo'}, tag, dev, workers, budget, aged, log, val, kw, include_test)
        for suffix, net in (('a', model.a), ('b', model.b)):
            export_e4(net, tower, f'{tag}_{suffix}', dev, workers, budget, aged, log, val, kw, include_test)
        return
    if cfg.get('arch') == 'e5':
        for prefix, net in (('e5', model), ('e5c', Contour(model, 'collab')), ('e5j', Contour(model, 'content'))):
            _export(net, {**cfg, 'arch': prefix}, tag, dev, workers, budget, aged, log, val, kw, include_test)
        return
    _export(model, cfg, tag, dev, workers, budget, aged, log, val, kw, include_test)


def _export(model, cfg, tag, dev, workers, budget, aged, log=print, val=None, kw=None, include_test=True):
    if kw is None:
        kw = store_kwargs(cfg)
        kw['crosspop'] = bool(cfg.get('crosspop'))
        if cfg.get('future'):
            kw['future'] = True
        if cfg.get('offset'):
            kw['offset'] = cfg['offset']
        if cfg.get('pop_ages'):
            kw['pop_age'] = tuple(cfg['pop_ages'])
        if cfg.get('domain'):
            kw.update(domain='eval', dom_eval=cfg.get('dom_eval', 1.0))
        if cfg.get('xhist'):
            kw.update(xhist=cfg['xhist_name'], xlen=cfg['xhist'])
        if cfg.get('xcand'):
            kw['xcand'] = cfg['xcand_name']
    split_shifts = [('val', 0)]
    if include_test:
        split_shifts.append(('test', 0))
    if aged:
        split_shifts.extend((f'val_s{k}', k) for k in (2, 5))
    for split, shift in split_shifts:
        st = (
            val
            if split == 'val' and val is not None
            else E4Store(
                C.STORE / ('val' if shift else split),
                cfg['lmax'],
                eval_shift=shift,
                **kw,
            )
        )
        write_scores(
            model, tag, {split: st}, dev, log, workers, budget, prefix=cfg.get('arch', 'e4'), with_submission=False
        )
    if cfg.get('pop_ages'):
        for k in (4, 7):
            st = E4Store(C.STORE / 'val', cfg['lmax'], pop_k=k, **kw)
            write_scores(
                model,
                tag,
                {f'val_k{k}': st},
                dev,
                log,
                workers,
                budget,
                prefix=cfg.get('arch', 'e4'),
                with_submission=False,
            )
    elif (
        cfg.get('crosspop')
        and (C.STORE / AGE_META).exists()
        and all((C.STORE / 'val' / f'crosspop_k{k}{s}.npy').exists() for k in (4, 7) for s in ('', '_alt'))
    ):
        for k in (4, 7):
            st = E4Store(C.STORE / 'val', cfg['lmax'], pop_k=k, **{**kw, 'crosspop': True, 'pop_age': (2,)})
            write_scores(
                model,
                tag,
                {f'val_k{k}': st},
                dev,
                log,
                workers,
                budget,
                prefix=cfg.get('arch', 'e4'),
                with_submission=False,
            )


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
