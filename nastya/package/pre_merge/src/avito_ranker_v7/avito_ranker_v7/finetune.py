from __future__ import annotations

import argparse
import copy
import functools
import json
import re
import sys
import time

import numpy as np
import polars as pl
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.infer import autocast, frame, ordered_map, paired_ndcg, pick_device, val_report, write_submission
from avito_ranker_v2.model import Store, production_order_loss, store_kwargs, to_device, unit

from . import train as T
from .model import HCR, make_mask, ssl_terms


DIRS = {
    'a2b': ('A', 'B', 'FORWARD in time: fitted on val-A, judged on the later val-B - the regime of the test'),
    'b2a': (
        'B',
        'A',
        'BACKWARD in time: fitted on val-B, judged on the earlier val-A - the mirror, not the test regime',
    ),
    'all': ('AB', None, 'fitted on ALL of val - the model for the test; nothing held out, no honest val number'),
}

RECIPE = (
    ('ssl_w', float),
    ('ssl_cls', float),
    ('mask_p', float),
    ('mask_rate', float),
    ('span_p', float),
    ('span_max', int),
    ('aux', float),
    ('aux_depth', int),
    ('pos_dropout', float),
)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='python -m avito_ranker_v7.finetune',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        '--src', required=True, help='source model tag: artifacts/model_<src>.pt (a snapshot, e.g. h7_s0_c3)'
    )
    ap.add_argument('--tag', required=True, help='tag of the outputs')
    ap.add_argument('--mode', default='full', choices=['a2b', 'b2a', 'all', 'full'], help='full = a2b + b2a + all')
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--epochs', type=float, default=1.0, help='passes over the val part and the replay feeds')
    ap.add_argument('--budget', type=int, default=24000, help='tokens per batch: feeds x (1 + Lmax + Mmax)')
    ap.add_argument('--max_b', type=int, default=32, help='feeds per batch at most')
    ap.add_argument(
        '--replay', action='append', default=None, help='train store tag to draw replay feeds from (repeat)'
    )
    ap.add_argument(
        '--replay_feeds', type=int, default=30000, help='replay feeds drawn from the --replay stores (0 = no replay)'
    )
    ap.add_argument(
        '--replay_days', type=int, default=3, help='replay only feeds of the last N distinct train days of those stores'
    )
    ap.add_argument(
        '--val_shifts',
        default='0',
        help='comma list of statistics shifts (days) for the val batches, one drawn per batch; 0 = the real staleness',
    )
    ap.add_argument(
        '--shift_eval',
        type=int,
        default=0,
        help='K > 0: also judge the held-out half with the statistics shifted by K days (4 = the staleness of the test)',
    )
    for k, tp in RECIPE:
        ap.add_argument(
            f'--{k}',
            type=tp,
            default=None,
            help="default: the source run's value (result_<run>.json), else the trainer's",
        )
    ap.add_argument('--ema', type=float, default=0.0, help='EMA decay of the weights during the fine-tuning (0 = off)')
    ap.add_argument('--seed', type=int, default=0, help='order of the feeds, replay sample, masks')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--amp', default='off', choices=['off', 'bf16'])
    ap.add_argument('--workers', type=int, default=4, help='threads assembling batches')
    ap.add_argument('--score_test', action='store_true', help='all / full: score test with the model fitted on all val')
    return ap


def load_src(tag: str, device) -> tuple[HCR, dict]:
    """the source snapshot; a model that was itself fitted on val labels is refused (its held-out estimate would be leaky)"""
    obj = torch.load(C.ART / f'model_{tag}.pt', map_location='cpu', weights_only=False)
    if obj.get('adapt'):
        raise SystemExit(
            f'model_{tag}.pt was itself fitted on val labels ({obj["adapt"]}): a held-out estimate would be leaky'
        )
    model = HCR.from_cfg(obj['cfg'])
    model.load_state_dict(obj['state'])
    return model.to(device), obj['cfg']


def resolve_recipe(a, cfg: dict, log=print) -> str:
    """fill the RECIPE arguments left open: the batches should look like the source run's training batches, so the values come
    from result_<run>.json (run = the source tag without its _c<k> snapshot suffix) when it exists, else from the trainer's
    defaults. A model without the aux head gets --aux 0. Returns where the values came from."""
    run = re.sub(r'_c\d+$', '', a.src)
    p = C.ART / f'result_{run}.json'
    r = json.loads(p.read_text()) if p.exists() else {}
    dflt = vars(T.parser().parse_args(['--train', 'x']))
    for k, tp in RECIPE:
        if getattr(a, k) is None:
            setattr(a, k, tp(r[k]) if r.get(k) is not None else tp(dflt[k]))
    if a.aux > 0 and not cfg.get('aux'):
        log(f'note: --aux {a.aux} ignored - model_{a.src}.pt has no production-order head')
        a.aux = 0.0
    if r.get('teacher'):
        log(f'note: the source run was distilled from teacher_{r["teacher"]}: the fine-tuning uses the click loss only')
    return p.name if r else "the trainer's defaults (no result file of the source run yet)"


def replay_sample(stores: list, days: int, n: int, seed: int) -> tuple[list[np.ndarray], list[int], int]:
    """(feed indices per store, the days used, size of the pool): n feeds drawn without replacement (all, if the pool is smaller)
    from the feeds of the last `days` distinct Moscow days present in the stores - the train feeds closest in time to val / test"""
    last = np.unique(np.concatenate([s.day for s in stores]))[-days:]
    pool = [np.flatnonzero(np.isin(s.day, last)) for s in stores]
    off = np.cumsum([0] + [len(p) for p in pool])
    pick = np.sort(np.random.default_rng(seed).choice(off[-1], min(n, off[-1]), replace=False))
    return (
        [p[pick[(pick >= off[i]) & (pick < off[i + 1])] - off[i]] for i, p in enumerate(pool)],
        [int(d) for d in last],
        int(off[-1]),
    )


def build_plan(vas: list, fit: np.ndarray, reps: list, rep_idx: list, a, rng) -> list:
    """[(kind, store index, feed indices, epoch)] in training order. kind 0 = a val batch of the feeds `fit` (store index = which
    of the val stores `vas`, i.e. which statistics shift - drawn per batch), kind 1 = a replay batch of train store `store index`.
    Every epoch is the batches of all of them shuffled together (a last fractional epoch takes that share of each part)."""
    plan, ep = [], 0
    while ep < a.epochs:
        share = min(1.0, a.epochs - ep)
        part = []
        if len(fit):
            bl = T.plan_batches(vas[0], a.budget, rng, feeds=fit, max_b=a.max_b)
            part += [(0, int(rng.integers(len(vas))), bb, ep) for bb in bl[: int(len(bl) * share)]]
        for i, (st, feeds) in enumerate(zip(reps, rep_idx)):
            if len(feeds):
                bl = T.plan_batches(st, a.budget, rng, feeds=feeds, max_b=a.max_b)
                part += [(1, i, bb, ep) for bb in bl[: int(len(bl) * share)]]
        plan += [part[i] for i in rng.permutation(len(part))]
        ep += 1
    return plan


def fetch(vas: list, reps: list, held: np.ndarray | None, x: tuple) -> dict:
    """numpy batch of the plan entry x. THE guard of the protocol: every training batch passes here, and a val batch that
    contains a feed of the held-out half (boolean mask `held` over val feeds) stops the run - the held-out NDCG is honest only if
    the fine-tuned model never saw those labels."""
    kind, i, idx, ep = x
    if kind == 0:
        assert held is None or not held[idx].any(), 'a held-out val feed in a training batch'
        return vas[i].batch_np(idx, epoch=ep)
    assert reps[i].is_train, 'replay batches must come from train stores'
    return reps[i].batch_np(idx, epoch=ep)


def batch_loss(model: HCR, b: dict, replay: bool, a, gen, dev) -> tuple[torch.Tensor, torch.Tensor]:
    """(loss, click term) of one batch - the trainer's ranking step without a teacher.
    val batch (replay False): listwise CE of the position-free score - val was displayed in random order, so the position term and
    the production-order head have nothing to learn there and get no gradient.
    replay batch: listwise CE of the position-free score + the position term (zeroed for a share pos_dropout of the candidates),
    + aux * production-order loss of the aux head.
    Both: with self-supervision on, the histories of a share mask_p of the feeds are masked (the ranker sees the masked history, as
    in training) and the masked events are predicted (ssl_w * InfoNCE + ssl_cls * (category + type))."""
    cv = b['c_valid']
    mask = None
    if (a.ssl_w > 0 or a.ssl_cls > 0) and a.mask_p > 0:
        he = unit(b['h_emb']) * b['h_valid'].unsqueeze(-1)
        mask = make_mask(b['h_any'], he, a.mask_p, a.mask_rate, a.span_p, a.span_max, gen)
    with autocast(dev, a.amp):
        s0, aux, H = model(b, use_pos=False, return_aux=True, mask=mask, return_enc=True)
        s = s0
        if replay:
            gpos = model.pos(b['pos']).squeeze(-1)
            if a.pos_dropout > 0:
                gpos = gpos * (torch.rand(gpos.shape, device=dev, generator=gen) >= a.pos_dropout)
            s = s0 + gpos
        click = T.safe_listwise(s.float(), b)
        loss = click
        if replay and a.aux > 0 and aux is not None:
            loss = loss + a.aux * production_order_loss(aux.float(), b['pos'], cv, a.aux_depth)
        if mask is not None:
            t = ssl_terms(model, H, b, mask, gen=gen)
            loss = loss + a.ssl_w * t['nce'] + a.ssl_cls * (t['cat'] + t['typ'])
    return loss, click


def finetune(
    src: HCR, vas: list, fit: np.ndarray, held: np.ndarray | None, reps: list, rep_idx: list, a, dev, log=print
) -> tuple[HCR, dict]:
    """One run from the source weights: fit = val feed indices to train on, held = boolean mask of the val feeds that must not be
    seen (None: nothing held out). Returns (the fine-tuned model - the EMA when --ema is on, counts of the run)."""
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = copy.deepcopy(src).to(dev).train()
    ema = None
    if a.ema > 0:
        ema = copy.deepcopy(model)
        for p in ema.parameters():
            p.requires_grad_(False)
    plan = build_plan(vas, fit, reps, rep_idx, a, rng)
    total = len(plan)
    if total == 0:
        raise SystemExit('no training batches: --epochs too small for the number of batches')
    opt = T.make_opt(model, a.lr, a.wd)
    warm = max(1, int(round(0.05 * total)))
    m_par, e_par = list(model.parameters()), (list(ema.parameters()) if ema is not None else None)
    gen = torch.Generator(device=dev)
    skipped: list = []
    n_b, tot = [0, 0], [0.0, 0.0]
    run, cnt = [0.0, 0.0], [0, 0]
    t0 = time.time()
    feed = ordered_map(functools.partial(fetch, vas, reps, held), plan, a.workers)
    for step, (x, nb) in enumerate(zip(plan, feed), 1):
        b = to_device(nb, dev)
        gen.manual_seed(a.seed * 1000003 + 700000000 + step)
        for g in opt.param_groups:
            g['lr'] = a.lr * min(1.0, step / warm)
        loss, click = batch_loss(model, b, bool(x[0]), a, gen, dev)
        if T.guarded_step(loss, opt, m_par, skipped, step, log):
            if ema is not None:
                T.ema_update(e_par, m_par, a.ema, step)
            k, v = int(x[0]), float(click.detach())
            n_b[k] += 1
            tot[k] += v
            run[k] += v
            cnt[k] += 1
        if step % max(1, total // 10) == 0 or step == total:
            shown = [f'{run[i] / cnt[i]:.4f}' if cnt[i] else '-' for i in (0, 1)]
            log(
                f'  step {step}/{total} click loss val {shown[0]} replay {shown[1]} | {step / max(time.time() - t0, 1e-6):.1f} steps/s'
            )
            run, cnt = [0.0, 0.0], [0, 0]
    feed.close()
    info = {
        'val_feeds': int(len(fit)),
        'replay_feeds': int(sum(len(i) for i in rep_idx)),
        'val_batches': n_b[0],
        'replay_batches': n_b[1],
        'steps': total,
        'warmup_steps': warm,
        'skipped_updates': skipped,
        'loss_val': round(tot[0] / max(n_b[0], 1), 5),
        'loss_replay': round(tot[1] / n_b[1], 5) if n_b[1] else None,
        'sec_per_step': round((time.time() - t0) / total, 4),
    }
    return (ema if ema is not None else model), info


def save_model(model: HCR, cfg: dict, path, mark: dict) -> None:
    """the trainer's file format + the mark of the val halves the model was fitted on (load_src refuses such a source)"""
    torch.save({'state': model.state_dict(), 'cfg': cfg, 'adapt': mark}, path)


def main(argv=None) -> dict:
    a = parser().parse_args(argv)
    if a.tag == a.src:
        raise SystemExit('--tag must differ from --src')
    if a.replay_feeds > 0 and not a.replay:
        raise SystemExit(
            '--replay_feeds > 0 needs --replay TAG (train stores to draw from); --replay_feeds 0 = no replay'
        )
    if a.epochs <= 0 or a.replay_days < 1 or a.max_b < 1:
        raise SystemExit('--epochs must be > 0, --replay_days and --max_b >= 1')
    try:
        shifts = sorted({int(x) for x in a.val_shifts.split(',') if x.strip() != ''})
    except ValueError:
        raise SystemExit(f'--val_shifts {a.val_shifts!r}: a comma list of whole days, e.g. 0,2,4')
    if not shifts or min(shifts) < 0 or a.shift_eval < 0:
        raise SystemExit('--val_shifts / --shift_eval: non-negative days')
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    dev = pick_device(a.device)
    src, cfg = load_src(a.src, dev)
    if (max(shifts) > 0 or a.shift_eval > 0) and not cfg.get('stats'):
        raise SystemExit(
            '--val_shifts / --shift_eval need a model that reads the item statistics (trained with --stats)'
        )
    recipe = resolve_recipe(a, cfg, log)
    kw = store_kwargs(cfg)
    val_store = lambda k: Store(C.STORE / 'val', cfg['lmax'], **kw, **({'eval_shift': k} if k else {}))
    va = val_store(0)
    by_shift = {0: va, **{k: val_store(k) for k in shifts if k}}
    vas = [by_shift[k] for k in shifts]
    half_b = va.day >= C.VAL_B_DAY
    halves = {'A': ~half_b, 'B': half_b, 'AB': np.ones(va.n, bool)}
    modes = ['a2b', 'b2a', 'all'] if a.mode == 'full' else [a.mode]
    if a.mode != 'all' and not (half_b.any() and (~half_b).any()):
        raise SystemExit('the val store has feeds of one half only: only --mode all is possible')
    reps, rep_idx, days, pool = [], [], [], 0
    if a.replay_feeds > 0:
        for t in a.replay:
            st = Store(C.STORE / t, cfg['lmax'], seed=a.seed, **kw)
            if not st.is_train:
                raise SystemExit(f'--replay {t}: not a train store (replay must not touch val / test feeds)')
            reps.append(st)
        rep_idx, days, pool = replay_sample(reps, a.replay_days, a.replay_feeds, a.seed)
    ssl_on = (a.ssl_w > 0 or a.ssl_cls > 0) and a.mask_p > 0
    log(
        f'model_{a.src}.pt (d {cfg["d"]}, {cfg["enc"]}+{cfg["dec"]} blocks) on {dev}, amp {a.amp}; val feeds {va.n} '
        f'(A {int((~half_b).sum())}, B {int(half_b.sum())}); lr {a.lr}, epochs {a.epochs:g}, <= {a.max_b} feeds per batch, '
        f'statistics shifts of the val batches {shifts}; '
        + (
            f'masking {a.mask_p} / self-supervision {a.ssl_w} + {a.ssl_cls}'
            if ssl_on
            else 'no masking, no self-supervision'
        )
        + f', aux {a.aux}, pos_dropout {a.pos_dropout} [{recipe}]; replay '
        + (f'{sum(len(i) for i in rep_idx)} of {pool} feeds of days {days} in {len(reps)} stores' if reps else 'off')
    )
    S_src = T.score_store(src, va, dev, a.amp, a.workers)
    src_rep = val_report(va, S_src)
    log(f'source val NDCG {json.dumps(src_rep)}')
    va_sh = S_src_sh = None
    if a.shift_eval:
        va_sh = by_shift.get(a.shift_eval) or val_store(a.shift_eval)
        S_src_sh = T.score_store(src, va_sh, dev, a.amp, a.workers)
        changed = float((np.abs(S_src_sh - S_src) > 1e-6).mean())
        log(
            f'source val NDCG with the statistics shifted by {a.shift_eval} days {json.dumps(val_report(va_sh, S_src_sh))} '
            f'(the score changes on {100 * changed:.1f}% of the candidates)'
        )
    out = {
        **vars(a),
        'device_used': str(dev),
        'recipe_from': recipe,
        'cfg': cfg,
        'source_val': src_rep,
        'val_shift_list': shifts,
        'replay_day_list': days,
        'replay_pool': pool,
        'runs': {},
    }
    dump = lambda: C.art(f'result_{a.tag}.json').write_text(json.dumps(out, indent=1))
    S, S_sh, model = {}, {}, None
    for name in modes:
        fit_h, held_h, label = DIRS[name]
        log(f'{name}: {label}')
        model, info = finetune(
            src, vas, np.flatnonzero(halves[fit_h]), halves[held_h] if held_h else None, reps, rep_idx, a, dev, log
        )
        S[name] = T.score_store(model, va, dev, a.amp, a.workers)
        res = {'direction': label, 'fit': fit_h, 'held_out': held_h, **info}
        if held_h:
            st = paired_ndcg(va, S[name], S_src, halves[held_h])
            assert st['base'] == src_rep[held_h], (
                f'source NDCG on val-{held_h}: {st["base"]} here, {src_rep[held_h]} by val_report'
            )
            res.update(
                held_feeds=st['feeds'],
                ndcg_source=st['base'],
                ndcg_tuned=st['new'],
                gain=st['gain'],
                se=st['se'],
                changed=st['changed'],
            )
            log(
                f'{name}: val-{held_h} source {st["base"]:.5f} -> fine-tuned {st["new"]:.5f}, gain {st["gain"]:+.5f} ± {st["se"]:.5f} '
                f'(NDCG changed on {100 * st["changed"]:.1f}% of {st["feeds"]} feeds)'
            )
            if a.shift_eval:
                S_sh[name] = T.score_store(model, va_sh, dev, a.amp, a.workers)
                sh = paired_ndcg(va_sh, S_sh[name], S_src_sh, halves[held_h])
                res['shifted'] = {
                    'days': a.shift_eval,
                    'ndcg_source': sh['base'],
                    'ndcg_tuned': sh['new'],
                    'gain': sh['gain'],
                    'se': sh['se'],
                }
                log(
                    f'{name}: the same with the statistics shifted by {a.shift_eval} days: {sh["base"]:.5f} -> {sh["new"]:.5f}, '
                    f'gain {sh["gain"]:+.5f} ± {sh["se"]:.5f}'
                )
        else:
            res['in_sample_val'] = val_report(va, S[name])
            log(f'{name}: in-sample val NDCG {json.dumps(res["in_sample_val"])} (not an estimate)')
        out['runs'][name] = res
        mark = {'src': a.src, 'mode': name, 'fit': fit_h}
        if name == 'all':
            save_model(model, cfg, C.art(f'model_{a.tag}_allval.pt'), mark)
        elif a.mode != 'full':
            save_model(model, cfg, C.art(f'model_{a.tag}_{name}.pt'), mark)
            sel = np.repeat(halves[held_h], va.M)
            frame(va, S[name]).filter(pl.Series(sel)).write_parquet(C.art(f'v7_{a.tag}_val_{held_h}.parquet'))
            log(f'{name}: model_{a.tag}_{name}.pt, v7_{a.tag}_val_{held_h}.parquet (held-out half only)')
        if a.mode == 'full' and name == 'b2a':
            rows_b = np.repeat(half_b, va.M)
            frame(va, np.where(rows_b, S['a2b'], S['b2a'])).write_parquet(C.art(f'v7_{a.tag}_val.parquet'))
            fw, bw = out['runs']['a2b'], out['runs']['b2a']
            out.update(
                A=bw['ndcg_tuned'],
                B=fw['ndcg_tuned'],
                mean=round((bw['ndcg_tuned'] + fw['ndcg_tuned']) / 2, 5),
                gain_mean=round((fw['gain'] + bw['gain']) / 2, 6),
                se_mean=round(float(np.hypot(fw['se'], bw['se'])) / 2, 6),
            )
            log(
                f'out-of-fold val -> v7_{a.tag}_val.parquet: A {out["A"]:.5f}, B {out["B"]:.5f}, mean {out["mean"]:.5f}; gain forward '
                f'(a2b) {fw["gain"]:+.5f} ± {fw["se"]:.5f}, backward (b2a) {bw["gain"]:+.5f} ± {bw["se"]:.5f}, mean '
                f'{out["gain_mean"]:+.5f} ± {out["se_mean"]:.5f}'
            )
            if a.shift_eval:
                frame(va_sh, np.where(rows_b, S_sh['a2b'], S_sh['b2a'])).write_parquet(
                    C.art(f'v7_{a.tag}_val_shift{a.shift_eval}.parquet')
                )
                out['gain_mean_shifted'] = round((fw['shifted']['gain'] + bw['shifted']['gain']) / 2, 6)
                log(
                    f'out-of-fold val with the statistics shifted by {a.shift_eval} days -> v7_{a.tag}_val_shift{a.shift_eval}.parquet: '
                    f'mean gain {out["gain_mean_shifted"]:+.5f}'
                )
        dump()
    if 'all' in modes:
        log(f'model_{a.tag}_allval.pt (fitted on all val)')
        if a.score_test:
            te = Store(C.STORE / 'test', cfg['lmax'], **kw)
            fr = frame(te, T.score_store(model, te, dev, a.amp, a.workers))
            fr.write_parquet(C.art(f'v7_{a.tag}_test.parquet'))
            write_submission(fr, C.art(f'sub_v7_{a.tag}.parquet'))
            log(f'test: {fr.height} rows -> v7_{a.tag}_test.parquet, sub_v7_{a.tag}.parquet')
    elif a.score_test:
        log('--score_test ignored: the test is scored only by the model fitted on all val (--mode all / full)')
    log('done')
    return out


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
