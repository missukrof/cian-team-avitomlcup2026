from __future__ import annotations

import argparse
import copy
import functools
import json
import sys
import time

import numpy as np
import polars as pl
import torch

from . import common as C
from .infer import (
    autocast,
    frame,
    load_model,
    ordered_map,
    paired_ndcg,
    pick_device,
    save_model,
    score_store,
    store_kw,
    val_report,
    write_outputs,
)
from .model import IRS, Store, listwise_loss, production_order_loss, to_device
from .train import batches


DIRS = {
    'a2b': ('A', 'B', 'FORWARD in time: adapted on val-A, judged on the later val-B — the regime of the test'),
    'b2a': (
        'B',
        'A',
        'BACKWARD in time: adapted on val-B, judged on the earlier val-A — the mirror, not the test regime',
    ),
    'all': ('AB', None, 'adapted on ALL of val — the model for the test; nothing held out, no honest val number'),
}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='avito-ranker-v2 adapt', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        '--src', required=True, help='source model tag: artifacts/model_<src>.pt (the EMA weights of a run with --ema)'
    )
    ap.add_argument('--tag', required=True, help='tag of the adapted model and of its outputs')
    ap.add_argument('--mode', default='full', choices=['a2b', 'b2a', 'all', 'full'], help='full = a2b + b2a + all')
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--epochs', type=float, default=1.0, help='passes over the val part and the replay feeds')
    ap.add_argument('--budget', type=int, default=3000, help='candidate slots per batch (B x Mmax)')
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
        '--pos_dropout',
        type=float,
        default=None,
        help="share of replay candidates whose position term is zeroed (default: the source run's, else 0.3)",
    )
    ap.add_argument(
        '--aux',
        type=float,
        default=None,
        help="weight of the production-order loss on replay batches (default: the source run's, else 0.5 with an aux head)",
    )
    ap.add_argument(
        '--aux_depth',
        type=int,
        default=None,
        help="production-order steps for display positions < this (default: the source run's, else 30)",
    )
    ap.add_argument('--wd', type=float, default=0.01, help='AdamW weight decay')
    ap.add_argument(
        '--ema',
        type=float,
        default=0.0,
        help='EMA decay of the weights during adaptation (0 = off); the EMA is saved when on',
    )
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--amp', default='off', choices=['off', 'bf16'])
    ap.add_argument('--workers', type=int, default=4, help='threads assembling batches')
    ap.add_argument(
        '--score_test',
        action='store_true',
        help='all / full: score test with the model adapted on all val, write the checked submission',
    )
    return ap


def resolve_recipe(a, cfg: dict, log=print) -> tuple[str, list[str]]:
    p = C.ART / f'result_{a.src}.json'
    r = json.loads(p.read_text()) if p.exists() else None
    if a.pos_dropout is None:
        a.pos_dropout = float(r.get('pos_dropout') or 0.0) if r is not None else 0.3
    if a.aux is None:
        a.aux = float(r.get('aux') or 0.0) if r is not None else (0.5 if cfg.get('aux') else 0.0)
    if a.aux_depth is None:
        a.aux_depth = int(r.get('aux_depth') or 30) if r is not None else 30
    r, notes = r or {}, []
    if a.aux > 0 and not cfg.get('aux'):
        notes.append(f'--aux {a.aux} ignored: model_{a.src}.pt has no production-order head')
        a.aux = 0.0
    if r.get('teacher'):
        notes.append(
            f'the source run was distilled from teacher_{r["teacher"]} (w {r.get("kd")}): replay batches use the click loss only'
        )
    if r.get('syn'):
        notes.append('the source run trained on synthetic feeds too: none are replayed')
    if r.get('lam'):
        notes.append(
            f"the source run's click loss had a LambdaRank term (w {r['lam']}): the adaptation uses the listwise CE only"
        )
    if r.get('meta'):
        notes.append(
            f'the source run learned its train-feed weights on the labels of {r["meta"]}: a held-out half inside it is not '
            'unseen by the source model (the gain is paired, the absolute NDCG there is optimistic)'
        )
    for n in notes:
        log('note: ' + n)
    return (p.name if p.exists() else 'defaults (no result file of the source run)'), notes


def replay_sample(stores: list, days: int, n: int, seed: int) -> tuple[list[np.ndarray], list[int], int]:
    last = np.unique(np.concatenate([s.day for s in stores]))[-days:]
    pool = [np.flatnonzero(np.isin(s.day, last)) for s in stores]
    off = np.cumsum([0] + [len(p) for p in pool])
    pick = np.sort(np.random.default_rng(seed).choice(off[-1], min(n, off[-1]), replace=False))
    return (
        [p[pick[(pick >= off[i]) & (pick < off[i + 1])] - off[i]] for i, p in enumerate(pool)],
        [int(d) for d in last],
        int(off[-1]),
    )


def build_plan(va: Store, fit: np.ndarray, reps: list, rep_idx: list, budget: int, epochs: float, rng) -> list:
    plan, ep = [], 0
    while ep < epochs:
        part = []
        for st_i, (st, feeds) in enumerate([(va, fit)] + list(zip(reps, rep_idx))):
            if len(feeds):
                bl = batches(st, budget, rng, feeds=feeds)
                part += [(st_i, bb, ep) for bb in bl[: int(len(bl) * min(1.0, epochs - ep))]]
        plan += [part[i] for i in rng.permutation(len(part))]
        ep += 1
    return plan


def fetch(stores: list, held: np.ndarray | None, x: tuple) -> dict:
    st_i, idx, ep = x
    if st_i == 0:
        assert held is None or not held[idx].any(), 'a held-out val feed in a training batch'
    else:
        assert stores[st_i].is_train, 'replay batches must come from train stores'
    return stores[st_i].batch_np(idx, epoch=ep)


def click_ce(s: torch.Tensor, b: dict) -> torch.Tensor:
    return listwise_loss(s, b) if bool((b['tgt'].sum(-1) > 0).any()) else s.sum() * 0.0


def batch_loss(
    model: IRS,
    b: dict,
    replay: bool,
    aux: float = 0.0,
    aux_depth: int = 30,
    pos_dropout: float = 0.0,
    device=None,
    amp: str = 'off',
) -> torch.Tensor:
    dev = device if device is not None else b['tgt'].device
    with autocast(dev, amp):
        if not replay:
            s, ax = model(b, use_pos=False), None
        elif aux > 0 or pos_dropout > 0:
            if aux > 0:
                s0, ax = model(b, use_pos=False, return_aux=True)
            else:
                s0, ax = model(b, use_pos=False), None
            gpos = model.pos(b['pos']).squeeze(-1)
            if pos_dropout > 0:
                gpos = gpos * (torch.rand_like(gpos) >= pos_dropout)
            s = s0 + gpos
        else:
            s, ax = model(b, use_pos=True), None
    loss = click_ce(s.float(), b)
    if ax is not None:
        loss = loss + aux * production_order_loss(ax.float(), b['pos'], b['c_valid'], aux_depth)
    return loss


def adapt_step(
    model: IRS,
    b: dict,
    replay: bool,
    opt,
    sched,
    ema: IRS | None = None,
    ema_decay: float = 0.0,
    step: int = 1,
    **loss_kw,
) -> float:
    loss = batch_loss(model, b, replay, **loss_kw)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if ema is not None:
        dcy = min(ema_decay, (1 + step) / (10 + step))
        with torch.no_grad():
            for e, m in zip(ema.parameters(), model.parameters()):
                e.mul_(dcy).add_(m, alpha=1 - dcy)
    return float(loss.detach())


def adapt(
    src: IRS, va: Store, fit: np.ndarray, held: np.ndarray | None, reps: list, rep_idx: list, a, dev, log=print
) -> tuple[IRS, dict]:
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = copy.deepcopy(src).to(dev).train()
    ema = None
    if a.ema > 0:
        ema = copy.deepcopy(model)
        for p in ema.parameters():
            p.requires_grad_(False)
    stores = [va] + reps
    plan = build_plan(va, fit, reps, rep_idx, a.budget, a.epochs, rng)
    total = len(plan)
    if total == 0:
        raise SystemExit('no training batches: --epochs too small for the number of batches')
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    warm = max(1, int(round(0.05 * total)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm))
    kw = dict(aux=a.aux, aux_depth=a.aux_depth, pos_dropout=a.pos_dropout, device=dev, amp=a.amp)
    n_b, loss_sum = [0, 0], [0.0, 0.0]
    run, cnt = [0.0, 0.0], [0, 0]
    t0 = time.time()
    for step, (x, nb) in enumerate(zip(plan, ordered_map(functools.partial(fetch, stores, held), plan, a.workers)), 1):
        r = int(x[0] > 0)
        lv = adapt_step(model, to_device(nb, dev), bool(r), opt, sched, ema, a.ema, step, **kw)
        n_b[r] += 1
        loss_sum[r] += lv
        run[r] += lv
        cnt[r] += 1
        if step % max(1, total // 10) == 0 or step == total:
            shown = [f'{run[i] / cnt[i]:.4f}' if cnt[i] else '-' for i in (0, 1)]
            log(
                f'  step {step}/{total} loss val {shown[0]} replay {shown[1]} | {step / max(time.time() - t0, 1e-6):.1f} steps/s'
            )
            run, cnt = [0.0, 0.0], [0, 0]
    sec = time.time() - t0
    info = {
        'val_feeds': int(len(fit)),
        'replay_feeds': int(sum(len(i) for i in rep_idx)),
        'val_batches': n_b[0],
        'replay_batches': n_b[1],
        'steps': total,
        'warmup_steps': warm,
        'loss_val': round(loss_sum[0] / max(n_b[0], 1), 5),
        'loss_replay': round(loss_sum[1] / max(n_b[1], 1), 5) if n_b[1] else None,
        'sec_per_step': round(sec / total, 4),
    }
    return (ema if ema is not None else model), info


def main(argv=None) -> dict:
    a = parser().parse_args(argv)
    if a.tag == a.src:
        raise SystemExit('--tag must differ from --src (the source model would be overwritten)')
    if a.replay_feeds > 0 and not a.replay:
        raise SystemExit(
            '--replay_feeds > 0 needs --replay TAG (train stores to draw from); --replay_feeds 0 = no replay'
        )
    if a.epochs <= 0 or a.replay_days < 1:
        raise SystemExit('--epochs must be > 0 and --replay_days >= 1')
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f}s] {m}', flush=True)
    dev = pick_device(a.device)
    src, cfg = load_model(a.src, dev)
    if src.val_fit:
        raise SystemExit(
            f'model_{a.src}.pt was itself adapted on val labels (halves {src.val_fit}): a held-out estimate would be leaky'
        )
    recipe, notes = resolve_recipe(a, cfg, log)
    kw = store_kw(cfg)
    va = Store(C.STORE / 'val', cfg['lmax'], **kw)
    half_b = va.day >= C.VAL_B_DAY
    halves = {'A': ~half_b, 'B': half_b, 'AB': np.ones(va.n, bool)}
    modes = ['a2b', 'b2a', 'all'] if a.mode == 'full' else [a.mode]
    if a.mode != 'all' and not (half_b.any() and (~half_b).any()):
        raise SystemExit('the val store has feeds of one half only: only --mode all is possible')
    reps, rep_idx, days, pool = [], [], [], 0
    if a.replay_feeds > 0:
        for t in a.replay:
            st = Store(C.STORE / t, cfg['lmax'], **{**kw, 'seed': a.seed})
            if not st.is_train:
                raise SystemExit(f'--replay {t}: not a train store (replay must not touch val / test feeds)')
            reps.append(st)
        rep_idx, days, pool = replay_sample(reps, a.replay_days, a.replay_feeds, a.seed)
    log(
        f'model_{a.src}.pt {cfg} on {dev}; val feeds {va.n} (A {int((~half_b).sum())}, B {int(half_b.sum())}); lr {a.lr}, '
        f'epochs {a.epochs:g}, budget {a.budget}, pos_dropout {a.pos_dropout}, aux {a.aux} (depth {a.aux_depth}) [{recipe}], '
        f'EMA {a.ema or "off"}; replay '
        + (f'{sum(len(i) for i in rep_idx)} of {pool} feeds of days {days} in {len(reps)} stores' if reps else 'off')
    )
    S_src = score_store(src, va, dev, a.amp, a.workers)
    src_rep = val_report(va, S_src)
    log(f'source val NDCG {json.dumps(src_rep)}')
    out = {
        **vars(a),
        'device_used': str(dev),
        'recipe_from': recipe,
        'notes': notes,
        'cfg': cfg,
        'source_val': src_rep,
        'replay_day_list': days,
        'replay_pool': pool,
        'runs': {},
    }
    dump = lambda: C.art(f'result_{a.tag}.json').write_text(json.dumps(out, indent=1))
    S, model = {}, None
    for name in modes:
        fit_h, held_h, label = DIRS[name]
        log(f'{name}: {label}')
        model, info = adapt(
            src, va, np.flatnonzero(halves[fit_h]), halves[held_h] if held_h else None, reps, rep_idx, a, dev, log
        )
        S[name] = score_store(model, va, dev, a.amp, a.workers)
        res = {'direction': label, 'fit': fit_h, 'held_out': held_h, **info}
        if held_h:
            st = paired_ndcg(va, S[name], S_src, halves[held_h])
            assert st['base'] == src_rep[held_h], (
                f'source NDCG on val-{held_h}: {st["base"]} here, {src_rep[held_h]} by val_report'
            )
            res.update(
                held_feeds=st['feeds'],
                held_feeds_with_clicks=st['feeds_with_clicks'],
                ndcg_source=st['base'],
                ndcg_adapted=st['new'],
                gain=st['gain'],
                se=st['se'],
                changed=st['changed'],
            )
            log(
                f'{name}: val-{held_h} source {st["base"]:.5f} -> adapted {st["new"]:.5f}, gain {st["gain"]:+.5f} ± {st["se"]:.5f} '
                f'(NDCG changed on {100 * st["changed"]:.1f}% of {st["feeds"]} feeds)'
            )
        else:
            res['in_sample_val'] = val_report(va, S[name])
            log(f'{name}: in-sample val NDCG {json.dumps(res["in_sample_val"])} (not an estimate)')
        out['runs'][name] = res
        mark = {'adapt': {'src': a.src, 'mode': name, 'fit': fit_h}}
        if name == 'all':
            save_model(model, cfg, C.art(f'model_{a.tag}.pt'), mark)
        elif a.mode != 'full':
            save_model(model, cfg, C.art(f'model_{a.tag}_{name}.pt'), mark)
            sel = np.repeat(halves[held_h], va.M)
            frame(va, S[name]).filter(pl.Series(sel)).write_parquet(C.art(f'v2_{a.tag}_val_{held_h}.parquet'))
            log(f'{name}: model_{a.tag}_{name}.pt, v2_{a.tag}_val_{held_h}.parquet (held-out half only)')
        if a.mode == 'full' and name == 'b2a':
            oof = np.where(np.repeat(half_b, va.M), S['a2b'], S['b2a'])
            frame(va, oof).write_parquet(C.art(f'v2_{a.tag}_val.parquet'))
            fw, bw = out['runs']['a2b'], out['runs']['b2a']
            out.update(
                A=bw['ndcg_adapted'],
                B=fw['ndcg_adapted'],
                mean=round((bw['ndcg_adapted'] + fw['ndcg_adapted']) / 2, 5),
                gain_mean=round((fw['gain'] + bw['gain']) / 2, 6),
                se_mean=round(float(np.hypot(fw['se'], bw['se'])) / 2, 6),
            )
            log(
                f'out-of-fold val -> v2_{a.tag}_val.parquet: A {out["A"]:.5f}, B {out["B"]:.5f}; gain forward (a2b) {fw["gain"]:+.5f} '
                f'± {fw["se"]:.5f}, backward (b2a) {bw["gain"]:+.5f} ± {bw["se"]:.5f}, mean {out["gain_mean"]:+.5f} ± {out["se_mean"]:.5f}'
            )
        dump()
    if 'all' in modes:
        log(f'model_{a.tag}.pt (adapted on all val)')
        if a.score_test:
            write_outputs(
                model, a.tag, {'test': Store(C.STORE / 'test', cfg['lmax'], **kw)}, dev, a.amp, log, a.workers
            )
    elif a.score_test:
        log('--score_test ignored: the test is scored only by the model adapted on all val (--mode all / full)')
    log('done')
    return out


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
