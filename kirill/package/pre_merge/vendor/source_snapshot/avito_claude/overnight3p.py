"""fable copy of overnight2.py for fable_train_nn_v11.py: --cut SHARE (next-k targets from a random cut depth) and
--cut-ssl-only (apply it only in the SSL-only batches of --ssl-extra). With --cut 0 identical to overnight2.py.

Overnight training (v10 model: contrastive next-event SSL, optional val/test history batches) of the unified transformer with item stats and a DCN-v2 head: SGDR cycles, snapshots, resumable.

python overnight.py --run night_dcn [--init runs/u7_d384_l6_stats_dcn/model.pt] [--cycles 4]
Each cycle is one epoch of cosine decay with a warm restart; the peak learning rate shrinks by --peak-decay per cycle.
At the end of every cycle the EMA weights are saved as a snapshot with val/test scores.
A checkpoint (model, EMA, optimizer, scaler, position) is written every --ckpt-every optimizer steps; --resume continues
from it. Non-finite losses are skipped; after --max-bad consecutive ones the run rolls back to the checkpoint and halves
the learning rate.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import fable_train_nn_v11 as T

RUNS = os.path.expanduser("~/avito_claude/runs")


class ResumableBatches(T.Batches):
    def __init__(self, sp, batch, maxc, seed, epoch, start, feeds=None):
        super().__init__(sp, batch, maxc, seed, True, epoch)
        self.start, self.feeds = start, feeds

    def plan(self):
        """Chunks of 256 batches sorted by candidate count, then groups of 1024 feeds sorted by history length:
        95% of padded tokens are real instead of 78% with candidate-only sorting."""
        rng = np.random.default_rng(self.seed + self.epoch)
        order = (
            rng.permutation(len(self.sp))
            if self.feeds is None
            else rng.permutation(self.feeds)
        )
        n = len(order)
        nc, nh = np.minimum(self.sp.n_cand, self.maxc), self.sp.n_hist
        parts = []
        for s in range(0, n, self.batch * 256):
            c = order[s : s + self.batch * 256]
            c = c[np.argsort(nc[c], kind="stable")]
            for g in range(0, len(c), 1024):
                gg = c[g : g + 1024]
                parts.append(gg[np.argsort(nh[gg], kind="stable")])
        order = np.concatenate(parts)
        batches = [order[s : s + self.batch] for s in range(0, n, self.batch)]
        return [batches[i] for i in rng.permutation(len(batches))]

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = np.random.default_rng(
            self.seed * 1000 + wid + 7 * self.epoch + 13 * self.start
        )
        for k, b in enumerate(self.plan()):
            if k >= self.start and k % nw == wid:
                yield {
                    k2: torch.from_numpy(v)
                    for k2, v in T.make_batch(self.sp, b, self.maxc, rng).items()
                }


def lr_at(step, steps_per_cycle, peak0, decay, warmup, floor=0.05):
    c = step // steps_per_cycle
    s = step % steps_per_cycle
    peak = peak0 * decay**c
    if s < warmup:
        return peak * (s + 1) / warmup
    t = (s - warmup) / max(1, steps_per_cycle - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t)))


def save_ckpt(path, model, ema, opt, scaler, state, shared=True):
    tmp = path + ".tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "state": state,
        },
        tmp,
    )
    os.replace(tmp, path)
    if not shared:
        return
    shared = os.path.join(os.environ.get("SHARED", "shared"), "kirill/avito_night2/runs")
    os.makedirs(shared, exist_ok=True)
    os.system(
        f"cp {path} {shared}/ckpt.pt.tmp && mv {shared}/ckpt.pt.tmp {shared}/ckpt.pt &"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument(
        "--rank-w",
        type=float,
        default=1.0,
        help="weight of the ranking loss (0 = self-supervised pretraining only)",
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--peak", type=float, default=3e-4)
    ap.add_argument("--peak-decay", type=float, default=0.7)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--micro", type=int, default=64)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--maxc", type=int, default=384)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bce", type=float, default=0.1)
    ap.add_argument("--ckpt-every", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=6000)
    ap.add_argument("--max-bad", type=int, default=50)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--amp", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument(
        "--mlm",
        type=float,
        default=0.3,
        help="weight of masked history-event reconstruction (0 = off)",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="40-step cycles to test checkpoints, snapshots and resume",
    )
    ap.add_argument(
        "--cycle-steps",
        type=int,
        default=0,
        help="optimizer steps per cycle (0 = one epoch)",
    )
    ap.add_argument(
        "--train-stats",
        default="c_stats.npy",
        help="item-stats file for train rows, e.g. c_stats_lag.npy",
    )
    ap.add_argument(
        "--train-from-day",
        type=float,
        default=0.0,
        help="train only on feeds at least this many days after the first train feed",
    )
    ap.add_argument(
        "--local-only",
        action="store_true",
        help="no copies to shared and no after_snapshot blends (screens)",
    )
    ap.add_argument(
        "--nce",
        type=float,
        default=0.0,
        help="weight of in-batch InfoNCE on masked history events",
    )
    ap.add_argument(
        "--span",
        type=float,
        default=0.0,
        help="share of sequences whose 1-8 most recent events are masked",
    )
    ap.add_argument(
        "--ssl-extra",
        default="",
        help="splits whose histories add SSL-only batches, e.g. val,test",
    )
    ap.add_argument(
        "--ssl-every",
        type=int,
        default=4,
        help="one SSL-only batch per this many train micro-batches",
    )
    ap.add_argument(
        "--cut",
        type=float,
        default=0.0,
        help="share of sequences with next-k targets from a random cut depth d~U{0..64}, k~U{1..16}",
    )
    ap.add_argument(
        "--cut-ssl-only",
        action="store_true",
        help="apply --cut only in SSL-only batches (val/test histories), not in train batches",
    )
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    args = ap.parse_args()

    run = f"{RUNS}/{args.run}"
    os.makedirs(f"{run}/snapshots", exist_ok=True)
    ckpt_path = f"{run}/ckpt.pt"
    log = open(f"{run}/train.jsonl", "a")

    def say(**kw):
        kw["time"] = time.strftime("%H:%M:%S")
        log.write(json.dumps(kw) + "\n")
        log.flush()
        print(json.dumps(kw), flush=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    amp_dtype = torch.float16 if args.amp == "fp16" else torch.bfloat16
    cfg = dict(
        arch="unified",
        d=args.d,
        heads=args.heads,
        layers=args.layers,
        dropout=0.1,
        stats=True,
        head="dcn",
        attn_dropout=0.0,
        mlm=args.mlm,
        nce=args.nce,
        span=args.span,
        cut=args.cut,
        cut_ssl_only=args.cut_ssl_only,
    )
    json.dump({**cfg, **vars(args)}, open(f"{run}/config.json", "w"), indent=1)
    tr, va, te = T.Split("train", True), T.Split("val", True), T.Split("test", True)
    if args.train_stats != "c_stats.npy":
        tr.st = np.load(f"{T.PACK}/train/{args.train_stats}", mmap_mode="r")
    model = T.build_model(cfg).to(dev)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999)
    )
    decay = [
        p for n, p in model.named_parameters() if p.ndim >= 2 and "pos_bias" not in n
    ]
    nodecay = [
        p
        for n, p in model.named_parameters()
        if not (p.ndim >= 2 and "pos_bias" not in n)
    ]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 1e-4},
            {"params": nodecay, "weight_decay": 0.0},
        ],
        lr=args.peak,
        betas=(0.9, 0.98),
        fused=True,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp == "fp16", init_scale=2.0**12)
    feeds = None
    if args.train_from_day:
        fts = np.asarray(tr.a["timestamp"]).astype(np.int64)
        feeds = np.flatnonzero(fts >= fts.min() + args.train_from_day * 86400)
    steps_per_cycle = math.ceil(
        (len(tr) if feeds is None else len(feeds)) / (args.micro * args.accum)
    )
    if args.smoke:
        steps_per_cycle, args.ckpt_every, args.warmup = 40, 30, 10
    if args.cycle_steps:
        steps_per_cycle = args.cycle_steps
    total = steps_per_cycle * args.cycles
    state = {"step": 0, "lr_scale": 1.0, "snapshots": []}

    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        say(event="resumed", step=state["step"], lr_scale=state["lr_scale"])
    elif args.init:
        sd = torch.load(args.init, map_location=dev, weights_only=False)["state_dict"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        ema.module.load_state_dict(model.state_dict())
        say(
            event="init",
            src=args.init,
            missing=len(missing),
            unexpected=len(unexpected),
        )
    say(
        event="start",
        steps_per_cycle=steps_per_cycle,
        total=total,
        params=sum(p.numel() for p in model.parameters()),
    )

    def snapshot(cycle):
        ev = ema.module
        vs = T.predict(ev, va, dev)
        m, _ = T.evaluate(va, vs)
        ts = T.predict(ev, te, dev)
        d = f"{run}/snapshots/c{cycle}"
        os.makedirs(d, exist_ok=True)
        torch.save(
            {"state_dict": ev.state_dict(), "args": cfg, "step": state["step"]},
            f"{d}/model.pt",
        )
        np.save(f"{d}/val_scores.npy", vs)
        np.save(f"{d}/test_scores.npy", ts)
        state["snapshots"].append({"cycle": cycle, "step": state["step"], **m})
        say(event="snapshot", cycle=cycle, **m)
        if not args.local_only:
            os.system(
                f"bash ~/avito_claude/after_snapshot.sh {args.run} {cycle} >> ~/avito_claude/logs/after_snapshot.log 2>&1 &"
            )

    def ssl_stream():
        """Endless SSL-only batches from the histories of the --ssl-extra splits (labels are not used)."""
        sps = [{"val": va, "test": te}[s] for s in args.ssl_extra.split(",")]
        e = 0
        while True:
            for sp in sps:
                dl = torch.utils.data.DataLoader(
                    ResumableBatches(sp, args.micro, args.maxc, args.seed + 1000, e, 0),
                    batch_size=None,
                    num_workers=2,
                    pin_memory=True,
                    prefetch_factor=4,
                )
                yield from dl
            e += 1

    def ssl_loss():
        l = 0.0
        if args.nce:
            l = l + args.nce * model.last_nce
        if args.mlm:
            l = l + args.mlm * model.last_mlm
        return l

    xit = ssl_stream() if args.ssl_extra else None
    bad = 0
    t0 = time.time()
    run_loss, run_n = torch.zeros((), device=dev), 0
    run_nce, run_x = torch.zeros((), device=dev), torch.zeros((), device=dev)
    while state["step"] < total:
        epoch = state["step"] // steps_per_cycle
        start_micro = (state["step"] % steps_per_cycle) * args.accum
        loader = torch.utils.data.DataLoader(
            ResumableBatches(
                tr, args.micro, args.maxc, args.seed, epoch, start_micro, feeds
            ),
            batch_size=None,
            num_workers=args.workers,
            pin_memory=True,
            prefetch_factor=4,
        )
        micro_i, seen = 0, 0
        for bt in loader:
            seen += 1
            bt = T.to_dev(bt, dev)
            with torch.autocast("cuda", dtype=amp_dtype):
                s = model(bt)
            logits = s + model.bias(bt["c_pos"])
            loss = args.rank_w * T.listwise_loss(logits, bt["c_y"], bt["c_mask"])
            if args.bce:
                loss = loss + args.rank_w * args.bce * T.masked_bce(
                    logits, bt["c_y"], bt["c_mask"]
                )
            if args.mlm:
                loss = loss + args.mlm * model.last_mlm
            if args.nce:
                loss = loss + args.nce * model.last_nce
                run_nce += model.last_nce.detach()
            if not torch.isfinite(loss):
                bad += 1
                opt.zero_grad(set_to_none=True)
                micro_i = 0
                if bad >= args.max_bad:
                    say(event="rollback", step=state["step"], bad=bad)
                    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
                    model.load_state_dict(ck["model"])
                    ema.load_state_dict(ck["ema"])
                    opt.load_state_dict(ck["opt"])
                    scaler.load_state_dict(ck["scaler"])
                    state = ck["state"]
                    state["lr_scale"] *= 0.5
                    bad = 0
                    break
                continue
            bad = 0
            scaler.scale(loss / args.accum).backward()
            run_loss += loss.detach()
            run_n += 1
            if xit is not None and seen % args.ssl_every == 0:
                b2 = T.to_dev(next(xit), dev)
                model.ssl_only = True
                with torch.autocast("cuda", dtype=amp_dtype):
                    model(b2)
                model.ssl_only = False
                l2 = ssl_loss()
                if torch.isfinite(l2):
                    scaler.scale(l2 / args.accum).backward()
                    run_x += model.last_nce.detach() if args.nce else l2.detach()
            micro_i += 1
            if micro_i < args.accum:
                continue
            micro_i = 0
            lr = (
                lr_at(
                    state["step"],
                    steps_per_cycle,
                    args.peak,
                    args.peak_decay,
                    args.warmup,
                )
                * state["lr_scale"]
            )
            for g in opt.param_groups:
                g["lr"] = lr
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            ema.update_parameters(model)
            state["step"] += 1
            st = state["step"]
            if st % 500 == 0:
                say(
                    event="train",
                    step=st,
                    loss=round(float(run_loss) / max(run_n, 1), 5),
                    lr=lr,
                    scale=scaler.get_scale(),
                    nce=round(float(run_nce) / max(run_n, 1), 4),
                    nce_extra=round(float(run_x) * args.ssl_every / max(run_n, 1), 4),
                    sec=round(time.time() - t0),
                )
                run_loss, run_n = torch.zeros((), device=dev), 0
                run_nce, run_x = (
                    torch.zeros((), device=dev),
                    torch.zeros((), device=dev),
                )
            if st % args.eval_every == 0 and st % steps_per_cycle:
                m, _ = T.evaluate(va, T.predict(ema.module, va, dev))
                say(event="eval", step=st, **m)
            if st % steps_per_cycle == 0:
                snapshot(st // steps_per_cycle)
                save_ckpt(
                    ckpt_path, model, ema, opt, scaler, state, not args.local_only
                )
                break
            if st % args.ckpt_every == 0:
                save_ckpt(
                    ckpt_path, model, ema, opt, scaler, state, not args.local_only
                )
            if st >= total:
                break
        if not seen:
            say(event="epoch_exhausted", step=state["step"])
            snapshot(state["step"] // steps_per_cycle + 1)
            break
    save_ckpt(ckpt_path, model, ema, opt, scaler, state, not args.local_only)
    open(f"{run}/DONE", "w").write(json.dumps(state["snapshots"]))
    say(event="done", snapshots=state["snapshots"])
    log.close()
    os._exit(0)  # SSL loader workers would otherwise keep the process alive


if __name__ == "__main__":
    main()
