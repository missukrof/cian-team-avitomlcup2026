"""research_claude/hp_overnight3p_v7.py (11.11 claude): copy of hp_overnight3p_v6.py + --cfv 1 (own item vectors in the candidate and history-event
tokens, net research_claude/cfv_train_nn.py, table directory AV_CFVDIR). Without --cfv: v6.
Source docstring: research_fable2/k3_overnight3p.py (make_k3.py): cmlm2_overnight3p.py + --k3 1 (candidate inputs K3) and --hfx 1 (f4 / f5 / train popularity /
presence flag of the item in the history-event token), net k3_train_nn; arrays in research_fable2/k3 (k3_build.py);
and the CPU helpers --no-stats, --skip-test, --torch-seed, --threads, --pred-workers. Without --k3 / --hfx: the source recipe.
research_claude/cmlm2_overnight3p.py: cmlm_overnight3p.py with the content-only candidate mask net cl_train_nn_v11m_cmlm2.
research_claude/cmlm_overnight3p.py: cl_overnight3p_cmlm.py whose snapshot model.pt drop the set-MLM parameters (cmask, cmlm_*), so finetune_t4v10.py / ft_fut2.py load them strictly; the ckpt keeps them for --resume.
research_claude copy of cl_overnight3p.py with --cmlm (set-MLM over candidates in SSL-only batches, net cl_train_nn_v11m_cmlm).
claude copy of fable_overnight3p.py using cl_train_nn_v11m (MLM_MIN_LEN)."""

"""fable copy of overnight2.py for fable_train_nn_v11.py: --cut SHARE (next-k targets from a random cut depth) and
--cut-ssl-only (apply it only in the SSL-only batches of --ssl-extra). With --cut 0 identical to overnight2.py.

--pretrain N: N optimizer steps of history self-supervision before the ranking cycles. Every micro-batch is an SSL batch
(loss = nce * InfoNCE + mlm * MLM only, no ranking loss, no position bias): train histories (ResumableBatches over train,
labels unused) with one extra batch of --ssl-extra histories per --pretrain-every train micro-batches, --cut on every batch.
Own one-cycle cosine schedule (--pretrain-peak, --warmup); the EMA weights are saved every --eval-every steps as
runs/NAME/snapshots/p<k>/model.pt (no predictions). --pretrain-nce / -mlm / -cut / -span override the weights of this phase
(default: the ranking values). After N steps the ranking cycles start from the EMA weights with a fresh optimizer and EMA,
exactly as a separate run with --init runs/NAME/snapshots/p<last>/model.pt. --pretrain 0: identical to the module without it.
--cut-types "5,6,8": cut targets restricted to these event types (fable_train_nn_v11.UNet cut_types).
--cut-set: multi-positive InfoNCE in cut sequences - any target of the window is a hit (fable_train_nn_v11.UNet cut_set).
--nce-excl W: InfoNCE keys of the same sequence within W positions of the query are dropped from the denominator
(fable_train_nn_v11.UNet nce_excl); --nce-win W: counted as positives instead (nce_win). Both 0 - the v10 loss.
--device cpu: dry run without a GPU (checks only).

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

import sys

sys.path.insert(
    0, os.path.expanduser("~/avito_claude/research_fable2")
)  # v3 lives in research_claude
sys.path.insert(0, os.path.expanduser("~/avito_claude/research_claude"))
import cfv_train_nn as T

RUNS = os.environ.get("AV_RUNS", os.path.expanduser("~/avito_claude/runs"))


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
    ap.add_argument(
        "--compile-layers",
        action="store_true",
        help="torch.compile of the transformer layer forward (class level)",
    )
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
    ap.add_argument(
        "--cut-types",
        default="",
        help='event types of the cut targets, e.g. "5,6,8" (k counts such events; "" = every hidden event)',
    )
    ap.add_argument(
        "--cut-set",
        action="store_true",
        help="cut sequences: InfoNCE positives = every target of the window (any next event is a hit)",
    )
    ap.add_argument(
        "--nce-excl",
        type=int,
        default=0,
        help="InfoNCE: drop same-sequence keys within W positions of the query from the denominator",
    )
    ap.add_argument(
        "--nce-win",
        type=int,
        default=0,
        help="InfoNCE: same-sequence keys within W positions of the query count as positives",
    )
    ap.add_argument(
        "--pretrain",
        type=int,
        default=0,
        help="optimizer steps of SSL-only pretraining on train + --ssl-extra histories before the ranking cycles",
    )
    ap.add_argument(
        "--pretrain-every",
        type=int,
        default=2,
        help="pretraining: one --ssl-extra history batch per this many train history micro-batches",
    )
    ap.add_argument(
        "--pretrain-peak",
        type=float,
        default=None,
        help="pretraining peak lr (default --peak), one cosine cycle with --warmup",
    )
    ap.add_argument(
        "--pretrain-nce",
        type=float,
        default=None,
        help="pretraining InfoNCE weight (default --nce; --nce must be > 0 for the heads)",
    )
    ap.add_argument(
        "--pretrain-mlm",
        type=float,
        default=None,
        help="pretraining MLM weight (default --mlm)",
    )
    ap.add_argument(
        "--pretrain-cut",
        type=float,
        default=None,
        help="pretraining --cut share (default --cut)",
    )
    ap.add_argument(
        "--pretrain-span",
        type=float,
        default=None,
        help="pretraining --span share (default --span)",
    )
    ap.add_argument(
        "--device",
        default="cuda",
        help="cuda (training) or cpu (dry run of the loops, no autocast / scaler)",
    )
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument(
        "--cmlm",
        type=float,
        default=0.0,
        help="weight of set-MLM over candidates in SSL-only batches",
    )
    ap.add_argument(
        "--k3",
        type=int,
        default=0,
        help="1 = candidate inputs K3 (research_fable2/k3/<split>_c_k3.npy)",
    )
    ap.add_argument(
        "--hfx",
        type=int,
        default=0,
        help="1 = f4 / f5 / train popularity / presence flag of the item in the history-event token",
    )
    ap.add_argument(
        "--cfv",
        type=int,
        default=0,
        help="v7: 1 = own item vectors (AV_CFVDIR/item_factors.npy) in the candidate and history-event tokens",
    )
    ap.add_argument(
        "--k3-train",
        default="train_c_k3.npy",
        help="K3 file for train rows in research_fable2/k3, e.g. train_c_k3_lag.npy",
    )
    ap.add_argument(
        "--no-stats",
        action="store_true",
        help="model without the c_stats features (CPU checks)",
    )
    ap.add_argument(
        "--skip-test", action="store_true", help="no test predictions in snapshots"
    )
    ap.add_argument(
        "--torch-seed",
        type=int,
        default=-1,
        help=">= 0: torch.manual_seed before the model is built, seed + 1 after it",
    )
    ap.add_argument("--threads", type=int, default=0, help="> 0: torch.set_num_threads")
    ap.add_argument("--pred-workers", type=int, default=6)
    # v3 (11.11 claude): the constants of v2 as flags, defaults = v2
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument(
        "--wd", type=float, default=1e-4, help="AdamW weight decay of the matrices"
    )
    ap.add_argument("--beta2", type=float, default=0.98)
    ap.add_argument(
        "--ema", type=float, default=0.999, help="EMA decay per optimizer step"
    )
    ap.add_argument("--clip", type=float, default=1.0, help="gradient norm clip")
    # v5 (11.11 claude): labelled val feeds inside the ranking phase, recency sampling of train
    ap.add_argument(
        "--val-train",
        type=int,
        default=0,
        help="v5: > 0 - after every this many train micro-batches one labelled micro-batch of val feeds earlier than the --val-train-q quantile of val time",
    )
    ap.add_argument("--val-train-q", type=float, default=0.5)
    ap.add_argument(
        "--recency",
        type=float,
        default=0.0,
        help="v5: > 0 - train feeds are sampled with replacement, weight exp(-(age in days) / this) + --recency-floor",
    )
    ap.add_argument("--recency-floor", type=float, default=0.1)
    ap.add_argument(
        "--train-last",
        type=int,
        default=0,
        help="v5: > 0 - train only on this many latest train feeds",
    )
    ap.add_argument(
        "--no-hist",
        action="store_true",
        help="v4: candidate-set model - every user history is empty (one padded, masked slot)",
    )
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
    dev = args.device
    amp_dtype = torch.float16 if args.amp == "fp16" else torch.bfloat16

    def autocast():
        return torch.autocast("cuda", dtype=amp_dtype, enabled=dev == "cuda")

    pre = dict(
        nce=args.nce if args.pretrain_nce is None else args.pretrain_nce,
        mlm=args.mlm if args.pretrain_mlm is None else args.pretrain_mlm,
        cut=args.cut if args.pretrain_cut is None else args.pretrain_cut,
        span=args.span if args.pretrain_span is None else args.pretrain_span,
        peak=args.peak if args.pretrain_peak is None else args.pretrain_peak,
    )
    if args.pretrain:
        assert not (pre["nce"] > 0 and args.nce <= 0), (
            "--pretrain-nce > 0 needs --nce > 0 (the InfoNCE heads exist only then)"
        )
        assert not (pre["mlm"] > 0 and args.mlm <= 0), (
            "--pretrain-mlm > 0 needs --mlm > 0 (the MLM heads exist only then)"
        )
    cfg = dict(
        arch="unified",
        d=args.d,
        heads=args.heads,
        layers=args.layers,
        dropout=args.dropout,
        stats=True,
        head="dcn",
        attn_dropout=0.0,
        mlm=args.mlm,
        nce=args.nce,
        span=args.span,
        cut=args.cut,
        cut_ssl_only=args.cut_ssl_only,
        cut_types=args.cut_types,
        cut_set=args.cut_set,
        nce_excl=args.nce_excl,
        nce_win=args.nce_win,
        cmlm=args.cmlm,
    )
    cfg["stats"] = not args.no_stats
    cfg["k3"], cfg["hfx"] = bool(args.k3), bool(args.hfx)
    cfg["cfv"] = bool(args.cfv)
    T.K3, T.HFX, T.CFV = cfg["k3"], cfg["hfx"], cfg["cfv"]  # read by T.Split
    json.dump({**cfg, **vars(args)}, open(f"{run}/config.json", "w"), indent=1)
    tr, va, te = (
        T.Split("train", cfg["stats"]),
        T.Split("val", cfg["stats"]),
        T.Split("test", cfg["stats"]),
    )
    if args.train_stats != "c_stats.npy" and cfg["stats"]:
        tr.st = np.load(f"{T.PACK}/train/{args.train_stats}", mmap_mode="r")
    if args.no_hist:
        for sp in (tr, va, te):
            sp.n_hist = np.zeros_like(sp.n_hist)
            sp.h_off = np.zeros_like(sp.h_off)
    if cfg["k3"] and args.k3_train != "train_c_k3.npy":
        tr.k3 = np.load(f"{T.K3DIR}/{args.k3_train}", mmap_mode="r")
        assert tr.k3.shape == (int(tr.c_off[-1]), 4), tr.k3.shape
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.torch_seed >= 0:
        torch.manual_seed(args.torch_seed)
    model = T.build_model(cfg).to(dev)
    if args.torch_seed >= 0:
        torch.manual_seed(args.torch_seed + 1)
    if args.compile_layers:
        import torch._dynamo as dynamo

        dynamo.config.cache_size_limit = 64
        T.ULayer.forward = torch.compile(T.ULayer.forward, dynamic=True)

    def make_ema():
        return torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema)
        )

    def make_opt():
        decay = [
            p
            for n, p in model.named_parameters()
            if p.ndim >= 2 and "pos_bias" not in n
        ]
        nodecay = [
            p
            for n, p in model.named_parameters()
            if not (p.ndim >= 2 and "pos_bias" not in n)
        ]
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": args.wd},
                {"params": nodecay, "weight_decay": 0.0},
            ],
            lr=args.peak,
            betas=(0.9, args.beta2),
            fused=dev == "cuda",
        )

    ema = make_ema()
    opt = make_opt()
    scaler = torch.cuda.amp.GradScaler(
        enabled=args.amp == "fp16" and dev == "cuda", init_scale=2.0**12
    )
    feeds = None
    if args.train_from_day:
        fts = np.asarray(tr.a["timestamp"]).astype(np.int64)
        feeds = np.flatnonzero(fts >= fts.min() + args.train_from_day * 86400)
    if args.train_last or args.recency > 0:
        fts = np.asarray(tr.a["timestamp"]).astype(np.int64)
        base = np.arange(len(fts)) if feeds is None else feeds
        if args.train_last:
            base = base[np.argsort(fts[base], kind="stable")[-args.train_last :]]
        if args.recency > 0:
            w = (
                np.exp(-(fts.max() - fts[base]) / (args.recency * 86400.0))
                + args.recency_floor
            )
            base = np.random.default_rng(args.seed + 77).choice(
                base, size=len(base), replace=True, p=w / w.sum()
            )
        feeds = base
    steps_per_cycle = math.ceil(
        (len(tr) if feeds is None else len(feeds)) / (args.micro * args.accum)
    )
    if args.smoke:
        steps_per_cycle, args.ckpt_every, args.warmup = 40, 30, 10
    if args.cycle_steps:
        steps_per_cycle = args.cycle_steps
    total = steps_per_cycle * args.cycles
    state = {"step": 0, "lr_scale": 1.0, "snapshots": []}
    if args.pretrain:
        state["pre_step"], state["pre_done"] = 0, False

    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        if args.pretrain:
            state.setdefault("pre_step", 0)
            state.setdefault("pre_done", False)
        say(
            event="resumed",
            step=state["step"],
            lr_scale=state["lr_scale"],
            pre_step=state.get("pre_step"),
        )
    elif args.init:
        sd = torch.load(args.init, map_location=dev, weights_only=False)["state_dict"]
        msd = model.state_dict()
        for k_, v_ in list(
            sd.items()
        ):  # v6: the snapshot has fewer candidate inputs than the model (new inputs are appended at the end of the
            if (
                k_ in msd and v_.shape != msd[k_].shape
            ):  # feature vector): old weights go to the first columns, new input columns start at zero
                assert v_.ndim == msd[k_].ndim and all(
                    a_ <= b_ for a_, b_ in zip(v_.shape, msd[k_].shape)
                ), (k_, v_.shape, msd[k_].shape)
                w_ = torch.zeros_like(msd[k_]) if v_.ndim == 2 else msd[k_].clone()
                w_[tuple(slice(0, n_) for n_ in v_.shape)] = v_.to(w_.dtype)
                sd[k_] = w_
                say(event="init_pad", key=k_, old=list(v_.shape), new=list(w_.shape))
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
        k3=cfg["k3"],
        hfx=cfg["hfx"],
        cfv=cfg["cfv"],
    )

    def snapshot(cycle):
        ev = ema.module
        vs = T.predict(ev, va, dev, workers=args.pred_workers)
        m, _ = T.evaluate(va, vs)
        ts = (
            np.zeros(0, np.float32)
            if args.skip_test
            else T.predict(ev, te, dev, workers=args.pred_workers)
        )
        d = f"{run}/snapshots/c{cycle}"
        os.makedirs(d, exist_ok=True)
        torch.save(
            {
                "state_dict": {
                    k: v
                    for k, v in ev.state_dict().items()
                    if not k.startswith(("cmask", "cmlm_"))
                },
                "args": cfg,
                "step": state["step"],
            },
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

    def ssl_loss(nce_w=args.nce, mlm_w=args.mlm):
        l = 0.0
        if nce_w:
            l = l + nce_w * model.last_nce
        if mlm_w:
            l = l + mlm_w * model.last_mlm
        if args.cmlm and model.last_cmlm is not None:
            l = l + args.cmlm * model.last_cmlm
            cm_acc[0] += float(model.last_cmlm.detach())
            cm_acc[1] += 1
        return l

    def val_stream():
        """Endless labelled batches of the val feeds earlier than the --val-train-q quantile of val time."""
        vts = np.asarray(va.a["timestamp"]).astype(np.int64)
        vf = np.flatnonzero(vts < np.quantile(vts, args.val_train_q))
        e = 0
        while True:
            dl = torch.utils.data.DataLoader(
                ResumableBatches(va, args.micro, args.maxc, args.seed + 3000, e, 0, vf),
                batch_size=None,
                num_workers=2,
                pin_memory=True,
                prefetch_factor=4,
            )
            yield from dl
            e += 1

    vit = val_stream() if args.val_train else None
    cm_acc = [0.0, 0]
    xit = ssl_stream() if args.ssl_extra else None
    bad = 0
    t0 = time.time()

    def pre_snapshot(k):
        d = f"{run}/snapshots/p{k}"
        os.makedirs(d, exist_ok=True)
        torch.save(
            {
                "state_dict": {
                    k: v
                    for k, v in ema.module.state_dict().items()
                    if not k.startswith(("cmask", "cmlm_"))
                },
                "args": cfg,
                "step": state["pre_step"],
                "phase": "pretrain",
            },
            f"{d}/model.pt",
        )
        say(event="pretrain_snapshot", k=k, pre_step=state["pre_step"])

    if args.pretrain and not state["pre_done"]:
        # phase 1: SSL-only pretraining on train histories (+ --ssl-extra histories), own cosine schedule, EMA snapshots p<k>
        pre_spc = math.ceil(
            (len(tr) if feeds is None else len(feeds)) / (args.micro * args.accum)
        )
        model.cut, model.span = pre["cut"], pre["span"]
        if state["pre_step"] < args.pretrain:
            say(
                event="pretrain_start",
                steps=args.pretrain,
                steps_per_epoch=pre_spc,
                every=args.pretrain_every,
                **{k: v for k, v in pre.items()},
            )
        run_loss, run_n = torch.zeros((), device=dev), 0
        run_nce, run_mlm, run_x = (
            torch.zeros((), device=dev),
            torch.zeros((), device=dev),
            torch.zeros((), device=dev),
        )
        while state["pre_step"] < args.pretrain:
            epoch = state["pre_step"] // pre_spc
            start_micro = (state["pre_step"] % pre_spc) * args.accum
            loader = torch.utils.data.DataLoader(
                ResumableBatches(
                    tr,
                    args.micro,
                    args.maxc,
                    args.seed + 2000,
                    epoch,
                    start_micro,
                    feeds,
                ),
                batch_size=None,
                num_workers=args.workers,
                pin_memory=dev == "cuda",
                prefetch_factor=4 if args.workers else None,
            )
            micro_i, seen = 0, 0
            for bt in loader:
                seen += 1
                bt = T.to_dev(bt, dev)
                model.ssl_only = True
                with autocast():
                    model(bt)
                model.ssl_only = False
                loss = ssl_loss(pre["nce"], pre["mlm"])
                if not torch.isfinite(loss):
                    bad += 1
                    opt.zero_grad(set_to_none=True)
                    micro_i = 0
                    if bad >= args.max_bad:
                        say(event="rollback", pre_step=state["pre_step"], bad=bad)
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
                if pre["nce"]:
                    run_nce += model.last_nce.detach()
                if pre["mlm"]:
                    run_mlm += model.last_mlm.detach()
                if xit is not None and seen % args.pretrain_every == 0:
                    b2 = T.to_dev(next(xit), dev)
                    model.ssl_only = True
                    with autocast():
                        model(b2)
                    model.ssl_only = False
                    l2 = ssl_loss(pre["nce"], pre["mlm"])
                    if torch.isfinite(l2):
                        scaler.scale(l2 / args.accum).backward()
                        run_x += model.last_nce.detach() if pre["nce"] else l2.detach()
                micro_i += 1
                if micro_i < args.accum:
                    continue
                micro_i = 0
                lr = (
                    lr_at(
                        state["pre_step"], args.pretrain, pre["peak"], 1.0, args.warmup
                    )
                    * state["lr_scale"]
                )
                for g in opt.param_groups:
                    g["lr"] = lr
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                ema.update_parameters(model)
                state["pre_step"] += 1
                ps = state["pre_step"]
                if ps % 500 == 0 or ps == args.pretrain:
                    say(
                        event="pretrain",
                        pre_step=ps,
                        loss=round(float(run_loss) / max(run_n, 1), 5),
                        lr=lr,
                        scale=scaler.get_scale(),
                        nce=round(float(run_nce) / max(run_n, 1), 4),
                        mlm=round(float(run_mlm) / max(run_n, 1), 4),
                        nce_extra=round(
                            float(run_x) * args.pretrain_every / max(run_n, 1), 4
                        ),
                        sec=round(time.time() - t0),
                    )
                    run_loss, run_n = torch.zeros((), device=dev), 0
                    run_nce, run_mlm, run_x = (
                        torch.zeros((), device=dev),
                        torch.zeros((), device=dev),
                        torch.zeros((), device=dev),
                    )
                if ps % args.eval_every == 0:
                    pre_snapshot(ps // args.eval_every)
                if ps % args.ckpt_every == 0 or ps == args.pretrain:
                    save_ckpt(
                        ckpt_path, model, ema, opt, scaler, state, not args.local_only
                    )
                if ps >= args.pretrain:
                    break
            if not seen:
                say(event="pretrain_epoch_exhausted", pre_step=state["pre_step"])
                break
        if state["pre_step"] >= args.pretrain and not state["pre_done"]:
            # switch: ranking starts from the EMA weights with a fresh optimizer and EMA (= a separate run with --init from p<last>)
            if args.pretrain % args.eval_every:
                pre_snapshot(args.pretrain // args.eval_every + 1)
            model.load_state_dict(ema.module.state_dict())
            opt = make_opt()
            ema.module.load_state_dict(model.state_dict())
            ema.n_averaged.zero_()  # the next update copies the model, as a fresh AveragedModel / the --init path
            model.cut, model.span = args.cut, args.span
            state["pre_done"] = True
            save_ckpt(ckpt_path, model, ema, opt, scaler, state, not args.local_only)
            say(
                event="pretrain_done",
                pre_step=state["pre_step"],
                sec=round(time.time() - t0),
            )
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
            pin_memory=dev == "cuda",
            prefetch_factor=4 if args.workers else None,
        )
        micro_i, seen = 0, 0
        for bt in loader:
            seen += 1
            bt = T.to_dev(bt, dev)
            with autocast():
                s = model(bt)
            logits = s + model.bias(bt["c_pos"])
            loss = T.listwise_loss(logits, bt["c_y"], bt["c_mask"])
            if args.bce:
                loss = loss + args.bce * T.masked_bce(logits, bt["c_y"], bt["c_mask"])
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
                with autocast():
                    model(b2)
                model.ssl_only = False
                l2 = ssl_loss()
                if torch.isfinite(l2):
                    scaler.scale(l2 / args.accum).backward()
                    run_x += model.last_nce.detach() if args.nce else l2.detach()
            if vit is not None and seen % args.val_train == 0:
                b3 = T.to_dev(next(vit), dev)
                with autocast():
                    s3 = model(b3)
                lg3 = s3  # val has no prod positions: no position bias, as at prediction time
                l3 = T.listwise_loss(lg3, b3["c_y"], b3["c_mask"])
                if args.bce:
                    l3 = l3 + args.bce * T.masked_bce(lg3, b3["c_y"], b3["c_mask"])
                if args.mlm:
                    l3 = l3 + args.mlm * model.last_mlm
                if args.nce:
                    l3 = l3 + args.nce * model.last_nce
                if torch.isfinite(l3):
                    scaler.scale(l3 / args.accum).backward()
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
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
                    cmlm=round(cm_acc[0] / max(cm_acc[1], 1), 4),
                    sec=round(time.time() - t0),
                )
                cm_acc[0], cm_acc[1] = 0.0, 0
                run_loss, run_n = torch.zeros((), device=dev), 0
                run_nce, run_x = (
                    torch.zeros((), device=dev),
                    torch.zeros((), device=dev),
                )
            if st % args.eval_every == 0 and st % steps_per_cycle:
                m, _ = T.evaluate(
                    va, T.predict(ema.module, va, dev, workers=args.pred_workers)
                )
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
