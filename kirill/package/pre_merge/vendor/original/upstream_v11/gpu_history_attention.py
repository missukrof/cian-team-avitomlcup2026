"""One bounded full-data learned-history correction on a frozen full-history NN.

Explicit256event history was absent from the official Set network. Preserve
that trained backbone exactly and train only this semantic history attention.
No row/negative/history truncation, invented timestamps or candidate positions.
"""

import os

for k, v in {
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "4",
    "POLARS_MAX_THREADS": "4",
}.items():
    os.environ[k] = v
from pathlib import Path
import json, time, fcntl, traceback, argparse, concurrent.futures
import numpy as np, polars as pl, torch
from torch import nn
from torch.nn import functional as F
import gpu_official_stream as s
from gpu_official_final_audit import summarize, equal_rank_blend

P = s.P
W = s.W
OUT = P / "runs_next/gpu_history_attention_v1"
TEACHER = s.OUT / "model_epoch5.pt"
H = [
    "history__item_id__embedding_idx",
    "history__category_id",
    "history__event_type",
    "history__event_source",
]
FIELDS = s.FIELDS + H


def status(stage, **kw):
    s.dump(
        W / "gpu_history_status.json", dict(stage=stage, updated_unix=time.time(), **kw)
    )


class HistoryCorrection(nn.Module):
    def __init__(self, teacher, category_count):
        super().__init__()
        self.base = s.Ranker(category_count)
        self.base.load_state_dict(teacher)
        self.base.requires_grad_(False)
        self.category = nn.Embedding(category_count + 1, 8, padding_idx=0)
        self.event = nn.Embedding(12, 4, padding_idx=0)
        self.source = nn.Embedding(32, 4, padding_idx=0)
        self.position = nn.Embedding(256, 8)
        for layer in [self.category, self.event, self.source, self.position]:
            nn.init.normal_(layer.weight, std=0.05)
        with torch.no_grad():
            self.category.weight[0].zero_()
            self.event.weight[0].zero_()
            self.source.weight[0].zero_()
        self.item = nn.Linear(128, 64, bias=False)
        nn.init.orthogonal_(self.item.weight)
        self.qcat = nn.Linear(8, 64, bias=False)
        self.hmeta = nn.Linear(24, 64, bias=False)
        nn.init.zeros_(self.qcat.weight)
        nn.init.zeros_(self.hmeta.weight)
        self.value = nn.Sequential(nn.Linear(88, 64), nn.GELU(), nn.LayerNorm(64))
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.base.eval()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(
        self,
        features,
        category,
        users,
        padding,
        history,
        hcategory,
        event,
        source,
        hpadding,
    ):
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            base = self.base(features.float(), category, users.float(), padding)
        position = self.position(torch.arange(history.shape[1], device=history.device))[
            None, :, :
        ].expand(len(history), -1, -1)
        meta = torch.cat(
            [
                self.category(hcategory),
                self.event(event),
                self.source(source),
                position,
            ],
            -1,
        )
        item = self.item(features[:, :, 5:133])
        hist = self.item(history)
        query = F.normalize(
            (item + self.qcat(self.category(category))).float(), dim=-1, eps=1e-3
        )
        key = F.normalize((hist + self.hmeta(meta)).float(), dim=-1, eps=1e-3)
        affinity = (8 * torch.bmm(query, key.transpose(1, 2))).masked_fill(
            hpadding[:, None, :], -1e4
        )
        value = self.value(torch.cat([hist, meta], -1))
        context = torch.bmm(torch.softmax(affinity, dim=-1), value)
        has = (~hpadding).any(1).float()[:, None]
        delta = (
            torch.tanh(
                self.head(torch.cat([context, query * context], -1)).squeeze(-1)
            ).float()
            * has
        )
        delta = delta.masked_fill(padding, 0)
        delta = delta - delta.sum(1, keepdim=True) / (~padding).sum(1, keepdim=True)
        delta = delta.masked_fill(padding, 0)
        return base + delta


def cpu_batch(rows, ids, emb, lookup):
    b, n = s.cpu_batch(rows, ids, emb, lookup)
    selected = [rows[int(i)] for i in ids]
    lengths = np.asarray([len(r[H[0]]) for r in selected])
    assert lengths.max() <= 256
    h = max(1, int(lengths.max()))
    history = np.zeros((len(ids), h, 128), np.float32)
    hc = np.zeros((len(ids), h), np.int64)
    event = hc.copy()
    source = hc.copy()
    pad = np.arange(h)[None, :] >= lengths[:, None]
    for i, r in enumerate(selected):
        m = lengths[i]
        assert all(len(r[k]) == m for k in H)
        if m:
            _, v, _, _ = s.ranker.vectors(np.asarray(r[H[0]]), emb)
            history[i, :m] = v
            hc[i, :m] = lookup[np.asarray(r[H[1]])]
            event[i, :m] = np.asarray(r[H[2]]) + 1
            source[i, :m] = np.asarray(r[H[3]]) + 1
    assert event.max() < 12 and source.max() < 32 and np.isfinite(history).all()
    return b + [history, hc, event, source, pad], n


def prefetched(rows, groups, emb, lookup):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        it = iter(groups)
        queue = []
        for _ in range(2):
            ids = next(it, None)
            if ids is not None:
                queue.append(pool.submit(cpu_batch, rows, ids, emb, lookup))
        while queue:
            value = queue.pop(0).result()
            ids = next(it, None)
            if ids is not None:
                queue.append(pool.submit(cpu_batch, rows, ids, emb, lookup))
            yield value


def forward(m, b):
    return m(*b[:4], *b[5:])


def loss(m, b):
    return F.binary_cross_entropy_with_logits(forward(m, b)[~b[3]], b[4][~b[3]])


def preflight(m, b):
    m.eval()
    state = {k: v.clone() for k, v in m.head[-1].state_dict().items()}
    with torch.inference_mode():
        base = m.base(*b[:4])
        initial = forward(m, b)
        err = float((initial - base).abs().max())
        assert err == 0, err
        nn.init.normal_(m.head[-1].weight, std=0.05)
        m.head[-1].bias.fill_(0.03)
        score = forward(m, b)
        assert float((score - base).abs().max()) > 1e-7
        perm = torch.arange(b[0].shape[1] - 1, -1, -1, device="cuda")
        other = list(b)
        for i in [0, 1, 3, 4]:
            other[i] = b[i][:, perm]
        assert torch.allclose(
            forward(m, other)[~other[3]],
            score[:, perm][~other[3]],
            atol=1e-4,
            rtol=1e-4,
        )
        padded = [x.clone() for x in b]
        padded[0][b[3]] = 1e4
        padded[5][b[9]] = 1e4
        assert torch.allclose(
            forward(m, padded)[~b[3]], score[~b[3]], atol=1e-4, rtol=1e-4
        )
        empty = [x.clone() for x in b]
        empty[9].fill_(True)
        assert torch.equal(forward(m, empty), base)
    m.head[-1].load_state_dict(state)
    m.train()
    assert not m.base.training and not any(p.requires_grad for p in m.base.parameters())
    return {
        "zero_head_exact_frozen_base_max_error": err,
        "nonzero_head_candidate_permutation": True,
        "candidate_and_history_padding_invariance": True,
        "empty_history_exact_base_after_nonzero_head": True,
        "backbone_frozen_eval": True,
    }


def new_model(q):
    return HistoryCorrection(
        q["model"], len(q["protocol"]["category_values_fit_all_historical_train"])
    ).cuda()


def optimizer(m, lr):
    return torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.0001
    )


def benchmark(files, q, lookup):
    measurements = []
    emb = s.ranker.open_embeddings(W / "data/competition/train")
    path = files[len(files) // 2]
    for bs in [32, 128]:
        status("benchmark", status="running", batch_size=bs)
        s.seed()
        m = new_model(q)
        raw = pl.read_parquet(path, columns=FIELDS)
        rows = raw.to_dicts()
        groups = s.buckets(rows, bs, np.random.default_rng(42))
        b = s.gpu_batch(cpu_batch(rows, groups[-1], emb, lookup)[0])
        checks = preflight(m, b)
        del b, rows, raw
        opt = optimizer(m, 0.001)
        scaler = torch.amp.GradScaler("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        # Time a whole representative shard, including Parquet/Python conversion.
        raw = pl.read_parquet(path, columns=FIELDS)
        rows = raw.to_dicts()
        groups = s.buckets(rows, bs, np.random.default_rng(42))
        count = 0
        for arrays, n in prefetched(rows, groups, emb, lookup):
            b = s.gpu_batch(arrays)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                l = loss(m, b)
            assert torch.isfinite(l)
            scaler.scale(l).backward()
            scaler.step(opt)
            scaler.update()
            count += n
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        measurements.append(
            {
                "batch_size": bs,
                "shard_feeds": len(rows),
                "shard_rows": count,
                "seconds": elapsed,
                "feeds_per_second": len(rows) / elapsed,
                **s.memory(),
            }
        )
        del m, opt, scaler, b, raw, rows
        torch.cuda.empty_cache()
    chosen = max(
        (x for x in measurements if x["gpu_peak_allocated_bytes"] < 12 * 1024**3),
        key=lambda x: x["feeds_per_second"],
    )
    estimate = 3151208 / chosen["feeds_per_second"]
    report = {
        "measurements": measurements,
        "chosen_batch_size": chosen["batch_size"],
        "one_full_pass_seconds_estimate": estimate,
        "full_fit_allowed_by_cost": estimate <= 3000,
        "hard_full_training_budget_seconds": 3600,
        "source_sha256": s.sha(Path(__file__)),
        "teacher_sha256": s.sha(TEACHER),
        "preflight": checks,
        "quality_evaluated": False,
    }
    s.dump(OUT / "benchmark.json", report)
    status("benchmark_complete", status="complete", benchmark=report)
    print(json.dumps(report), flush=True)


def predict(m, rows, lookup, emb, base_only=False):
    m.eval()
    pred = []
    groups = [np.arange(i, min(i + 128, len(rows))) for i in range(0, len(rows), 128)]
    with torch.inference_mode():
        for arrays, n in prefetched(rows, groups, emb, lookup):
            b = s.gpu_batch(arrays)
            a = m.base(*b[:4]) if base_only else forward(m, b)
            assert a.dtype == torch.float32
            pred.append(a[~b[3]].cpu().numpy())
    out = np.concatenate(pred)
    assert np.isfinite(out).all()
    return out


def check_frozen(m, q):
    assert all(
        torch.equal(v.cpu(), q["model"][k]) for k, v in m.base.state_dict().items()
    ), "Frozen backbone was mutated"


def train(files, q, lookup, bench):
    assert bench["source_sha256"] == s.sha(Path(__file__)) and bench[
        "teacher_sha256"
    ] == s.sha(TEACHER)
    protocol = {
        "hypothesis": "Explicit learned semantic history signal omitted from full official Set network, with its full-data backbone frozen",
        "source_sha256": s.sha(Path(__file__)),
        "teacher_sha256": s.sha(TEACHER),
        "frozen_teacher_full_epochs": 5,
        "architecture": "sharedorthogonal128to64itemprojection, learnedcategory8/event4/source4/recencyindex8, targetconditioned8cosattention, learnedvalue64, zero-last-layerMLP128to64to1; no directf1..f5in historyhead",
        "correction": "tanhdelta, validcandidate feedcentered; exactlyzero for emptyhistory, exactbaseat initialization",
        "parameter_scope": "Onlynewhistorymodule trainable, entireSetbackbone frozen eval; V4 external control",
        "historical_epochs": 1,
        "randomized_epochs": 2,
        "lr_historical": 0.001,
        "lr_randomized": 0.0001,
        "weight_decay": 0.0001,
        "seed": 42,
        "batch_size": bench["chosen_batch_size"],
        "loss": "SameallactualcandidateBCE, no class/row/negative/history sampling",
        "history": "allprovided0..256newestfirst, no eventtimestamps/assumedcode semantics",
        "train_data": "all512historicalshards3151208feeds246745836rows; no holdout input",
        "budget": "Fullpass only if benchmarkestimate<=3000s; hard3600s actual fullpass, no partial-modelquality scoring",
        "evaluation": "Fixedfullpass and fixed2epochrandomizedheadadaptation. Originaltune first, earlierreusedwindows only if raw/adapt standalone or refinedequalrankV4blend exceedsV4. No epoch/weightsearch/test/submission.",
        "ensemble_ties": "equal primary average ranks; V4rank secondary, preserves distinctprimaryordering",
        "caution": "Exploratory reusedtune and adaptivelychosen nextsignal. More trainableparameters and new inputs, not purecausalhistory ablation. Historical labels observational/positionbiased; no IPS claim. Prior smallCPUlearnedhistorytrials didnot prove generic superiority.",
    }
    s.dump(OUT / "protocol.json", protocol)
    if not bench["full_fit_allowed_by_cost"]:
        s.dump(
            OUT / "comparison.json",
            {
                "skipped": "benchmark cost exceeds fixed fullpass budget",
                "protocol": protocol,
            },
        )
        status("benchmark_too_slow", status="complete")
        return
    s.seed()
    m = new_model(q)
    opt = optimizer(m, 0.001)
    scaler = torch.amp.GradScaler("cuda")
    start = time.monotonic()
    past_seconds = 0.0
    cursor = count = feeds = events = steps = 0
    total = 0.0
    bs = bench["chosen_batch_size"]
    checkpoint = OUT / "checkpoint.pt"
    if checkpoint.exists():
        cp = torch.load(checkpoint, map_location="cpu", weights_only=False)
        m.load_state_dict(cp["model"])
        opt.load_state_dict(cp["optimizer"])
        scaler.load_state_dict(cp["scaler"])
        cursor = cp["cursor"]
        count = cp["rows"]
        feeds = cp["feeds"]
        events = cp["history_events"]
        steps = cp["steps"]
        total = cp["loss_sum"]
        past_seconds = cp.get("elapsed_seconds", 0.0)
        torch.set_rng_state(cp["cpu_rng"])
        torch.cuda.set_rng_state_all(cp["cuda_rng"])
    m.train()
    emb = s.ranker.open_embeddings(W / "data/competition/train")
    order = np.random.default_rng(42).permutation(512)
    for position in range(cursor, 512):
        i = int(order[position])
        raw = pl.read_parquet(files[i], columns=FIELDS)
        rows = raw.to_dicts()
        groups = s.buckets(rows, bs, np.random.default_rng(420000 + i))
        local = torch.zeros((), device="cuda")
        localcount = 0
        t = time.monotonic()
        for arrays, n in prefetched(rows, groups, emb, lookup):
            b = s.gpu_batch(arrays)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                l = loss(m, b)
            assert torch.isfinite(l)
            scaler.scale(l).backward()
            scaler.step(opt)
            scaler.update()
            local += l.detach() * n
            localcount += n
            steps += 1
        total += float(local)
        count += localcount
        feeds += len(rows)
        events += int(raw[H[0]].list.len().sum())
        cp = {
            "model": m.state_dict(),
            "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "cursor": position + 1,
            "rows": count,
            "feeds": feeds,
            "history_events": events,
            "steps": steps,
            "loss_sum": total,
            "elapsed_seconds": past_seconds + time.monotonic() - start,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        }
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(cp, tmp)
        tmp.replace(checkpoint)
        status(
            "historical_training",
            status="running",
            shards=position + 1,
            rows=count,
            feeds=feeds,
            history_events=events,
            loss_BCE=total / count,
            last_train_shard_seconds=time.monotonic() - t,
            seconds=time.monotonic() - start,
            **s.memory(),
        )
        del raw, rows
        if past_seconds + time.monotonic() - start > 3600:
            s.dump(
                OUT / "comparison.json",
                {
                    "skipped": "Actualbudget exceeded, partialmodelnot scored",
                    "rows": count,
                    "protocol": protocol,
                },
            )
            status("training_budget_reached", status="complete")
            return
    assert count == 246745836 and feeds == 3151208
    check_frozen(m, q)
    torch.save(
        {"model": m.state_dict(), "protocol": protocol, "lookup": lookup.tolist()},
        OUT / "historical_model.pt",
    )
    history_state = {k: v.cpu().clone() for k, v in m.state_dict().items()}
    historical_seconds = past_seconds + time.monotonic() - start
    source = json.loads((P / "runs_next/cian_transfer_v1/protocol.json").read_text())
    folds = [source["folds"][-1]] + source["folds"][:-1]
    raw = (
        pl.scan_parquet(W / "data/competition/val/impressions/part-*.parquet")
        .filter(pl.col("timestamp") < 1790237824)
        .select(FIELDS + ["item_id", "timestamp", "user_id"])
        .collect()
        .sort("feed_id")
    )
    assert len(raw) == 10083
    emb = s.ranker.open_embeddings(W / "data/competition/val")
    results = {}
    for name, lo, hi in folds:
        tr = raw.filter(pl.col("timestamp") < lo).to_dicts()
        va = raw.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < hi))
        vrows = va.to_dicts()
        s.seed()
        m = new_model(q)
        m.load_state_dict(history_state)
        before = predict(m, vrows, lookup, emb)
        base_only = predict(m, vrows, lookup, emb, base_only=True)
        opt = optimizer(m, 0.0001)
        scaler = torch.amp.GradScaler("cuda")
        curve = []
        for epoch in range(2):
            m.train()
            loss_sum = torch.zeros((), device="cuda")
            nrows = 0
            for arrays, n in prefetched(
                tr, s.buckets(tr, bs, np.random.default_rng(42 + epoch)), emb, lookup
            ):
                b = s.gpu_batch(arrays)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    l = loss(m, b)
                assert torch.isfinite(l)
                scaler.scale(l).backward()
                scaler.step(opt)
                scaler.update()
                loss_sum += l.detach() * n
                nrows += n
            curve.append(
                {"epoch": epoch + 1, "rows": nrows, "BCE": float(loss_sum) / nrows}
            )
            status(
                "randomized_adaptation", status="running", fold=name, epoch=epoch + 1
            )
        check_frozen(m, q)
        after = predict(m, vrows, lookup, emb)
        f = (
            va.select("feed_id", "item_id", "target", "timestamp", "user_id")
            .explode("item_id", "target")
            .with_columns(
                pl.Series("score", after),
                pl.Series("historical_score", before),
                pl.Series("frozen_base_score", base_only),
            )
            .sort(["feed_id", "item_id"])
        )
        control = pl.read_parquet(
            P
            / "runs_next/cian_transfer_v1"
            / name
            / "control_96_priors/predictions.parquet"
        ).sort(["feed_id", "item_id"])
        assert f.select("feed_id", "item_id", "target").equals(
            control.select("feed_id", "item_id", "target")
        )
        v4 = control["score"].to_numpy()
        after = f["score"].to_numpy()
        before = f["historical_score"].to_numpy()
        base_only = f["frozen_base_score"].to_numpy()
        a = equal_rank_blend(f, after, v4)
        b = equal_rank_blend(f, before, v4)
        res = {
            "frozen_base_vs_V4": summarize(f, base_only, v4),
            "history_effect_vs_frozen_base": summarize(f, before, base_only),
            "historical_vs_V4": summarize(f, before, v4),
            "adapted_vs_V4": summarize(f, after, v4),
            "historical_blend_V4": summarize(f, b, v4),
            "adapted_blend_V4": summarize(f, a, v4),
            "adaptation_effect": summarize(f, after, before),
            "adaptation_curve": curve,
        }
        res["history_effect_vs_frozen_base"]["frozen_NN_control_ndcg"] = res[
            "history_effect_vs_frozen_base"
        ].pop("V4_control_ndcg")
        res["adaptation_effect"]["historical_NN_control_ndcg"] = res[
            "adaptation_effect"
        ].pop("V4_control_ndcg")
        results[name] = res
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        f.with_columns(
            pl.Series("adapted_blend_score", a), pl.Series("historical_blend_score", b)
        ).write_parquet(dest / "predictions.parquet")
        torch.save(
            {"model": m.state_dict(), "protocol": protocol, "lookup": lookup.tolist()},
            dest / "model.pt",
        )
        s.dump(dest / "run.json", res)
        print(json.dumps({name: res}), flush=True)
        if (
            name == "original_tune"
            and max(
                res[k]["delta"]
                for k in [
                    "historical_vs_V4",
                    "adapted_vs_V4",
                    "historical_blend_V4",
                    "adapted_blend_V4",
                ]
            )
            <= 0
        ):
            break
    s.dump(
        OUT / "comparison.json",
        {
            "protocol": protocol,
            "folds": results,
            "historical_rows": count,
            "historical_feeds": feeds,
            "history_events": events,
            "historical_seconds": historical_seconds,
            "seconds": time.monotonic() - start,
            "test_or_submission_generated": False,
        },
    )
    status("complete", status="complete")


def main(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (W / "next_series.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    q = torch.load(TEACHER, map_location="cpu", weights_only=False)
    assert q["epoch"] == 5
    assert (
        s.sha(TEACHER)
        == "9f2f6f6796d9cf47927167d6d9e373cf7380103b0d83a405a5a629d417610d7c"
    )
    lookup = np.asarray(q["lookup"], np.int64)
    files = sorted((W / "data/competition/train/impressions").glob("part-*.parquet"))
    assert len(files) == 512
    if mode == "benchmark":
        benchmark(files, q, lookup)
    else:
        assert not (OUT / "comparison.json").exists(), "already complete"
        train(files, q, lookup, json.loads((OUT / "benchmark.json").read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["benchmark", "train"], required=True)
    args = parser.parse_args()
    try:
        main(args.mode)
    except BaseException:
        status("error", status="error", traceback=traceback.format_exc())
        raise
