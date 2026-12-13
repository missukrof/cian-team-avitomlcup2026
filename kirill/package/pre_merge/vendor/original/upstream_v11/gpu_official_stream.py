"""Full-history official candidate-set network, bounded RAM, one CUDA process.

No candidate/negative sampling. Shards and length buckets are shuffled; all
actual candidates contribute BCE. No validation labels enter training here.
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
import ast, json, time, random, hashlib, fcntl, traceback, argparse, concurrent.futures, gc
import numpy as np, polars as pl, torch
from torch import nn
from torch.nn import functional as F
import ranker

P = Path(__file__).resolve().parent
W = P / "work"
OUT = P / "runs_next/gpu_official_stream_v1"
FIELDS = [
    "feed_id",
    "user_embedding",
    "category_id",
    "item_id__embedding_idx",
    "target",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
]


def dump(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(d, indent=2) + "\n")
    t.replace(p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def status(stage, **kw):
    dump(
        W / "gpu_official_status.json",
        dict(stage=stage, updated_unix=time.time(), **kw),
    )


def memory():
    return {
        "host_cgroup_bytes": int(Path("/sys/fs/cgroup/memory.current").read_text()),
        "gpu_allocated_bytes": torch.cuda.memory_allocated(),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


src = P / "official_neural_baseline.py"
tree = ast.parse(src.read_text())
node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Ranker")
ns = {"torch": torch, "nn": nn, "F": F}
exec(
    compile(
        ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
        str(src),
        "exec",
    ),
    ns,
)
Ranker = ns["Ranker"]


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def cpu_batch(rows, ids, emb, lookup):
    selected = [rows[int(i)] for i in ids]
    lengths = np.asarray([len(r["target"]) for r in selected])
    n = int(lengths.max())
    b = len(selected)
    features = np.zeros((b, n, 134), np.float32)
    cat = np.zeros((b, n), np.int64)
    target = np.zeros((b, n), np.float32)
    users = np.zeros((b, 128), np.float32)
    mask = np.arange(n)[None, :] >= lengths[:, None]
    for i, r in enumerate(selected):
        m = lengths[i]
        _, v, _, present = ranker.vectors(np.asarray(r["item_id__embedding_idx"]), emb)
        features[i, :m, :5] = np.stack(
            [r[k] for k in ["f1", "f2", "f3", "f4", "f5"]], axis=1
        )
        features[i, :m, 5:133] = v
        features[i, :m, 133] = ~present
        cat[i, :m] = lookup[np.asarray(r["category_id"])]
        target[i, :m] = r["target"]
        u = np.asarray(r["user_embedding"], np.float32)
        users[i] = u / max(float(np.linalg.norm(u)), 1e-9)
    assert np.isfinite(features).all() and np.isfinite(users).all()
    return [features, cat, users, mask, target], int(lengths.sum())


def gpu_batch(b):
    return [torch.from_numpy(a).pin_memory().to("cuda", non_blocking=True) for a in b]


def forward(model, b):
    return model(*b[:4])


def objective(model, b):
    return F.binary_cross_entropy_with_logits(forward(model, b)[~b[3]], b[4][~b[3]])


def buckets(rows, batch_size, rng):
    order = rng.permutation(len(rows))
    groups = []
    for off in range(0, len(order), 2048):
        chunk = sorted(
            order[off : off + 2048], key=lambda i: len(rows[int(i)]["target"])
        )
        groups.extend(
            [
                np.asarray(chunk[j : j + batch_size])
                for j in range(0, len(chunk), batch_size)
            ]
        )
    assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(rows)))
    return [
        groups[int(i)][rng.permutation(len(groups[int(i)]))]
        for i in rng.permutation(len(groups))
    ]


def prefetched(rows, groups, emb, lookup):
    # At most2 CPU batches in flight, no full expanded embedding cache.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        iterator = iter(groups)
        queue = []
        for _ in range(2):
            ids = next(iterator, None)
            if ids is not None:
                queue.append(pool.submit(cpu_batch, rows, ids, emb, lookup))
        while queue:
            result = queue.pop(0).result()
            ids = next(iterator, None)
            if ids is not None:
                queue.append(pool.submit(cpu_batch, rows, ids, emb, lookup))
            yield result


def vocab(files):
    seen = set()
    for p in files:
        seen.update(
            pl.read_parquet(p, columns=["category_id"])["category_id"]
            .explode()
            .unique()
            .to_list()
        )
    seen = sorted(seen)
    assert min(seen) >= 0 and max(seen) < 54
    lookup = np.zeros(54, np.int64)
    lookup[seen] = np.arange(1, len(seen) + 1)
    return lookup, seen


def preflight(model, b):
    model.eval()
    order = torch.arange(b[0].shape[1] - 1, -1, -1, device="cuda")
    other = [b[0][:, order], b[1][:, order], b[2], b[3][:, order], b[4][:, order]]
    with torch.inference_mode():
        a = forward(model, b)
        c = forward(model, other)
        err = float((c[~other[3]] - a[:, order][~other[3]]).abs().max())
        assert err < 1e-4, err
        padded = [x.clone() for x in b]
        padded[0][b[3]] = 1e4
        assert torch.allclose(
            forward(model, padded)[~b[3]], a[~b[3]], atol=1e-4, rtol=1e-4
        )
        missing = [x.clone() for x in b]
        missing[0][:, :, 5:133] = 0
        missing[0][:, :, 133] = 1
        missing[2].zero_()
        assert torch.isfinite(forward(model, missing)).all()
    model.train()
    return {
        "fp32_candidate_permutation_max_error": err,
        "padding_invariance": True,
        "zero_user_missing_item_finite": True,
    }


def benchmark(files, lookup, seen):
    status("benchmark", status="running")
    emb = ranker.open_embeddings(W / "data/competition/train")
    rows = pl.read_parquet(files[len(files) // 2], columns=FIELDS).to_dicts()
    results = []
    checks = None
    for bs in [32, 128]:
        seed()
        model = Ranker(len(seen)).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        scaler = torch.amp.GradScaler("cuda")
        groups = buckets(rows, bs, np.random.default_rng(42))
        groups = sorted(
            groups, key=lambda ix: max(len(rows[int(i)]["target"]) for i in ix)
        )
        take = np.unique(
            np.minimum(
                ((np.arange(12) + 0.5) * len(groups) / 12).astype(int), len(groups) - 1
            )
        )
        selected = [groups[int(i)] for i in take]
        b = gpu_batch(cpu_batch(rows, selected[-1], emb, lookup)[0])
        checks = preflight(model, b)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = objective(model, b)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        started = time.monotonic()
        feeds = count = 0
        for arrays, n in prefetched(rows, selected, emb, lookup):
            batch = gpu_batch(arrays)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = objective(model, batch)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            feeds += len(arrays[0])
            count += n
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        results.append(
            {
                "batch_size": bs,
                "feeds": feeds,
                "rows": count,
                "seconds": elapsed,
                "feeds_per_second": feeds / elapsed,
                **memory(),
            }
        )
        del model, opt, scaler, b, batch
        gc.collect()
        torch.cuda.empty_cache()
    chosen = max(
        (r for r in results if r["gpu_peak_allocated_bytes"] < 10 * 1024**3),
        key=lambda r: r["feeds_per_second"],
    )
    report = {
        "measurements": results,
        "chosen_batch_size_by_throughput_only": chosen["batch_size"],
        "full_epoch_seconds_rough": 3151208 / chosen["feeds_per_second"],
        "five_epochs_seconds_rough": 5 * 3151208 / chosen["feeds_per_second"],
        "preflight": checks,
        "source_sha256": sha(Path(__file__)),
        "note": "Training benchmark includes CPU batch preparation/memmap reads/H2D/forward/backward; one shard,12length-quantile batches; does not include full-shard Parquet/Python conversion or validation. No quality evaluated.",
    }
    dump(OUT / "benchmark.json", report)
    status("benchmark_complete", status="complete", benchmark=report)
    print(json.dumps(report), flush=True)
    return report


def save_checkpoint(
    model, opt, scaler, epoch, cursor, feeds, rows, loss_sum, total_batches
):
    payload = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "shard_cursor": cursor,
        "feeds_epoch": feeds,
        "rows_epoch": rows,
        "loss_sum_epoch": loss_sum,
        "total_batches": total_batches,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }
    tmp = OUT / "checkpoint.tmp"
    torch.save(payload, tmp)
    tmp.replace(OUT / "checkpoint.pt")


def evaluate(model, lookup, epoch):
    # Filter BEFORE evaluating; old holdout excluded, no test access.
    raw = (
        pl.scan_parquet(W / "data/competition/val/impressions/part-*.parquet")
        .filter(
            (pl.col("timestamp") >= 1790106752) & (pl.col("timestamp") < 1790237824)
        )
        .select(FIELDS + ["item_id", "timestamp", "user_id"])
        .collect()
        .sort("feed_id")
    )
    rows = raw.to_dicts()
    emb = ranker.open_embeddings(W / "data/competition/val")
    groups = [np.arange(i, min(i + 128, len(rows))) for i in range(0, len(rows), 128)]
    pred = []
    model.eval()
    with torch.inference_mode():
        for arrays, _ in prefetched(rows, groups, emb, lookup):
            b = gpu_batch(arrays)
            with torch.autocast("cuda", dtype=torch.float16):
                a = forward(model, b)
            pred.append(a[~b[3]].float().cpu().numpy())
    f = (
        raw.select("feed_id", "item_id", "target", "timestamp", "user_id")
        .explode("item_id", "target")
        .with_columns(pl.Series("score", np.concatenate(pred)))
        .sort(["feed_id", "item_id"])
    )
    assert len(f) == 278515 and f["feed_id"].n_unique() == 2880
    control = pl.read_parquet(
        P
        / "runs_next/cian_transfer_v1/original_tune/control_96_priors/predictions.parquet"
    ).sort(["feed_id", "item_id"])
    assert f.select("feed_id", "item_id", "target").equals(
        control.select("feed_id", "item_id", "target")
    )
    a = ranker.per_feed_ndcg(
        f["target"].to_numpy(), f["score"].to_numpy(), f["feed_id"].to_numpy()
    )
    f.write_parquet(OUT / f"tune_epoch{epoch}.parquet")
    model.train()
    return float(a.mean())


def train(files, lookup, seen, bench):
    protocol = {
        "model": "Audited exact official standalone Ranker,64D/2layers/4heads/dropout.1; no history extension yet",
        "official_source_sha256": sha(src),
        "source_sha256": sha(Path(__file__)),
        "seed": 42,
        "epochs": 5,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "batch_size": bench["chosen_batch_size_by_throughput_only"],
        "amp": "CUDAFP16 with GradScaler, FP32 master params",
        "loss": "BCE over ALL actual candidates, no class/negative/row sampling",
        "training": "all512historicalshards/3151208feeds/246745836rows each epoch; no randomizedval labels used for this stage",
        "batching": "shuffle512shards each epoch; shuffle feeds withinshard,2048feed length buckets,shuffle batches; not globally random official DataLoader order",
        "category_lookup": lookup.tolist(),
        "category_values_fit_all_historical_train": seen,
        "RAM": "one rawshard +2prefetchedCPU batches, int8embeddingmemmap; no expandedfulltrainarray/binarycopy",
        "checkpoint": "atomic after each historicalshard, model+optimizer+scaler+CPU/CUDARNG; resume same source/protocol",
        "evaluation": "original reusedtune only after each full epoch; fixed5thepoch final, no earlystopping/checkpointselection/holdout/test",
        "control": "savedV4.3712297437517135 on exactly alignedkeys",
        "caution": "Exploratory reusedtune. Batchsize/FP16/streaming differ from exact official training recipe; official architecture retained. Public improvement unknown.",
    }
    dump(OUT / "protocol.json", protocol)
    seed()
    model = Ranker(len(seen)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda")
    start_epoch = cursor = total_batches = feeds = rows = 0
    loss_sum = 0.0
    began = time.monotonic()
    if (OUT / "checkpoint.pt").exists():
        q = torch.load(OUT / "checkpoint.pt", map_location="cuda", weights_only=False)
        model.load_state_dict(q["model"])
        opt.load_state_dict(q["optimizer"])
        scaler.load_state_dict(q["scaler"])
        start_epoch = q["epoch"]
        cursor = q["shard_cursor"]
        feeds = q["feeds_epoch"]
        rows = q["rows_epoch"]
        loss_sum = q["loss_sum_epoch"]
        total_batches = q["total_batches"]
        torch.set_rng_state(q["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in q["cuda_rng"]])
    emb = ranker.open_embeddings(W / "data/competition/train")
    bs = protocol["batch_size"]
    model.train()
    for epoch in range(start_epoch, 5):
        order = np.random.default_rng(42 + epoch).permutation(len(files))
        epoch_start = time.monotonic()
        for position in range(cursor, len(order)):
            shard = int(order[position])
            t = time.monotonic()
            raw = pl.read_parquet(files[shard], columns=FIELDS)
            data = raw.to_dicts()
            groups = buckets(
                data, bs, np.random.default_rng(420000 + epoch * 512 + shard)
            )
            loss_accum = torch.zeros((), device="cuda")
            shard_rows = 0
            for arrays, n in prefetched(data, groups, emb, lookup):
                b = gpu_batch(arrays)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    l = objective(model, b)
                scaler.scale(l).backward()
                scaler.step(opt)
                scaler.update()
                loss_accum += l.detach() * n
                shard_rows += n
                total_batches += 1
            loss_value = float(loss_accum)
            assert np.isfinite(loss_value)
            feeds += len(data)
            rows += shard_rows
            loss_sum += loss_value
            save_checkpoint(
                model,
                opt,
                scaler,
                epoch,
                position + 1,
                feeds,
                rows,
                loss_sum,
                total_batches,
            )
            status(
                "training",
                status="running",
                epoch=epoch + 1,
                shards_completed=position + 1,
                shards_total=512,
                feeds_epoch=feeds,
                rows_epoch=rows,
                total_batches=total_batches,
                train_BCE_so_far=loss_sum / rows,
                last_shard_seconds=time.monotonic() - t,
                run_seconds=time.monotonic() - began,
                **memory(),
            )
            del raw, data
        assert feeds == 3151208 and rows == 246745836, (feeds, rows)
        status("tune_prediction", status="running", epoch=epoch + 1, **memory())
        ndcg = evaluate(model, lookup, epoch + 1)
        record = {
            "epoch": epoch + 1,
            "train_feeds": feeds,
            "train_rows": rows,
            "train_BCE": loss_sum / rows,
            "tune_ndcg": ndcg,
            "epoch_seconds": time.monotonic() - epoch_start,
            "run_seconds": time.monotonic() - began,
            **memory(),
        }
        with (OUT / "curve.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "lookup": lookup.tolist(),
                "epoch": epoch + 1,
                "protocol": protocol,
            },
            OUT / f"model_epoch{epoch + 1}.pt",
        )
        cursor = feeds = rows = 0
        loss_sum = 0.0
        save_checkpoint(model, opt, scaler, epoch + 1, 0, 0, 0, 0.0, total_batches)
    dump(
        OUT / "run.json",
        {
            "status": "complete",
            "fixed_epochs": 5,
            "protocol": protocol,
            "seconds_this_process": time.monotonic() - began,
            "submission_generated": False,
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
    files = sorted((W / "data/competition/train/impressions").glob("part-*.parquet"))
    assert len(files) == 512
    status("category_vocab", status="running")
    lookup, seen = vocab(files)
    if mode == "benchmark":
        benchmark(files, lookup, seen)
    else:
        bench = json.loads((OUT / "benchmark.json").read_text())
        assert bench["source_sha256"] == sha(Path(__file__))
        assert not (OUT / "run.json").exists(), "already complete"
        train(files, lookup, seen, bench)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["benchmark", "train"], required=True)
    args = parser.parse_args()
    try:
        main(args.mode)
    except BaseException:
        status("error", status="error", traceback=traceback.format_exc())
        raise
