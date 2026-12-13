"""Step time of the v10 unified model (seed128 config): eager vs torch.compile, same batches."""

import json, sys, time, torch

sys.path.insert(0, "work/avito_claude")
import train_nn_v10 as T

c = json.load(open("work/avito_claude/runs/seed128_pre1_nce3/config.json"))
cfg = {
    k: c[k]
    for k in [
        "arch",
        "d",
        "heads",
        "layers",
        "dropout",
        "stats",
        "head",
        "attn_dropout",
        "mlm",
        "nce",
        "span",
    ]
}
print(cfg, c["micro"], c["maxc"], flush=True)
torch.backends.cuda.matmul.allow_tf32 = True
import torch._dynamo

torch._dynamo.config.cache_size_limit = 512
torch._dynamo.config.accumulated_cache_size_limit = 2048
tr = T.Split("train", True)
tr.st = __import__("numpy").load(f"{T.PACK}/train/c_stats_lag.npy", mmap_mode="r")
it = iter(T.Batches(tr, c["micro"], c["maxc"], 0, True))
bts = [T.to_dev(next(it), "cuda") for _ in range(30)]
print("cand shapes", sorted(set(int(b["c_mask"].shape[1]) for b in bts)), flush=True)


def bench(comp, mode=None):
    torch.manual_seed(0)
    m = T.build_model(cfg).cuda()
    if comp:
        for L in m.layers:
            L.compile(dynamic=(comp == "dyn"), mode=mode)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5, fused=True)

    def step(bt):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = m(bt)
        loss = (
            T.listwise_loss(s + m.bias(bt["c_pos"]), bt["c_y"], bt["c_mask"])
            + 0.3 * m.last_nce
            + cfg["mlm"] * m.last_mlm
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss

    t = time.time()
    for bt in bts:
        step(bt)
    torch.cuda.synchronize()
    warm = time.time() - t
    t = time.time()
    for bt in bts:
        l = step(bt)
    torch.cuda.synchronize()
    return (time.time() - t) / len(bts) * 1000, warm, float(l)


for name, comp, mode in [
    ("eager", False, None),
    ("layers static", "static", None),
    ("layers dyn", "dyn", None),
    ("eager again", False, None),
]:
    ms, warm, l = bench(comp, mode)
    print(
        f"{name:14s} {ms:6.1f} ms/step  warmup {warm:.0f} s  loss {l:.4f}", flush=True
    )
