"""Class-level torch.compile of T.ULayer.forward: eval-mode equality with eager, EMA deepcopy, train step time."""

import copy, json, sys, time, torch

sys.path.insert(0, "work/avito_claude")
import numpy as np
import train_nn_v10 as T
import torch._dynamo

torch._dynamo.config.cache_size_limit = 64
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
torch.backends.cuda.matmul.allow_tf32 = True
tr = T.Split("train", True)
tr.st = np.load(f"{T.PACK}/train/c_stats_lag.npy", mmap_mode="r")
it = iter(T.Batches(tr, c["micro"], c["maxc"], 0, True))
bts = [T.to_dev(next(it), "cuda") for _ in range(30)]
torch.manual_seed(0)
m = T.build_model(cfg).cuda()
sd = torch.load(
    "work/avito_claude/runs/seed128_pre1_nce3/snapshots/c1/model.pt",
    map_location="cuda",
    weights_only=False,
)["state_dict"]
print(m.load_state_dict(sd, strict=False), flush=True)
m.eval()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    ref = [m(b).float() for b in bts[:8]]
eager_fwd = T.ULayer.forward
T.ULayer.forward = torch.compile(eager_fwd, dynamic=True)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = [m(b).float() for b in bts[:8]]
d = max(float(((a - b).abs() * bt["c_mask"]).max()) for a, b, bt in zip(ref, out, bts))
sc = max(float((a.abs() * bt["c_mask"]).max()) for a, bt in zip(ref, bts))
print(f"eval max abs diff {d:.4f} (max |score| {sc:.2f})", flush=True)
ema = torch.optim.swa_utils.AveragedModel(
    m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999)
)
print("ema deepcopy ok", flush=True)


def bench(name):
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-6, fused=True)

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
        ema.update_parameters(m)

    t = time.time()
    for bt in bts:
        step(bt)
    torch.cuda.synchronize()
    warm = time.time() - t
    t = time.time()
    for bt in bts:
        step(bt)
    torch.cuda.synchronize()
    print(
        f"{name:10s} {(time.time() - t) / len(bts) * 1000:6.1f} ms/step  warmup {warm:.0f} s",
        flush=True,
    )


bench("compiled")
T.ULayer.forward = eager_fwd
bench("eager")
