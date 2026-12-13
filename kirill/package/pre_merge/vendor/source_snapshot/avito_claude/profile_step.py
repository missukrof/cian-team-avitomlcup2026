"""Profile one training step of the unified model: share of CUDA time by op, and numeric_features alone."""

import sys, time, numpy as np, torch

sys.path.insert(0, "work/avito_claude")
from train_nn_v4 import (
    Split,
    Batches,
    build_model,
    numeric_features,
    listwise_loss,
    to_dev,
)
from torch.profiler import profile, ProfilerActivity

torch.backends.cuda.matmul.allow_tf32 = True
tr = Split("train")
it = iter(Batches(tr, 128, 384, 0, True))
bts = [to_dev(next(it), "cuda") for _ in range(12)]
m = build_model(dict(arch="unified", d=384, heads=8, layers=6, dropout=0.1)).cuda()
opt = torch.optim.AdamW(m.parameters(), lr=1e-4)


def step(bt):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        s = m(bt)
    loss = listwise_loss(s + m.bias(bt["c_pos"]), bt["c_y"], bt["c_mask"])
    opt.zero_grad()
    loss.backward()
    opt.step()


for bt in bts[:2]:
    step(bt)
torch.cuda.synchronize()
t = time.time()
for bt in bts[2:]:
    step(bt)
torch.cuda.synchronize()
full = (time.time() - t) / 10
t = time.time()
with torch.no_grad():
    for bt in bts[2:]:
        numeric_features(bt)
torch.cuda.synchronize()
nf = (time.time() - t) / 10
print(
    f"step {full * 1000:.0f} ms, numeric_features fwd {nf * 1000:.0f} ms ({nf / full:.0%})"
)
print(
    "shapes N,H:",
    [(b["c_mask"].shape[1], b["h_mask"].shape[1]) for b in bts[2:6]],
    "mean valid H",
    float(bts[2]["h_mask"].float().sum(1).mean()),
)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for bt in bts[2:6]:
        step(bt)
    torch.cuda.synchronize()
print(
    prof.key_averages().table(
        sort_by="cuda_time_total", row_limit=18, max_name_column_width=60
    )
)
