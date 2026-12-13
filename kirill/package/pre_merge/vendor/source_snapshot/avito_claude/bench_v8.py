"""Throughput (feeds per second) of the stats+DCN model: old step vs no-sync loss + fused AdamW, batch 128/256/512."""

import sys, time, torch

sys.path.insert(0, "work/avito_claude")
import train_nn_v7 as old, train_nn_v8 as new

torch.backends.cuda.matmul.allow_tf32 = True
tr = new.Split("train", True)


def batches(b, n):
    it = iter(new.Batches(tr, b, 384, 0, True))
    return [new.to_dev(next(it), "cuda") for _ in range(n)]


def bench(mod, b, fused, n=14):
    bts = batches(b, n)
    torch.manual_seed(0)
    m = mod.build_model(
        dict(
            arch="unified",
            d=384,
            heads=8,
            layers=6,
            dropout=0.1,
            attn_dropout=0.0,
            stats=True,
            head="dcn",
        )
    ).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=fused)

    def step(bt):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = m(bt)
        lg = s + m.bias(bt["c_pos"])
        loss = mod.listwise_loss(lg, bt["c_y"], bt["c_mask"])
        mk = bt["c_mask"]
        loss = loss + 0.1 * (
            new.masked_bce(lg, bt["c_y"], mk)
            if mod is new
            else torch.nn.functional.binary_cross_entropy_with_logits(
                lg[mk], bt["c_y"][mk]
            )
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    for bt in bts[:4]:
        step(bt)
    torch.cuda.synchronize()
    t = time.time()
    for bt in bts[4:]:
        step(bt)
    torch.cuda.synchronize()
    dt = (time.time() - t) / (n - 4)
    return dt * 1000, b / dt


for name, mod, b, fused in [
    ("old step, batch 128", old, 128, False),
    ("no-sync + fused, batch 128", new, 128, True),
    ("no-sync + fused, batch 256", new, 256, True),
    ("no-sync + fused, batch 512", new, 512, True),
]:
    ms, fps = bench(mod, b, fused)
    print(f"{name:30s} {ms:6.0f} ms/step  {fps:7.0f} feeds/s", flush=True)
