"""Step time of the unified model: baseline vs no attention dropout vs + torch.compile (same batches, same process)."""

import sys, time, torch

sys.path.insert(0, "work/avito_claude")
from train_nn_v5 import Split, Batches, build_model, listwise_loss, to_dev

torch.backends.cuda.matmul.allow_tf32 = True
tr = Split("train")
it = iter(Batches(tr, 128, 384, 0, True))
bts = [to_dev(next(it), "cuda") for _ in range(30)]


def bench(attn_dropout, comp, d=384, layers=6):
    torch.manual_seed(0)
    m = build_model(
        dict(
            arch="unified",
            d=d,
            heads=8,
            layers=layers,
            dropout=0.1,
            attn_dropout=attn_dropout,
        )
    ).cuda()
    f = torch.compile(m, dynamic=True) if comp else m
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)

    def step(bt):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = f(bt)
        loss = listwise_loss(s + m.bias(bt["c_pos"]), bt["c_y"], bt["c_mask"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    t = time.time()
    for bt in bts[:10]:
        step(bt)
    torch.cuda.synchronize()
    warm = time.time() - t
    t = time.time()
    for bt in bts[10:]:
        step(bt)
    torch.cuda.synchronize()
    return (time.time() - t) / 20 * 1000, warm


for name, ad, comp in [
    ("baseline attn_dropout=0.1", 0.1, False),
    ("attn_dropout=0", 0.0, False),
    ("attn_dropout=0 + compile", 0.0, True),
    ("baseline again", 0.1, False),
]:
    ms, warm = bench(ad, comp)
    print(f"{name:28s} {ms:6.0f} ms/step   (warmup {warm:.0f} s)", flush=True)
