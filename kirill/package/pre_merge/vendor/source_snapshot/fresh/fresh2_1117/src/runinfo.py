import torch, os, sys, numpy as np

R = "work/fresh_1113/runs"
for r in sys.argv[1:]:
    for t in ["best", "ema"]:
        f = f"{R}/{r}/{t}.pt"
        if os.path.exists(f):
            a = torch.load(f, map_location="cpu", weights_only=False)["args"]
            print(
                r,
                t,
                {
                    k: a.get(k)
                    for k in [
                        "d",
                        "nc",
                        "nh",
                        "heads",
                        "hmax",
                        "drop",
                        "cf",
                        "xf",
                        "xfr",
                        "i2v",
                        "eta",
                        "pos_w",
                        "lam",
                        "noself",
                        "nosim",
                        "nofeedctx",
                    ]
                },
                flush=True,
            )
            break
