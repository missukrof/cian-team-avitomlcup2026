"""Score val and test with the EMA weights of an overnight.py checkpoint: python predict_ckpt.py RUN OUT_RUN"""

import json
import os
import sys

import numpy as np
import torch

import train_nn_v9 as T

RUNS = os.path.expanduser("~/avito_claude/runs")


def main():
    run, out = sys.argv[1], sys.argv[2]
    cfg = json.load(open(f"{RUNS}/{run}/config.json"))
    cfg = {
        k: cfg[k]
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
        ]
    }
    ck = torch.load(f"{RUNS}/{run}/ckpt.pt", map_location="cpu", weights_only=False)
    model = T.build_model(cfg).cuda()
    model.load_state_dict(
        {
            k[len("module.") :]: v
            for k, v in ck["ema"].items()
            if k.startswith("module.")
        }
    )
    d = f"{RUNS}/{out}"
    os.makedirs(d, exist_ok=True)
    va, te = T.Split("val", True), T.Split("test", True)
    vs = T.predict(model, va, "cuda", workers=4)
    m, _ = T.evaluate(va, vs)
    print(json.dumps({"step": ck["state"]["step"], **m}), flush=True)
    np.save(f"{d}/val_scores.npy", vs)
    np.save(f"{d}/test_scores.npy", T.predict(model, te, "cuda", workers=4))
    torch.save(
        {"state_dict": model.state_dict(), "args": cfg, "step": ck["state"]["step"]},
        f"{d}/model.pt",
    )


if __name__ == "__main__":
    main()
