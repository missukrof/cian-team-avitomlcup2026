"""Run a finetune script with predict in fp32; the same calls in fp16 are kept for a clean comparison.
argv: MODULE (train_nn | train_nn_v10) SCRIPT (finetune_t4.py ...) then the script's args. Writes runs/RUN/{val,test}_scores16.npy next to the fp32 ones."""

import sys, os, runpy, importlib
import numpy as np, torch

sys.path.insert(0, os.path.expanduser("~/avito_claude"))
os.chdir(os.path.expanduser("~/avito_claude"))
MOD, SCRIPT = sys.argv[1], sys.argv[2]
M = importlib.import_module(MOD)
CALLS = []


@torch.no_grad()
def predict32(model, sp, dev, batch=64, workers=6, which="main"):
    model.eval()
    o32 = np.zeros(int(sp.c_off[-1]), np.float32)
    o16 = np.zeros_like(o32)
    for bt in M.loader(sp, batch, 0, 0, False, workers):
        feeds = bt["feed"].numpy()
        mask = bt["c_mask"].numpy()
        x = M.to_dev(bt, dev)
        res = []
        for dt in (None, torch.float16):
            if dt is None:
                with torch.autocast("cuda", enabled=False):
                    s = model(x)
                    s = model.last_aux if which == "aux" else s
            else:
                with torch.autocast("cuda", dtype=dt):
                    s = model(x)
                    s = model.last_aux if which == "aux" else s
            res.append(s.float().cpu().numpy())
        for b, f in enumerate(feeds):
            n = int(mask[b].sum())
            a, z = sp.c_off[f], sp.c_off[f] + n
            o32[a:z] = res[0][b, :n]
            o16[a:z] = res[1][b, :n]
    model.train()
    CALLS.append(o16)
    return o32


M.predict = predict32
sys.argv = [SCRIPT] + sys.argv[3:]
run = sys.argv[sys.argv.index("--run") + 1]
runpy.run_path(SCRIPT, run_name="__main__")
va = M.Split("val", True)
vts = np.asarray(va.a["timestamp"])
early, late = (
    np.flatnonzero(vts < np.median(vts)),
    np.flatnonzero(vts >= np.median(vts)),
)
oof = CALLS[0].copy()
for s, fs in ((CALLS[1], late), (CALLS[2], early)):
    for f in fs:
        oof[va.c_off[f] : va.c_off[f + 1]] = s[va.c_off[f] : va.c_off[f + 1]]
np.save(f"runs/{run}/val_scores16.npy", oof)
np.save(f"runs/{run}/test_scores16.npy", CALLS[-1])
print("F32DONE", len(CALLS), flush=True)
