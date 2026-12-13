"""CPU check of fable_train_nn_v9l.py (AV_POSLEN=1) against train_nn_v9g.py on runs/main_t4c4/snapshots/c1/model.pt:
missing keys are only pos_bias2 (zeros); eval scores on a val batch and train logits (score + bias) on a train batch are
bitwise equal; with a non-zero pos_bias2 the bias changes and receives gradient; n_cand from the batch vs max position + 1.
Writes logs/fable_check_v9l.json."""

import json
import os
import sys
import time

os.environ["AV_POSLEN"] = "1"
import numpy as np
import torch

os.chdir("work/avito_claude")
sys.path.insert(0, "work/avito_claude")
torch.set_num_threads(4)
import train_nn_v9g as A
import fable_train_nn_v9l as B

t0 = time.time()
ck = torch.load(
    "runs/main_t4c4/snapshots/c1/model.pt", map_location="cpu", weights_only=False
)
cfg = dict(ck["args"])
out = {"cfg": cfg, "src": "runs/main_t4c4/snapshots/c1/model.pt"}
ma = A.build_model(cfg)
ma.load_state_dict(ck["state_dict"])
ma.eval()
mb = B.build_model(cfg)
missing, unexpected = mb.load_state_dict(ck["state_dict"], strict=False)
mb.eval()
out["missing"], out["unexpected"] = list(missing), list(unexpected)
out["pos_bias2_zero"] = bool((mb.pos_bias2.weight == 0).all())
va, tr = B.Split("val", True), B.Split("train", True)
rng = np.random.default_rng(0)
idx = rng.choice(len(va), 8, replace=False)
rng2 = np.random.default_rng(0)
bta = {k: torch.from_numpy(v) for k, v in A.make_batch(va, idx, 0, rng2).items()}
rng2 = np.random.default_rng(0)
btb = {k: torch.from_numpy(v) for k, v in B.make_batch(va, idx, 0, rng2).items()}
out["batch_extra_keys"] = sorted(set(btb) - set(bta))
with torch.no_grad():
    sa, sb = ma(bta), mb(btb)
out["val_eval_bitwise"] = bool(torch.equal(sa, sb))
out["val_eval_max_abs_diff"] = float((sa - sb).abs().max())
# train batch with production positions: long feeds subsampled to maxc 384 as in overnight_t4
tidx = rng.choice(len(tr), 8, replace=False)
long_feed = int(np.argmax(tr.n_cand))
tidx[0] = long_feed  # one feed longer than maxc to exercise the subsampling
rng2 = np.random.default_rng(1)
tta = {k: torch.from_numpy(v) for k, v in A.make_batch(tr, tidx, 384, rng2).items()}
rng2 = np.random.default_rng(1)
ttb = {k: torch.from_numpy(v) for k, v in B.make_batch(tr, tidx, 384, rng2).items()}
with torch.no_grad():
    la = ma(tta) + ma.bias(tta["c_pos"])
    lb = mb(ttb) + mb.bias(ttb["c_pos"], ttb["n_cand"])
out["train_logits_bitwise"] = bool(torch.equal(la, lb))
out["train_logits_max_abs_diff"] = float((la - lb).abs().max())
out["n_cand_batch"] = ttb["n_cand"].tolist()
out["maxpos_plus1"] = (ttb["c_pos"].max(1).values + 1).tolist()
out["c_mask_sum"] = ttb["c_mask"].sum(1).tolist()
# relative-position index distribution and the effect of a non-zero pos_bias2
n = ttb["n_cand"].view(-1, 1)
rel = torch.round(100.0 * ttb["c_pos"].float() / n.float()).long().clamp(0, 100)
out["rel_index_min_max"] = [
    int(rel[ttb["c_mask"]].min()),
    int(rel[ttb["c_mask"]].max()),
]
with torch.no_grad():
    mb.pos_bias2.weight[:, 0] = -0.01 * torch.arange(101).float()
b1, b0 = mb.bias(ttb["c_pos"], ttb["n_cand"]), ma.bias(tta["c_pos"])
out["bias_diff_with_ramp_min_max"] = [
    float((b1 - b0)[ttb["c_mask"]].min()),
    float((b1 - b0)[ttb["c_mask"]].max()),
]
out["bias_diff_pos9_by_feed"] = [
    round(float((b1 - b0)[b][ttb["c_pos"][b] == 9][0]), 4)
    if (ttb["c_pos"][b] == 9).any()
    else None
    for b in range(8)
]
mb.train()
torch.manual_seed(0)
s = mb(ttb)
loss = (
    B.listwise_loss(s + mb.bias(ttb["c_pos"], ttb["n_cand"]), ttb["c_y"], ttb["c_mask"])
    + 0.3 * mb.last_mlm
)
mb.zero_grad(set_to_none=True)
loss.backward()
out["loss_finite"] = bool(torch.isfinite(loss))
out["pos_bias2_grad_nonzero_bins"] = int((mb.pos_bias2.weight.grad != 0).sum())
out["pos_bias_grad_nonzero_bins"] = int((mb.pos_bias.weight.grad != 0).sum())
out["sec"] = round(time.time() - t0, 1)
json.dump(out, open("logs/fable_check_v9l.json", "w"), indent=1)
print(json.dumps(out, indent=1))
