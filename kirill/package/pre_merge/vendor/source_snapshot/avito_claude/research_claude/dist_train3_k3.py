"""research_claude/dist_train3_k3.py (12.11 claude): copy of dist_train2.py for the nets of research_fable2/k3_train_nn.py (snapshots with k3 in args).
Changes: imports k3_train_nn; the train split gets the item stats and the K3 table named in the config.json of the line (c_stats_lag.npy, train_c_k3_pastb.npy);
snapshot args get cmlm = 0 (model.pt has no set-MLM parameters); every teacher is cached by its own process (--cache-teacher NAME), because the K3 switch is
a module global; cache files research_claude/dist/teach3_*.npy. Teachers are raw snapshots (no val fine-tune). Source docstring:
07.11: distillation stage before the usual val fine-tune. Teacher = mean logits of several val-fine-tuned ensemble members on recent
train feeds (cached in research_claude/dist/). Student = a pre-trained snapshot, one pass over the same feeds with
loss = alpha * listwise(clicks, with position bias) + (1 - alpha) * CE(softmax(teacher / T), student / T) (no position bias).
alpha 1 is the control (same feeds, clicks only). Saves runs/<run>/model.pt in the snapshot format, so finetune_t4v10.py --src <run> works.
python research_claude/dist_train.py --src seed136_preM60L64/snapshots/c3 --run dist_m36_a05 --alpha 0.5"""

import argparse, json, os, sys, time
import subprocess

os.chdir(os.path.expanduser("~/avito_claude"))
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.expanduser("~/avito_claude/research_fable2"))
import numpy as np
import torch
import k3_train_nn as TN
from k3_train_nn import (
    RUNS,
    Split,
    build_model,
    evaluate,
    listwise_loss,
    make_batch,
    predict,
    to_dev,
)

t0 = time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), round(time.time() - t0), *a, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--src", default="")
ap.add_argument("--run", default="")
ap.add_argument(
    "--cache-teacher",
    default="",
    help="only compute and cache the logits of this snapshot on the train feeds, then exit",
)
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--T", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--n-feeds", type=int, default=100000)
ap.add_argument("--days", type=float, default=4.0)
ap.add_argument(
    "--teachers",
    default="ftval_m36c3_lo_s0,ftval_m33c3_lo_s0,ftval_m24c2_lo_s0,ftval_m17c3_lo_s0",
)
args = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = True
D = "research_claude/dist"
os.makedirs(D, exist_ok=True)
run = f"{RUNS}/{args.run}"
assert args.cache_teacher or (args.src and args.run and not os.path.exists(run))


def load(path):
    ck = torch.load(f"{RUNS}/{path}/model.pt", map_location="cuda", weights_only=False)
    ck["args"]["cmlm"] = 0.0  # the snapshot model.pt has no set-MLM parameters
    m = build_model(ck["args"]).cuda()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck["args"]


def train_split(path, a):
    """Train split with the inputs the line was trained on (config.json of the line: train_stats, k3_train)."""
    cfg = json.load(open(f"{RUNS}/{path.split('/')[0]}/config.json"))
    sp = Split("train", a.get("stats", False))
    if a.get("stats", False) and cfg.get("train_stats", "c_stats.npy") != "c_stats.npy":
        sp.st = np.load(f"{TN.PACK}/train/{cfg['train_stats']}", mmap_mode="r")
    if a.get("k3", False) and cfg.get("k3_train", "train_c_k3.npy") != "train_c_k3.npy":
        sp.k3 = np.load(f"{TN.K3DIR}/{cfg['k3_train']}", mmap_mode="r")
        assert sp.k3.shape == (int(sp.c_off[-1]), 4)
    log(
        "train split of",
        path,
        "stats",
        cfg.get("train_stats"),
        "k3",
        cfg.get("k3_train") if a.get("k3", False) else None,
    )
    return sp


student, a = load(args.cache_teacher or args.src)
stats = a.get("stats", False)
tr = train_split(args.cache_teacher or args.src, a)
ts = np.asarray(tr.a["timestamp"])
recent = np.flatnonzero(
    (ts >= ts.max() - args.days * 86400) & (tr.n_cand <= 384) & (tr.n_cand >= 2)
)
feeds = np.sort(
    np.random.default_rng(0).choice(
        recent, min(args.n_feeds, len(recent)), replace=False
    )
)
pos_of = np.full(len(tr), -1, np.int64)
pos_of[feeds] = np.arange(len(feeds))
toff = np.concatenate([[0], np.cumsum(tr.n_cand[feeds])])
log("train feeds", len(feeds), "rows", int(toff[-1]), "recent pool", len(recent))


def predict_feeds(m, sp, idx, batch=64):
    out = np.zeros(int(toff[-1]), np.float32)
    rng = np.random.default_rng(0)
    for s in range(0, len(idx), batch):
        b = idx[s : s + batch]
        bt = to_dev(
            {k: torch.from_numpy(v) for k, v in make_batch(sp, b, 0, rng).items()},
            "cuda",
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            sc = m(bt).float().cpu().numpy()
        for j, f in enumerate(b):
            k = pos_of[f]
            n = int(sp.n_cand[f])
            out[toff[k] : toff[k] + n] = sc[j, :n]
    return out


tkey = f"n{len(feeds)}_d{args.days}"


def tpath(tname):
    return f"{D}/teach3_{tname.replace('/', '_')}_{tkey}.npy"


if args.cache_teacher:
    p = tpath(args.cache_teacher)
    assert not os.path.exists(p), p
    np.save(p, predict_feeds(student, tr, feeds))
    log("teacher cached", p)
    sys.exit(0)
T = []
for tname in args.teachers.split(","):
    p = tpath(tname)
    if not os.path.exists(p):  # normally cached beforehand, in parallel
        r = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--cache-teacher",
                tname,
                "--n-feeds",
                str(args.n_feeds),
                "--days",
                str(args.days),
            ]
        )
        assert r.returncode == 0 and os.path.exists(p), tname
    T.append(np.load(p))
    assert T[-1].shape == (int(toff[-1]),)
teach = np.mean(T, 0).astype(np.float32)
del T
y_all = np.concatenate(
    [np.asarray(tr.a["c_y"][tr.c_off[f] : tr.c_off[f + 1]]) for f in feeds]
).astype(np.float32)
fid = np.repeat(np.arange(len(feeds)), tr.n_cand[feeds])


def ndcg_rows(s):
    nf = len(feeds)
    o = np.lexsort((y_all, -s, fid))
    pos = np.arange(len(s)) - toff[fid]
    disc = 1.0 / np.log2(pos + 2.0)
    npos = np.bincount(fid, weights=y_all, minlength=nf)
    cd = np.cumsum(1.0 / np.log2(np.arange(2, 400)))
    idcg = np.where(npos > 0, cd[np.maximum(npos.astype(int) - 1, 0)], 1.0)
    return float(
        np.where(
            npos > 0,
            np.bincount(fid, weights=y_all[o] * disc, minlength=nf) / idcg,
            1.0,
        ).mean()
    )


log("teacher ndcg on train feeds (in-sample)", round(ndcg_rows(teach), 5))

va = Split("val", stats)
base_val = evaluate(va, predict(student, va, "cuda"))[0]
log("student before", json.dumps(base_val))
student.train()
opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
rng = np.random.default_rng(1)
order = rng.permutation(feeds)
nb = (len(order) + args.batch - 1) // args.batch
for step in range(nb):
    b = order[step * args.batch : (step + 1) * args.batch]
    bt = to_dev(
        {k: torch.from_numpy(v) for k, v in make_batch(tr, b, 0, rng).items()}, "cuda"
    )
    N = bt["c_mask"].shape[1]
    tz = np.full((len(b), N), -1e4, np.float32)
    for j, f in enumerate(b):
        k = pos_of[f]
        n = int(tr.n_cand[f])
        tz[j, :n] = teach[toff[k] : toff[k] + n]
    tz = torch.from_numpy(tz).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = student(bt)
    out = out.float()
    mask = bt["c_mask"]
    l_click = listwise_loss(out + student.bias(bt["c_pos"]).float(), bt["c_y"], mask)
    if args.alpha < 1:
        p_t = torch.softmax(tz / args.T, 1)
        logp_s = torch.log_softmax(out.masked_fill(~mask, -1e4) / args.T, 1)
        l_kd = -(p_t * logp_s).sum(1).mean() * args.T * args.T
        loss = args.alpha * l_click + (1 - args.alpha) * l_kd
    else:
        loss = l_click
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    opt.step()
    if step % 300 == 0 or step == nb - 1:
        log(
            "step",
            step,
            "of",
            nb,
            "loss",
            round(float(loss), 4),
            "click",
            round(float(l_click), 4),
        )
student.eval()
after = evaluate(va, predict(student, va, "cuda"))[0]
log("student after", json.dumps(after))
os.makedirs(run)
torch.save(
    {"state_dict": student.state_dict(), "args": a, "distill": vars(args)},
    f"{run}/model.pt",
)
json.dump(
    {"before": base_val, "after": after, "args": vars(args)},
    open(f"{run}/distill.json", "w"),
    indent=1,
)
log("DONE")
