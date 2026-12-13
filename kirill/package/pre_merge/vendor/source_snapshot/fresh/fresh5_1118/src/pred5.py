# fresh4: re-predict existing heads on val (or test) with some feature files replaced. usage:
#   python pred4.py OUTTAG split ist2_override_name run:tag,run:tag,...   (override '' = original features)
import sys, os, numpy as np, torch

sys.path.insert(0, "work/fresh3_1117/src")
import nn3

D4 = "work/fresh5_1118/data"
tagout, split, ov, runs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
orig = nn3.fpath
OV = (
    dict(kv.split("=") for kv in ov.split("+"))
    if "=" in ov
    else ({"ist2": ov} if ov else {})
)  # e.g. "ist2=ist2vt+f5w=f5wx"


def fpath(name, x):
    for k, v in OV.items():
        if x.startswith(k):
            return f"{D4}/feat/{name}_{v}.npy"
    return orig(name, x)


nn3.fpath = fpath


def RD(n):
    for r in [
        "work/fresh5_1118/runs",
        "work/fresh4_1118/runs",
        "work/fresh3_1117/runs",
        "work/fresh2_1117/runs",
        "work/fresh_1113/runs",
    ]:
        if os.path.isdir(f"{r}/{n}"):
            return f"{r}/{n}"


out = f"work/fresh5_1118/preds/{tagout}"
os.makedirs(out, exist_ok=True)
cache = {}
for rn in runs:
    name, tag = (rn.split(":") + ["best"])[:2]
    f = f"{out}/{split}_{name}_{tag}.npy"
    if os.path.exists(f):
        continue
    ck = torch.load(f"{RD(name)}/{tag}.pt", map_location="cuda")
    a = dict(ck["args"])
    a["xfr"] = a.get("xfr") or ""
    a["xf"] = a.get("xf") or ""
    for k_, v_ in [
        ("noself", False),
        ("nosim", False),
        ("nofeedctx", False),
        ("cf", False),
        ("heads", 8),
        ("nh", 2),
    ]:
        a.setdefault(k_, v_)
    key = (
        a["hmax"],
        a["cf"],
        a["xf"].replace("ist2c", "ist2"),
        a["xfr"],
        a.get("i2v", ""),
    )
    if key not in cache:
        cache.clear()
        torch.cuda.empty_cache()
        cache[key] = nn3.Split(
            split,
            "cuda",
            a["hmax"],
            emb_gpu=os.environ.get("EMBCPU") != "1",
            cf=a["cf"],
            xf=a["xf"],
            xfr=a["xfr"],
        )
    sp = cache[key]
    m = nn3.Ranker(
        a["d"],
        a["heads"],
        a["nh"],
        a["nc"],
        a["drop"],
        a["hmax"],
        not a["noself"],
        not a["nosim"],
        not a["nofeedctx"],
        0,
        a["cf"],
        [x.shape[1] for x in sp.xfs],
        [x.shape[1] for x in sp.xrs],
    ).cuda()
    m.load_state_dict(ck["model"], strict=False)
    P = nn3.predict(m, sp, budget=int(os.environ.get("BUDGET", "120000")))
    np.save(f, P)
    print(name, tag, "saved", flush=True)
    del m
print("pred4 done", flush=True)
