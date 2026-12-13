"""Score val and test with an existing net, averaging scores over K random within-feed candidate orders (the first order is
the original). Rank features break ties by row order, so one order gives a noisy score. Writes runs/<run>/{val,test}_scores.npy
and val_scores_k1.npy (original order only) for a same-net comparison."""

import argparse, json, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_nn_v9 as T
from blend import evaluate


def predict_perm(model, sp, k, seed=0):
    nc = int(sp.c_off[-1])
    keys = [key for key, v in sp.a.items() if key.startswith("c_") and len(v) == nc]
    base = {key: sp.a[key] for key in keys}
    st0 = sp.st
    acc = np.zeros(nc)
    first = None
    rng = np.random.default_rng(seed)
    for j in range(k):
        if j == 0:
            p = None
        else:
            p = np.arange(nc)
            for i in range(len(sp)):
                a, b = sp.c_off[i], sp.c_off[i + 1]
                p[a:b] = a + rng.permutation(b - a)
            for key in keys:
                sp.a[key] = np.asarray(base[key])[p]
            if st0 is not None:
                sp.st = np.asarray(st0)[p]
        s = T.predict(model, sp, "cuda", workers=0)
        s = np.asarray(s[0] if isinstance(s, tuple) else s, np.float64)
        if p is not None:
            so = np.empty(nc)
            so[p] = s
            s = so
            for key in keys:
                sp.a[key] = base[key]
            sp.st = st0
        if j == 0:
            first = s.copy()
        acc += s
    return acc / k, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    ck = torch.load(
        f"{T.RUNS}/{args.src}/model.pt", map_location="cuda", weights_only=False
    )
    m = T.build_model(ck["args"]).cuda()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    stats = ck["args"].get("stats", False)
    out = f"{T.RUNS}/{args.run}"
    os.makedirs(out, exist_ok=False)
    va = T.Split("val", stats)
    s, s1 = predict_perm(m, va, args.k)
    np.save(f"{out}/val_scores.npy", s)
    np.save(f"{out}/val_scores_k1.npy", s1)
    res = {"k1": evaluate(va, s1)[0], f"k{args.k}": evaluate(va, s)[0], "src": args.src}
    print(json.dumps(res), round(time.time() - t0), flush=True)
    te = T.Split("test", stats)
    s, _ = predict_perm(m, te, args.k)
    np.save(f"{out}/test_scores.npy", s)
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
    print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
