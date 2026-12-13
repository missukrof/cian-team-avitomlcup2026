import numpy as np, torch, json, os

D = "work/fresh_1113/data"
R = "work/fresh_1113/runs"
for r in ["full_ab", "full_w", "full_z"]:
    if os.path.exists(f"{R}/{r}/best.pt"):
        ck = torch.load(f"{R}/{r}/best.pt", map_location="cpu", weights_only=False)
        a = ck["args"]
        print(
            r,
            "step",
            ck["step"],
            {
                k: a[k]
                for k in [
                    "d",
                    "nc",
                    "nh",
                    "hmax",
                    "drop",
                    "lr",
                    "budget",
                    "eta",
                    "pos_w",
                    "lam",
                    "cf",
                    "xf",
                    "xfr",
                    "ema",
                    "seed",
                    "epochs",
                ]
            },
        )
    print("  files", sorted(os.listdir(f"{R}/{r}")))
for s in ["train", "val", "test"]:
    ist = np.load(f"{D}/feat/{s}_ist2.npy", mmap_mode="r")
    cv = np.load(f"{D}/feat/{s}_covis2.npy", mmap_mode="r")
    cf = np.load(f"{D}/feat/{s}_cf.npy", mmap_mode="r")
    n = min(len(ist), 3_000_000)
    I = np.asarray(ist[:n]).astype(np.float32)
    C = np.asarray(cv[:n]).astype(np.float32)
    F = np.asarray(cf[:n, :16]).astype(np.float32)
    cold = I[:, 4] < np.log1p(3)
    print(
        s,
        "rows",
        len(ist),
        "cold(pop<3)",
        cold.mean().round(3),
        "ist2 n==0",
        (I[:, 0] == 0).mean().round(3),
    )
    print(
        "  ist2 mean cold",
        I[cold].mean(0).round(3).tolist(),
        "warm",
        I[~cold].mean(0).round(3).tolist(),
    )
    print(
        "  covis2 mean cold",
        C[cold].mean(0).round(3).tolist(),
        "frac0 cold",
        (C[cold] == 0).mean(0).round(2).tolist(),
    )
    print(
        "  cf mean cold",
        F[cold].mean(0).round(2).tolist(),
        "frac0 cold",
        (F[cold] == 0).mean(0).round(2).tolist(),
    )
    print("  cf mean warm", F[~cold].mean(0).round(2).tolist())
