# fresh4: fine-tune job lines (one per line, for xargs -P). Recipes as fresh2: cd = colddrop C (default 0.3) on ist2; ic = input ist2c, no colddrop.
# usage: python mk_camp5.py PREFIX cd|ic FMAP|- run:tag[:seed[:colddrop[:max_feeds]]] ...
import torch, sys

R = "work/fresh_1113/runs"
pref, rec, fm = sys.argv[1], sys.argv[2], sys.argv[3]
for it in sys.argv[4:]:
    p = it.split(":")
    r, t = p[0], p[1]
    seed = p[2] if len(p) > 2 else "7"
    cd = p[3] if len(p) > 3 else "0.3"
    mf = p[4] if len(p) > 4 else "600000"
    a = torch.load(f"{R}/{r}/{t}.pt", map_location="cpu", weights_only=False)["args"]
    xf = a["xf"].replace("ist2c", "ist2")
    xf = xf.replace("ist2", "ist2c") if rec == "ic" else xf
    arch = (
        f"--d {a['d']} --nc {a['nc']} --nh {a.get('nh', 2)} --heads {a.get('heads', 8)} --hmax {a['hmax']} --drop {a['drop']} --wd {a.get('wd', 0.1)} --xf {xf} --eta {a['eta']} --pos_w {a['pos_w']} --kappa {a.get('kappa', 1.0)} --lam {a['lam']}"
        + (" --cf" if a["cf"] else "")
        + (f" --xfr {a['xfr']}" if a.get("xfr") else "")
    )
    ft = (
        f"--init {R}/{r}/{t}.pt --budget 80000 --bmax 1024 --emb_cpu --workers 4 --lr 1e-4 --warm 200 --epochs 1 --max_feeds {mf} --eval_every 400 --val_budget 40000 --save_last_pred --predict_test --seed {seed}"
        + (f" --colddrop {cd}" if rec == "cd" else "")
    )
    name = f"{pref}_{r}_{t}" if len(p) <= 2 else f"{pref}_{r}_{t}_s{seed}_c{cd}_m{mf}"
    print(
        ("" if fm == "-" else f"FMAP={fm} ")
        + f"python src/nn4.py --name {name} {arch} {ft} > logs/{name}.log 2>&1"
    )
