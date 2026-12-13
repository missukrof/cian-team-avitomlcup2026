# fresh4: fine-tune campaign generator (recipe of fresh2 mk_campaign cd03), nn4.py, optional FMAP env per job.
# usage: python mk_camp4.py PREFIX FMAP|- PAR run:tag ...   (prints shell lines; caller groups with wait)
import torch, sys

R = "work/fresh_1113/runs"
pref, fm, par = sys.argv[1], sys.argv[2], int(sys.argv[3])
print("cd work/fresh4_1118")
n = 0
for rt in sys.argv[4:]:
    r, t = rt.split(":")
    a = torch.load(f"{R}/{r}/{t}.pt", map_location="cpu", weights_only=False)["args"]
    arch = (
        f"--d {a['d']} --nc {a['nc']} --nh {a.get('nh', 2)} --heads {a.get('heads', 8)} --hmax {a['hmax']} --drop {a['drop']} --wd {a.get('wd', 0.1)} --xf {a['xf']} --eta {a['eta']} --pos_w {a['pos_w']} --kappa {a.get('kappa', 1.0)} --lam {a['lam']}"
        + (" --cf" if a["cf"] else "")
        + (f" --xfr {a['xfr']}" if a.get("xfr") else "")
    )
    ft = f"--init {R}/{r}/{t}.pt --budget 80000 --bmax 1024 --emb_cpu --workers 4 --lr 1e-4 --warm 200 --epochs 1 --max_feeds 600000 --eval_every 400 --val_budget 40000 --save_last_pred --predict_test --colddrop 0.3 --seed 7"
    env = "" if fm == "-" else f"FMAP={fm} "
    name = f"{pref}_{r}_{t}"
    print(f"{env}python src/nn4.py --name {name} {arch} {ft} > logs/{name}.log 2>&1 &")
    n += 1
    if n % par == 0:
        print("wait")
print("wait")
print(f"echo campaign {pref} done")
