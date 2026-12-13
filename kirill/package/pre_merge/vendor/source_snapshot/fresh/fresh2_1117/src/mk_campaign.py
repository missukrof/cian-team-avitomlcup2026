# mk_campaign.py PREFIX COLDDROP|ist2c MAXFEEDS PAR run:tag ... > script : fine-tune existing nets with cold-item augmentation, PAR jobs at a time
import torch, sys

R = "work/fresh_1113/runs"
pref, cd, mf, par = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
print("cd work/fresh2_1117")
n = 0
for rt in sys.argv[5:]:
    r, t = rt.split(":")
    a = torch.load(f"{R}/{r}/{t}.pt", map_location="cpu", weights_only=False)["args"]
    arch = (
        f"--d {a['d']} --nc {a['nc']} --nh {a['nh']} --heads {a['heads']} --hmax {a['hmax']} --drop {a['drop']} --wd {a.get('wd', 0.1)} --xf {a['xf']} --eta {a['eta']} --pos_w {a['pos_w']} --kappa {a.get('kappa', 1.0)} --lam {a['lam']}"
        + (" --cf" if a["cf"] else "")
        + (f" --xfr {a['xfr']}" if a.get("xfr") else "")
    )
    ft = f"--init {R}/{r}/{t}.pt --budget 80000 --bmax 1024 --emb_cpu --workers 5 --lr 1e-4 --warm 200 --epochs 1 --max_feeds {mf} --eval_every 400 --val_budget 40000 --save_last_pred --predict_test --colddrop {cd} --seed 7"
    if cd == "ist2c":
        arch = arch.replace("--xf covis2,ist2 ", "--xf covis2,ist2c ")
        ft = ft.replace("--colddrop ist2c", "")
    name = f"{pref}_{r}_{t}"
    print(f"python src/nn2.py --name {name} {arch} {ft} > logs/{name}.log 2>&1 &")
    n += 1
    if n % par == 0:
        print("wait")
print("wait")
print(f"echo campaign {pref} done")
