# Keeps the GPU busy: whenever fewer than 2 training processes are running, starts the next run from the list.
import subprocess, time, os, sys

W = "work/fresh_1113"
common = "--ema 0.9995 --eta 0.3 --pos_w 3 --kappa 1 --lam 0.25 --cf --xf covis2,ist2 --workers 5 --emb_cpu --prof --save_last_pred --predict_test --eval_every 1000"
RUNS = [
    (
        "full_u",
        f"--epochs 12 --d 512 --nc 4 --hmax 256 --budget 80000 --bmax 1024 --lr 8e-4 --warm 2000 --drop 0.2 --wd 0.1 --seed 171 --xfr f5w {common}",
    ),
    (
        "full_w",
        f"--epochs 12 --d 384 --nc 3 --nh 3 --hmax 256 --budget 100000 --bmax 1024 --lr 1e-3 --warm 1500 --drop 0.25 --wd 0.1 --seed 191 --xfr f5w {common}",
    ),
]


def nrun():
    return int(
        subprocess.run(
            ["bash", "-c", "ps -eo args | grep -c '^python src/nn.py --name'"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        or 0
    )


i = 0
while i < len(RUNS):
    if nrun() < 2:
        time.sleep(90)  # let chained jobs claim the slot first
        if nrun() < 2:
            n, a = RUNS[i]
            i += 1
            if os.path.exists(f"{W}/runs/{n}/best.pt"):
                continue
            subprocess.Popen(
                [
                    "bash",
                    "-c",
                    f"cd {W} && python src/nn.py --name {n} {a} > logs/{n}.log 2>&1",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            print(time.strftime("%H:%M:%S"), "started", n, flush=True)
            time.sleep(300)
    time.sleep(120)
print("filler list exhausted", flush=True)
