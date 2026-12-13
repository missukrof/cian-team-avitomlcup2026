import os, json, glob

R = [
    "work/fresh5_1118/runs",
    "work/fresh4_1118/runs",
    "work/fresh3_1117/runs",
    "work/fresh2_1117/runs",
    "work/fresh_1113/runs",
]


def rd(n):
    for r in R:
        if os.path.isdir(f"{r}/{n}"):
            return f"{r}/{n}"


runs = open("work/fresh5_1118/src/c_t46z10_n6x8_runs.txt").read().strip().split(",")
names = sorted(set(x.split(":")[0] for x in runs))
d = rd(names[0])
print(names[0], d, sorted(os.listdir(d))[:30])
seen = {}


def cfg(n):
    d = rd(n)
    if d is None:
        return None, None
    for f in ["config.json", "args.json", "cfg.json"]:
        if os.path.exists(f"{d}/{f}"):
            return d, json.load(open(f"{d}/{f}"))
    return d, None


for n in names:
    d, c = cfg(n)
    print(
        n,
        "|",
        d,
        "|",
        None if c is None else {k: c[k] for k in list(c)[:0]},
        "| keys:",
        None
        if c is None
        else [
            k
            for k in c
            if any(
                s in k
                for s in [
                    "init",
                    "parent",
                    "from",
                    "load",
                    "resume",
                    "ckpt",
                    "xf",
                    "name",
                ]
            )
        ][:12],
    )
