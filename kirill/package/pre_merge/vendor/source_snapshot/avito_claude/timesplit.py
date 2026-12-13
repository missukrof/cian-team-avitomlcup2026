import json, numpy as np, datetime as dt

P = "work/tmp/avito_claude/packed"
f = lambda t: dt.datetime.utcfromtimestamp(int(t)).strftime("%m-%d %H:%M")
ts = {s: np.load(f"{P}/{s}/timestamp.npy") for s in ["train", "val", "test"]}
for s, t in ts.items():
    print(s, len(t), f(t.min()), f(np.median(t)), f(t.max()))
te = np.sort(ts["test"])
cut = te[int(0.3 * len(te))]
print("public cutoff (30% of test feeds by time)", f(cut))
v = ts["val"]
print("val feeds before cutoff", int((v < cut).sum()), "after", int((v >= cut).sum()))
q = np.quantile(te, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])
vq = np.quantile(v, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])
print("test deciles", [f(x) for x in q])
print("val  deciles", [f(x) for x in vq])
