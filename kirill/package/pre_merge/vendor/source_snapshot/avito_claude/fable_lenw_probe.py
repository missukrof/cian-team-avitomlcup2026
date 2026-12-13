import numpy as np, json, sys

sys.path.insert(0, "work/avito_claude")
from train_nn import Split, ndcg_feed

RUNS = "work/avito_claude/runs"
out = {}
va = Split("val", stats=True)
te = Split("test", stats=True)


def frank(sp, s):
    r = np.empty(len(s))
    for i in range(len(sp)):
        a, b = sp.c_off[i], sp.c_off[i + 1]
        x = s[a:b].astype(np.float64)
        z = (x - x.mean()) / (x.std() + 1e-9)
        r[a:b] = x.argsort(kind="stable").argsort() / max(b - a - 1, 1) + 1e-7 * z
    return r


def raw(split, name):
    return np.load(f"{RUNS}/{name}/{split}_scores.npy").astype(np.float64)


def ld(sp, split, name):
    return frank(sp, raw(split, name))


LV = {
    "lag": (ld(va, "val", "ftval_lagc2_s0") + ld(va, "val", "ftval_lagc2_s1")) / 2,
    "main": (ld(va, "val", "ftval_t4c4_s0") + ld(va, "val", "ftval_t4c4_s1")) / 2,
    "s102": ld(va, "val", "seed102_lag/snapshots/c3"),
    "ssl": (
        ld(va, "val", "ftval_sslc1_lr1e-5_s0") + ld(va, "val", "ftval_sslc1_lr1e-5_s1")
    )
    / 2,
}
base = (LV["lag"] * 2 + LV["main"] * 2 + LV["s102"] * 2) / 6
n = len(va)
co = va.c_off
y = np.asarray(va.a["c_y"]).astype(np.float64)
ts = np.asarray(va.a["timestamp"])
half = ts < np.median(ts)


def nd(s):
    return np.array(
        [ndcg_feed(s[co[i] : co[i + 1]], y[co[i] : co[i + 1]]) for i in range(n)]
    )


nb = nd(base)
fid = np.repeat(np.arange(n), va.n_cand)
nc = va.n_cand


# вес SSL по длине ленты (2 и 3 корзины), перекрёстно по половинам времени; вариант замены s102 и добавки
def mix(wfeed, replace):
    w = wfeed[fid]
    return (
        ((LV["lag"] * 2 + LV["main"] * 2 + LV["ssl"] * w) / (4 + w))
        if replace
        else ((base * 6 + LV["ssl"] * w) / (6 + w))
    )


for replace in (False, True):
    for bins in ((20,), (20, 100)):
        b = np.searchsorted(np.array(bins), nc, side="right")
        gain = 0
        chosen = []
        for fit, ev in ((half, ~half), (~half, half)):
            best = np.zeros(len(bins) + 1)
            for k in range(len(bins) + 1):
                bw = None
                for w in (0, 0.5, 1, 2, 3, 4):
                    wf = np.zeros(n)
                    wf[b == k] = w
                    v = nd(mix(wf, replace))[fit & (b == k)].mean()
                    if bw is None or v > bw[0]:
                        bw = (v, w)
                best[k] = bw[1]
            wf = best[b]
            g = nd(mix(wf, replace))[ev].mean() - nb[ev].mean()
            gain += g / 2
            chosen.append(best.tolist())
        # сравнение с одним общим весом
        g1 = 0
        for fit, ev in ((half, ~half), (~half, half)):
            bw = None
            for w in (0, 0.5, 1, 2, 3, 4):
                wf = np.full(n, float(w))
                v = nd(mix(wf, replace))[fit].mean()
                if bw is None or v > bw[0]:
                    bw = (v, w)
            g1 += (nd(mix(np.full(n, bw[1]), replace))[ev].mean() - nb[ev].mean()) / 2
        out[f"ssl_w_by_len_{'replace' if replace else 'add'}_{len(bins) + 1}bins"] = {
            "oof_gain": round(float(gain), 5),
            "weights_by_half": chosen,
            "uniform_w_oof_gain": round(float(g1), 5),
        }
        print(out, flush=True)


# уверенность: энтропия softmax сырых скоров на ленту, val против test, по линиям
def ent(sp, s):
    e = np.empty(len(sp))
    for i in range(len(sp)):
        x = s[sp.c_off[i] : sp.c_off[i + 1]]
        p = np.exp(x - x.max())
        p /= p.sum()
        e[i] = -(p * np.log(p + 1e-12)).sum() / np.log(len(x))
    return e


for name in (
    "ftval_lagc2_s0",
    "ftval_sslc1_lr1e-5_s0",
    "seed102_lag/snapshots/c3",
    "ftval_t4c4_s0",
):
    ev = ent(va, raw("val", name))
    et = ent(te, raw("test", name))
    # по длине: сравнить на лентах 51-100
    mv = (va.n_cand >= 51) & (va.n_cand <= 100)
    mt = (te.n_cand >= 51) & (te.n_cand <= 100)
    out[f"entropy_{name}"] = {
        "val": round(float(ev.mean()), 4),
        "test": round(float(et.mean()), 4),
        "val_51_100": round(float(ev[mv].mean()), 4),
        "test_51_100": round(float(et[mt].mean()), 4),
        "val_topgap": round(
            float(
                np.mean(
                    [
                        np.sort(raw("val", name)[co[i] : co[i + 1]])[-1]
                        - np.sort(raw("val", name)[co[i] : co[i + 1]])[-2]
                        for i in range(n)
                    ]
                )
            ),
            4,
        ),
        "test_topgap": round(
            float(
                np.mean(
                    [
                        np.sort(raw("test", name)[te.c_off[i] : te.c_off[i + 1]])[-1]
                        - np.sort(raw("test", name)[te.c_off[i] : te.c_off[i + 1]])[-2]
                        for i in range(len(te))
                    ]
                )
            ),
            4,
        ),
    }
json.dump(out, open("logs/fable_lenw_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
