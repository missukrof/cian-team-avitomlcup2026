# Future-feed features: for feed A with later feed(s) B of the same person, describe what happened to A's candidates after A.
import sys, os, json, time
import numpy as np

D = "work/fresh_1113/data"
NAMES = [
    "has_fut",
    "fut_hit",
    "fut_hit_cnt",
    "fut_hit_t1",
    "fut_hit_t4",
    "fut_hit_t7",
    "fut_hit_toth",
    "fut_hit_src",
    "fut_hit_order",
    "fut_recand",
    "fut_n_new",
    "fut_aligned",
    "fut_dt_h",
    "fut_cat_cnt",
    "fut_cat_share",
    "fut_nB",
    "fut_hit_any_src2",
    "fut_first_new_is_hit",
]


def load(split):
    L = lambda n: np.load(f"{D}/{split}/{n}.npy", mmap_mode="r")
    s = {k: np.array(L(k)) for k in ["feed_id", "ts", "user_id", "M", "H"]}
    s["coff"] = np.r_[0, np.cumsum(s["M"])]
    s["hoff"] = np.r_[0, np.cumsum(s["H"])]
    for k in ["c_item_id", "c_cat", "h_item_id", "h_etype", "h_esrc", "h_cat"]:
        s[k] = L(k)
    return s


def ngram_links(s, G=5):
    N = len(s["M"])
    idx = {}
    for i in range(N):
        if s["H"][i] >= G:
            idx.setdefault(
                tuple(np.asarray(s["h_item_id"][s["hoff"][i] : s["hoff"][i] + G])), []
            ).append(i)
    out = {}
    for b in range(N):
        h = np.asarray(s["h_item_id"][s["hoff"][b] : s["hoff"][b + 1]])
        for k in range(0, len(h) - G + 1):
            key = tuple(h[k : k + G])
            if key in idx:
                for a in idx[key]:
                    if a != b and (
                        s["ts"][a] < s["ts"][b] or (s["ts"][a] == s["ts"][b] and k > 0)
                    ):
                        out.setdefault(a, set()).add(b)
    return out


def id_links(s, max_dt=None, max_next=3, only=None):
    o = np.lexsort((s["ts"], s["user_id"]))
    u = s["user_id"][o]
    out = {}
    n = len(o)
    for j in range(n - 1):
        if u[j] == 0:
            continue
        a = o[j]
        if only is not None and not only[a]:
            continue
        t = j + 1
        while t < n and u[t] == u[j] and t - j <= max_next:
            b = o[t]
            if max_dt is None or s["ts"][b] - s["ts"][a] <= max_dt:
                out.setdefault(a, set()).add(b)
            t += 1
    return out


def build(s, links, G=5):
    NC = int(s["coff"][-1])
    X = np.zeros((NC, len(NAMES)), np.float32)
    hasf = np.zeros(len(s["M"]), bool)
    for a, Bs in links.items():
        ca = np.asarray(s["c_item_id"][s["coff"][a] : s["coff"][a + 1]])
        cc = np.asarray(s["c_cat"][s["coff"][a] : s["coff"][a + 1]])
        ha = np.asarray(s["h_item_id"][s["hoff"][a] : s["hoff"][a + 1]])
        Bs = sorted(Bs, key=lambda b: s["ts"][b])
        x = np.zeros((len(ca), len(NAMES)), np.float32)
        x[:, 0] = 1
        x[:, 15] = len(Bs)
        done = np.zeros(len(ca), bool)
        first = True
        for b in Bs:
            hb = np.asarray(s["h_item_id"][s["hoff"][b] : s["hoff"][b + 1]])
            tb = np.asarray(s["h_etype"][s["hoff"][b] : s["hoff"][b + 1]])
            sb = np.asarray(s["h_esrc"][s["hoff"][b] : s["hoff"][b + 1]])
            cb = np.asarray(s["h_cat"][s["hoff"][b] : s["hoff"][b + 1]])
            g = min(G, len(ha))
            k = len(hb)
            al = 0
            if g > 0:
                for kk in range(0, len(hb) - g + 1):
                    if hb[kk] == ha[0] and np.array_equal(hb[kk : kk + g], ha[:g]):
                        k = kk
                        al = 1
                        break
            ni = hb[:k]
            nt = tb[:k]
            ns = sb[:k]
            ncat = cb[:k]
            if first:
                x[:, 10] = k
                x[:, 11] = al
                x[:, 12] = (s["ts"][b] - s["ts"][a]) / 3600.0
                if k > 0:
                    cnt = np.bincount(ncat.astype(np.int64), minlength=64)
                    x[:, 13] = cnt[cc.astype(np.int64)]
                    x[:, 14] = x[:, 13] / k
                first = False
            x[:, 9] = np.maximum(
                x[:, 9],
                np.isin(
                    ca, np.asarray(s["c_item_id"][s["coff"][b] : s["coff"][b + 1]])
                ),
            )
            if k > 0:
                hit = np.isin(ca, ni) & ~done
                for j in np.flatnonzero(hit):
                    w = np.flatnonzero(ni == ca[j])
                    e = w[-1]  # oldest new event on this item = first after A
                    x[j, 1] = 1
                    x[j, 2] = len(w)
                    x[j, 3] = (nt[w] == 1).any()
                    x[j, 4] = (nt[w] == 4).any()
                    x[j, 5] = (nt[w] == 7).any()
                    x[j, 6] = (~np.isin(nt[w], [1, 4, 7])).any()
                    x[j, 7] = ns[e]
                    x[j, 8] = (k - 1 - e) / max(k, 1)
                    x[j, 16] = (ns[w] == 2).any()
                    x[j, 17] = float(e == k - 1)
                done |= hit
        X[s["coff"][a] : s["coff"][a + 1]] = x
        hasf[a] = True
    return X, hasf


if __name__ == "__main__":
    split = sys.argv[1]
    t0 = time.time()
    s = load(split)
    if split == "train":
        sel = np.load(sys.argv[2])  # feed indices of interest (sorted)
        only = np.zeros(len(s["M"]), bool)
        only[sel] = True
        links = id_links(s, max_dt=4 * 86400, max_next=3, only=only)
    else:
        links = id_links(s)
        ng = ngram_links(s)
        for a, v in ng.items():
            links.setdefault(a, set()).update(v)
    print(split, "feeds with future:", len(links), round(time.time() - t0), flush=True)
    X, hasf = build(s, links)
    os.makedirs(f"{D}/leak", exist_ok=True)
    if split == "train":
        rows = np.concatenate([np.arange(s["coff"][i], s["coff"][i + 1]) for i in sel])
        np.save(f"{D}/leak/{split}_X.npy", X[rows])
        np.save(f"{D}/leak/{split}_hasf.npy", hasf[sel])
    else:
        np.save(f"{D}/leak/{split}_X.npy", X)
        np.save(f"{D}/leak/{split}_hasf.npy", hasf)
    json.dump(NAMES, open(f"{D}/leak/names.json", "w"))
    print("saved", X.shape, hasf.sum(), round(time.time() - t0), flush=True)
