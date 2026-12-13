import numpy as np

P = "work/tmp/avito_claude/packed"


def rows(split):
    nc = np.load(f"{P}/{split}/n_cand.npy")
    ts = np.load(f"{P}/{split}/timestamp.npy")
    return (
        np.repeat(ts, nc),
        np.load(f"{P}/{split}/c_stats.npy", mmap_mode="r"),
        np.load(f"{P}/{split}/c_f.npy", mmap_mode="r"),
    )


tv, sv, fv = rows("val")
tt, st, ft = rows("test")
cut = np.sort(np.load(f"{P}/test/timestamp.npy"))[int(0.3 * 28595)]
groups = {
    "val 21-22.09": (sv, fv, tv < np.median(tv)),
    "val 24.09": (sv, fv, tv >= np.median(tv)),
    "public 25-27.09": (st, ft, tt < cut),
    "private 27-29.09": (st, ft, tt >= cut),
}
print(
    f"{'':18s} {'in train':>9s} {'train pos>0':>11s} {'ctr col5':>9s} {'hist users>0':>12s} {'log hist users':>14s} {'f4 age':>7s} {'f5':>6s}"
)
for name, (s, f, m) in groups.items():
    x = np.asarray(s[m])
    ff = np.asarray(f[m]).astype(np.float32)
    print(
        f"{name:18s} {(x[:, 0] > 0).mean():9.3f} {(x[:, 3] > 0).mean():11.3f} {x[:, 5].mean():9.4f} {(x[:, 16] > 0).mean():12.3f} {np.log1p(x[:, 16]).mean():14.3f} {ff[:, 3].mean():7.3f} {ff[:, 4].mean():6.3f}"
    )
