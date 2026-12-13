"""Probe: are item content embeddings versioned in time? train/item_embeddings has 81.6 M rows while candidates have ~12.5 M distinct
items: if one item_id maps to several embedding_idx across feeds, the embedding is a snapshot of the listing at feed time and
"the listing changed since the user saw it / since its last show" is a signal the model does not have. Measures on train candidates:
distinct embedding_idx per item, whether the idx grows with feed time (version order), label rate of a candidate whose embedding
differs from the one in its previous show to any user (changed listing) vs unchanged, and the same within the user's own history
(candidate item in history by item_id never happens, so: a history event whose item has a different embedding_idx than the same
item elsewhere in the history). Writes logs/fable_embver_probe.json."""

import json
import os
import time

import numpy as np

os.chdir("work/avito_claude")
PACK = "work/tmp/avito_claude/packed"
DATA = "work/avito_jupyter_bundle/work/data/competition"


def load(s):
    d = f"{PACK}/{s}"
    return {
        k: np.load(f"{d}/{k}.npy", mmap_mode="r")
        for k in json.load(open(f"{d}/meta.json"))
        if k != "feeds"
    }


t0 = time.time()
out = {}
tr = load("train")
nc = np.asarray(tr["n_cand"]).astype(np.int64)
ts = np.asarray(tr["timestamp"]).astype(np.int64)
y = np.asarray(tr["c_y"]).astype(np.int8)
item = np.asarray(tr["c_item"]).astype(np.int64)
emb = np.asarray(tr["c_emb"]).astype(np.int64)
cts = np.repeat(ts, nc)
ok = emb >= 0
out["train_cand_rows"] = int(len(item))
out["train_cand_emb_missing_share"] = round(float((~ok).mean()), 4)
# distinct (item, emb) pairs
pair = np.unique((item[ok] << 32) | emb[ok])
p_item = pair >> 32
u_item, n_ver = np.unique(p_item, return_counts=True)
out["train_distinct_items"] = int(len(u_item))
out["train_distinct_item_emb_pairs"] = int(len(pair))
out["versions_per_item_hist"] = {str(k): int((n_ver == k).sum()) for k in range(1, 6)}
out["versions_per_item_ge6"] = int((n_ver >= 6).sum())
out["items_with_multiple_versions_share"] = round(float((n_ver > 1).mean()), 4)
# does the embedding idx grow with time? per item with >= 2 versions: Spearman between emb idx and feed time over its shows
order = np.lexsort((cts[ok], item[ok]))
it_s, em_s, ts_s = item[ok][order], emb[ok][order], cts[ok][order]
start = np.flatnonzero(np.r_[True, it_s[1:] != it_s[:-1]])
ends = np.r_[start[1:], len(it_s)]
rng = np.random.default_rng(0)
multi = np.flatnonzero((ends - start) >= 5)
sel = rng.choice(multi, min(20000, len(multi)), replace=False)
rho, mono = [], []
for g in sel:
    a, b = start[g], ends[g]
    e, t = em_s[a:b], ts_s[a:b]
    if len(np.unique(e)) < 2:
        continue
    re, rt = np.argsort(np.argsort(e)), np.argsort(np.argsort(t))
    rho.append(np.corrcoef(re, rt)[0, 1])
    d = np.diff(e)
    mono.append(float((d >= 0).mean()))
out["emb_idx_vs_time_spearman_median"] = (
    round(float(np.median(rho)), 3) if rho else None
)
out["emb_idx_vs_time_spearman_mean"] = round(float(np.mean(rho)), 3) if rho else None
out["emb_idx_nondecreasing_step_share"] = (
    round(float(np.mean(mono)), 3) if mono else None
)
out["items_sampled_for_order"] = int(len(rho))
# label rate: embedding changed since the previous show of the item (to any user) vs not
prev_same_item = np.r_[False, it_s[1:] == it_s[:-1]]
changed = prev_same_item & (em_s != np.r_[-1, em_s[:-1]])
y_s = y[ok][order]
r = {}
for name, s in (
    ("first_show_of_item", ~prev_same_item),
    ("repeat_show_same_emb", prev_same_item & ~changed),
    ("repeat_show_emb_changed", changed),
):
    r[name] = {"rows": int(s.sum()), "label_rate": round(float(y_s[s].mean()), 5)}
# time since the previous show for changed / unchanged (hours)
gap = np.r_[0, np.diff(ts_s)] / 3600.0
r["gap_hours_median_changed"] = (
    round(float(np.median(gap[changed])), 2) if changed.any() else None
)
r["gap_hours_median_unchanged"] = round(
    float(np.median(gap[prev_same_item & ~changed])), 2
)
# controlling for the gap: label rate by gap bucket x changed
for lo, hi in ((0, 1), (1, 24), (24, 72), (72, 1e9)):
    for name, s in (("changed", changed), ("unchanged", prev_same_item & ~changed)):
        m = s & (gap >= lo) & (gap < hi)
        r[f"gap_{lo}_{hi}h_{name}"] = {
            "rows": int(m.sum()),
            "label_rate": round(float(y_s[m].mean()), 5) if m.any() else None,
        }
out["train_prev_show"] = r
# history: same item appearing with different embedding idx inside one user's history (listing changed between the user's events)
nh = np.asarray(tr["n_hist"]).astype(np.int64)
ho = np.concatenate([[0], np.cumsum(nh)])
h_item = tr["h_item"]
h_emb = tr["h_emb"]
sel = rng.choice(len(nh), 20000, replace=False)
n_items = n_rep = n_rep_changed = 0
for i in sel:
    a, b = ho[i], ho[i + 1]
    if b - a < 2:
        continue
    hi_ = np.asarray(h_item[a:b])
    he_ = np.asarray(h_emb[a:b])
    m = he_ >= 0
    hi_, he_ = hi_[m], he_[m]
    ui, inv, cnt = np.unique(hi_, return_inverse=True, return_counts=True)
    n_items += len(ui)
    rep = cnt > 1
    n_rep += int(rep.sum())
    if rep.any():
        pe = np.unique(hi_ * (1 << 32) + he_)
        pi, pc = np.unique(pe >> 32, return_counts=True)
        n_rep_changed += int((pc > 1).sum())
out["history_sample"] = {
    "feeds": 20000,
    "distinct_items": n_items,
    "items_repeated": n_rep,
    "repeated_items_with_changed_emb": n_rep_changed,
    "changed_share_among_repeated": round(n_rep_changed / max(n_rep, 1), 4),
}
# val / test: candidate embedding idx vs the idx of the same item in train shows (different tables per split -> compare vectors)
out["sec"] = round(time.time() - t0)
json.dump(out, open("logs/fable_embver_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
