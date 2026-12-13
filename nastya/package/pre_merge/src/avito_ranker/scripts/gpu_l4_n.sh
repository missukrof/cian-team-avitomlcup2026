#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; X=$OUT/extra_src
CUTS="${GPU_N_CUTS:-c2:20713 c5:20710}"
STATS="${GPU_N_STATS:-$X/item_stats_val}"
TAGS=$(for spec in $CUTS; do printf '%s ' "${spec%%:*}"; done)
PT=tower_pd0.3_aux0.5
STEMS=("NN_Kt4_ep6_b_hist_xsp-st-v5_ple_${PT}_kd0.5_n22rel_wa_s0_last" "NN_Kt4_ep6_b_hist_xsp-st-v5_${PT}_kd0.5_n22rel_wa_s0_last"
       "NN_Kt4_ep6_b_hist_xsp-st-v5_${PT}_kd0.5_n22rel_wa_s1_last"
       "NN_Mt4_ep4_b_hist_xsp-st-cv_ple_${PT}_kd0.5_k3cv_wa_s0_last" "NN_Mt4_ep4_b_hist_xsp-st-cv_ple_${PT}_kd0.5_k3cv_wa_s1_last"
       "NN_Mt4_ep6_b_hist_xsp-st-cv_ple_${PT}_kd0.5_k3cv_wa_s0_last" "NN_Mt4_ep6_b_hist_xsp-st-cv_${PT}_kd0.5_k3cv_wa_s0_last"
       "NN_Mt4_ep6_b_hist_xsp-st-cv_${PT}_kd0.5_k3cv_wa_s1_last")

fail=0
for f in feeds_val hist_val xext_val_sp xext_val_st xext_val_v5 xext_val_cv; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }
done
for b in st cv; do
  [ -f "$OUT/xext_${b}.json" ] && npz_ok "$OUT/xext_${b}_edges.npz" || { echo "no $OUT/xext_${b}.json / xext_${b}_edges.npz (the block's train edges)"; fail=1; }
done
for s in "${STEMS[@]}"; do [ -f "$OUT/$s.pt" ] || { echo "missing student $OUT/$s.pt"; fail=1; }; done
for f in scan.json item_day.parquet cat_day.parquet; do
  [ -f "$STATS/$f" ] || { echo "no $STATS/$f: unzip ../n0-item-stats-val.zip (commands_t4.sh 26.1) or set GPU_N_STATS"; fail=1; }
done
[ -d "$X/cv_val" ] || echo "note: no own cv val source $X/cv_val (the laptop then checks the V0 / V10 inputs against the №34 / №35 files only)"
$AR --config $C extra-build --help | grep -q -- "--cutoff-day" || { echo "extra-build has no --cutoff-day: unpack the stage-N code"; fail=1; }
$AR --config $C extra-build --help | grep -q -- "--stats-dir" || { echo "extra-build has no --stats-dir: unpack the stage-N code (patch 2)"; fail=1; }
$AR --config $C nn-extra-encode --help | grep -q -- "--reuse-edges" || { echo "nn-extra-encode has no --reuse-edges: unpack the stage-N code"; fail=1; }
for spec in $CUTS; do
  case "$spec" in *:2070[2-9]|*:2071[0-5]) ;; *) echo "bad cut spec $spec (tag:day, day 20702..20715)"; fail=1 ;; esac
done
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage N0 pre-check failed - nothing started"; exit 1; }
need_free_gb 3 || exit 1
mkdir -p logs; : > logs/n_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/n_decisions.txt; }
decide "stage N0: cuts $CUTS | ${#STEMS[@]} students | item stats $STATS | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

rm -rf "$X/st_val_chk"; rm -f "$OUT/xext_val_st_chk.npz"
step n_build_st_val_chk $AR --config $C extra-build --kind st --split val --tag chk --stats-dir "$STATS" || exit 1
step n_encode_st_chk $AR --config $C nn-extra-encode --name st --reuse-edges --tagged "val:chk=$X/st_val_chk" || exit 1
.venv/bin/python -I - "$OUT" <<'PY' 2>&1 | tee -a logs/n_decisions.txt
import sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[1])
with np.load(out / "xext_val_st.npz") as a, np.load(out / "xext_val_st_chk.npz") as b:
    assert str(a["fingerprint"]) == str(b["fingerprint"]), "the two blocks are aligned to different stores"
    cols = [str(c) for c in a["columns"]]
    assert cols == [str(c) for c in b["columns"]], "columns differ"
    xa, xb = a["x"].astype(np.float32), b["x"].astype(np.float32)
d = xa != xb
share = d.mean(0)
seen = cols.index("x_st_it_seen")
worst = int(share.argmax())
ok = d[:, seen].sum() == 0 and share.max() <= 1e-3
print(f"CONTROL own st block from the item stats vs xext_val_st.npz: {len(xa):,} rows; it_seen differs on {int(d[:, seen].sum())} rows; "
      f"worst column {cols[worst]} differs on {share[worst]:.2e} of rows (max |diff| {np.abs(xa - xb).max():.3g}); "
      f"rows with any difference {d.any(1).mean():.2e} -> {'REPRODUCED' if ok else 'NOT REPRODUCED'}")
sys.exit(0 if ok else 3)
PY
[ "${PIPESTATUS[0]}" -eq 0 ] || { decide "stage N0 stopped: the item stats do not reproduce the students' st block (see CONTROL above)"; exit 1; }
rm -rf "$X/st_val_chk"; rm -f "$OUT/xext_val_st_chk.npz"

TS=(); TC=()
for spec in $CUTS; do
  tag=${spec%%:*}; day=${spec##*:}
  rm -rf "$X/st_val_$tag" "$X/cv_val_$tag"
  step "n_build_st_val_$tag" $AR --config $C extra-build --kind st --split val --tag "$tag" --cutoff-day "$day" --stats-dir "$STATS" || exit 1
  step "n_build_cv_val_$tag" $AR --config $C extra-build --kind cv --split val --tag "$tag" --cutoff-day "$day" || exit 1
  TS+=(--tagged "val:$tag=$X/st_val_$tag"); TC+=(--tagged "val:$tag=$X/cv_val_$tag")
done
step n_encode_st $AR --config $C nn-extra-encode --name st --reuse-edges "${TS[@]}" || exit 1
step n_encode_cv $AR --config $C nn-extra-encode --name cv --reuse-edges "${TC[@]}" || exit 1

fails=0
for s in "${STEMS[@]}"; do
  step "n_own_$s" $AR --config $C rescore --model "$OUT/$s.pt" --split val --label "${s}_own" || fails=$((fails + 1))
  for tag in $TAGS; do
    step "n_${tag}_$s" $AR --config $C rescore --model "$OUT/$s.pt" --split val --extra-tag "$tag" --label "${s}_$tag" || fails=$((fails + 1))
  done
done
[ "$fails" -eq 0 ] || decide "WARNING: $fails rescores failed (see >>> / <<< lines above)"

.venv/bin/python -I - "$OUT" "$TAGS" "${STEMS[@]}" <<'PY' 2>&1 | tee -a logs/n_decisions.txt
import sys
from pathlib import Path
import numpy as np, polars as pl
sys.path.insert(0, ".")
from avito_ranker.metrics import per_feed_ndcg_fast
from avito_ranker.submission import blend_scores
out, tags, stems = Path(sys.argv[1]), sys.argv[2].split(), sys.argv[3:]
with np.load(out / "feeds_val.npz") as z:
    fid, off, iid, y, day = z["feed_id"].astype(np.int64), z["offsets"], z["item_id"].astype(np.int64), z["target"].astype(np.float64), z["day"]
m = np.diff(off); fe = np.repeat(fid, m); isb = np.repeat(day >= 20720, m)
def score(path):                       # rescore writes the store order (scores_frame); other files are aligned on the keys
    d = pl.read_parquet(path).select(pl.col("feed_id").cast(pl.Int64), pl.col("item_id").cast(pl.Int64), pl.col("score").cast(pl.Float64))
    if np.array_equal(d["feed_id"].to_numpy(), fe) and np.array_equal(d["item_id"].to_numpy(), iid):
        return d["score"].to_numpy()
    j = pl.DataFrame({"feed_id": fe, "item_id": iid}).with_row_index("r").join(d, on=["feed_id", "item_id"], how="left").sort("r")
    assert j.height == len(fe) and j["score"].null_count() == 0, f"{path}: keys differ from feeds_val.npz"
    return j["score"].to_numpy()
def nd(s):
    return [per_feed_ndcg_fast(fe[h], y[h], s[h])[1] for h in (~isb, isb)]
X = out / "extra_src"
for tag in tags:
    st = pl.read_parquet(sorted((X / f"st_val_{tag}").glob("*.parquet")), columns=["it_seen"])["it_seen"].mean()
    cv = pl.read_parquet(sorted((X / f"cv_val_{tag}").glob("*.parquet")), columns=["n20"])["n20"]
    print(f"coverage {tag}: rows with item statistics {st:.4f} (own 0.6543), with n20 > 0 {(cv > 0).mean():.4f}")
if (X / "cv_val").is_dir():
    print(f"coverage own: rows with n20 > 0 {(pl.read_parquet(sorted((X / 'cv_val').glob('*.parquet')), columns=['n20'])['n20'] > 0).mean():.4f}")
try:   # the coverage the students TRAINED on: it_seen of the train st block (random lag 3-9 days by feed), by train day and by lag
    with np.load(out / "xext_train_st.npz") as zt:
        seen_tr = zt["x"][:, [str(c) for c in zt["columns"]].index("x_st_it_seen")] > 0.5
    with np.load(out / "feeds_train.npz") as zf:
        m_tr = np.diff(zf["offsets"])
        tday, tfid = np.repeat(zf["day"].astype(np.int64), m_tr), np.repeat(zf["feed_id"].astype(np.int64), m_tr)
    lag = 3 + (tfid.astype(np.uint64) * np.uint64(2246822519)) % np.uint64(2 ** 32) % np.uint64(7)   # extras/stale_stats.feed_lag
    print(f"train st coverage (what the students trained on): {seen_tr.mean():.4f}; by day "
          + ", ".join(f"{d}: {seen_tr[tday == d].mean():.3f}" for d in np.unique(tday))
          + "; by lag " + ", ".join(f"{int(l)}: {seen_tr[lag == l].mean():.3f}" for l in np.unique(lag)))
    del seen_tr, tday, tfid, lag
except Exception as e:  # information only
    print(f"train st coverage: not computed ({e})")
have = {v: [] for v in ["own", *tags]}
print("student | own vs stored: max |diff| | val-A own -> " + " / ".join(tags) + " | val-B own -> " + " / ".join(tags))
for s in stems:
    paths = {v: out / f"{s}_{v}_val.parquet" for v in have}
    if not all(p.exists() for p in paths.values()):
        print(f"{s}: missing score files - skipped"); continue
    sc = {v: score(p) for v, p in paths.items()}
    for v in have:
        have[v].append(sc[v])
    stored = out / f"{s}_val.parquet"
    rep = f"{np.abs(sc['own'] - score(stored)).max():.2e}" if stored.exists() else "no stored file"
    n = {v: nd(sc[v]) for v in sc}
    print(f"{s}: {rep} | val-A {n['own'][0].mean():.5f} -> " + " / ".join(f"{(n[t][0] - n['own'][0]).mean():+.5f}" for t in tags)
          + f" | val-B {n['own'][1].mean():.5f} -> " + " / ".join(f"{(n[t][1] - n['own'][1]).mean():+.5f}" for t in tags))
if len(have["own"]) == len(stems):
    key = {v: blend_scores(fe, have[v], "rank") for v in have}
    n = {v: nd(key[v]) for v in key}
    for t in tags:
        for h, name in ((0, "val-A"), (1, "val-B")):
            d = n[t][h] - n["own"][h]
            print(f"TAX eight-student key, {t}, {name}: {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f} (own {n['own'][h].mean():.5f})")
PY
files=()
for s in "${STEMS[@]}"; do for v in own $TAGS; do f="$OUT/${s}_${v}_val.parquet"; [ -f "$f" ] && files+=("$f"); done; done
for tag in $TAGS; do files+=("$X/st_val_$tag" "$X/cv_val_$tag"); done
[ -d "$X/cv_val" ] && files+=("$X/cv_val")
files+=("$OUT/xext_st.json" "$OUT/xext_cv.json" logs/n_decisions.txt)
[ -f logs/t4_N.log ] && files+=(logs/t4_N.log)
rm -f results_l4_n0.zip
zip -qr results_l4_n0.zip "${files[@]}" && decide "packed results_l4_n0.zip ($(du -h results_l4_n0.zip | cut -f1)): ${#files[@]} entries"
decide "stage N0 done"
