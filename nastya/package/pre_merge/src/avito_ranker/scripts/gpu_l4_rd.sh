#!/bin/bash
set -u
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; RDD=rd_data
DRY="${RD_DRY:-0}"; ARMS="${RD_ARMS:-KC KF1 DW PE}"
mkdir -p logs
decide() { echo "[$(ts)] $*" | tee -a logs/rd_decisions.txt; }

fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }
done
for b in sp st cv; do for s in train val test; do
  npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing or broken $OUT/xext_${s}_${b}.npz (block $b)"; fail=1; }
done; done
for f in xext_val_st_c2 xext_val_st_c5 xext_val_cv_c2 xext_val_cv_c5; do
  npz_ok "$OUT/$f.npz" || { echo "missing $OUT/$f.npz (the ageing blocks of stage AV)"; fail=1; }
done
{ [ -f "$OUT/teacher_k3cv_train.npy" ] && [ -f "$OUT/teacher_k3cv_train.json" ]; } || { echo "no $OUT/teacher_k3cv_train.npy / .json"; fail=1; }
( cd $RDD && sha256sum -c --quiet RD_DATA.sha256 ) || { echo "rd_data files missing or changed (RD_DATA.sha256)"; fail=1; }
[ -f scripts/score_train_feeds.py ] || { echo "no scripts/score_train_feeds.py"; fail=1; }
HELP=$($AR --config $C nn-train --help 2>&1)
for o in --teacher-focal --exclude-feeds --feed-weight-file --feed-weight-col --pos-end --max-steps --skip-test --extra --teacher --label; do
  grep -q -- "$o" <<< "$HELP" || { echo "nn-train has no $o (install avito-ranker-code-ke-tm-rf-patch.zip)"; fail=1; }
done
$AR --config $C rescore --help 2>&1 | grep -q -- "--extra-tag" || { echo "rescore has no --extra-tag"; fail=1; }
old=$(ls "$OUT"/NN_RDt4_ep4_*_last_val.parquet 2>/dev/null | head -3)
[ -z "$old" ] || { echo "outputs of this stage exist already: $old"; fail=1; }
for a in $ARMS; do case $a in KC|KF1|DW|PE) ;; *) echo "unknown arm $a"; fail=1 ;; esac; done
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage RD pre-check failed - nothing started"; exit 1; }
echo "[$(ts)] stage RD pre-check passed (arms: $ARMS)"
[ "$DRY" = 1 ] && { echo "[$(ts)] RD_DRY=1: stop after the pre-check"; exit 0; }
need_free_gb 3 || exit 1
decide "stage RD: arms $ARMS x seeds 0 1, every run without dval | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB | used memory $(mem_used_mb) MB"

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
B=(--label NN_RDt4_ep4 --epochs 4 --num-emb ple "${POS[@]}" --teacher k3cv --kd-weight 0.5 --extra sp --extra st --extra cv
   --exclude-feeds "$RDD/train_exclude_dval.parquet")
arm_args() {
  case $1 in
    KC) echo "" ;;
    KF1) echo "--teacher-focal 1" ;;
    DW) echo "--feed-weight-file $RDD/train_domain_weights.parquet --feed-weight-col w_core5" ;;
    PE) echo "--pos-end" ;;
  esac
}
lastlog() {
  .venv/bin/python -I -c "import glob, json, sys; f = sorted(glob.glob(sys.argv[1])); v = json.load(open(f[0]))[-1].get(sys.argv[2], float('nan')) if f else float('nan'); print(v)" \
    "$OUT/${1}_*_log.json" "$2"
}

rm -f "$OUT"/NN_RDsmoke*
for a in $ARMS; do
  if step "rd_smoke_$a" $AR --config $C nn-train --seed 0 "${B[@]/NN_RDt4_ep4/NN_RDsmoke$a}" $(arm_args $a) --epochs 1 --max-steps 30 --skip-test; then
    l=$(lastlog "NN_RDsmoke$a" loss); k=$(lastlog "NN_RDsmoke$a" kd_loss)
    .venv/bin/python -I -c "import math, sys; sys.exit(0 if all(math.isfinite(float(v)) for v in sys.argv[1:]) else 1)" "$l" "$k" \
      || { decide "RD0 smoke $a: loss $l, kd_loss $k - not finite, stage stopped"; exit 1; }
    decide "RD0 smoke $a: loss $l, kd_loss $k - PASS"
  else
    decide "RD0 smoke $a FAILED (see >>> rd_smoke_$a) - stage stopped"; exit 1
  fi
done
grep -h "excluded train feeds" logs/*rd_smoke_KC* 2>/dev/null | tail -1 | sed 's/^/   /' | tee -a logs/rd_decisions.txt
rm -f "$OUT"/NN_RDsmoke*

stems=()
for s in 0 1; do
  for a in $ARMS; do
    need_free_gb 2 || { decide "disk below 2 GB - stopped before $a s$s"; break 2; }
    mark=$(mktemp -p logs rd_mark.XXXX)
    if step "rd_${a}_s$s" $AR --config $C nn-train --seed "$s" "${B[@]}" $(arm_args $a); then
      found=$(find "$OUT" -maxdepth 1 -newer "$mark" -name "NN_RDt4_ep4_*_s${s}_last_val.parquet" | head -2)
      if [ "$(echo "$found" | grep -c .)" = 1 ]; then
        st=$(basename "$found" _val.parquet); stems+=("$st"); decide "RD run $a s$s: $st"
        for k in 2 5; do
          if step "rd_rescore_${a}_s${s}_c$k" $AR --config $C rescore --model "$OUT/$st.pt" --split val --label "${st}_agedc$k" --extra-tag "c$k"; then
            mv -f "$OUT/${st}_agedc${k}_val.parquet" "$OUT/${st}_val_s$k.parquet" && decide "   aged c$k -> ${st}_val_s$k.parquet"
          else
            decide "WARNING: rescore c$k of $st failed"
          fi
        done
        if step "rd_dval_${a}_s$s" .venv/bin/python -I scripts/score_train_feeds.py "$C" "$OUT/$st.pt" "$RDD/dval_feeds.parquet" "$OUT/${st}_dval.parquet"; then
          decide "   dval -> ${st}_dval.parquet"
        else
          decide "WARNING: dval scoring of $st failed"
        fi
      else
        decide "WARNING: RD run $a s$s finished but its _last_val file was not found uniquely: '$found'"
      fi
    else
      decide "WARNING: RD run $a s$s failed (see >>> / <<<)"
    fi
    rm -f "$mark"
  done
done
printf '%s\n' "${stems[@]}" > logs/rd_stems.txt

.venv/bin/python -I - "$OUT" logs/rd_stems.txt <<'PY' | tee -a logs/rd_decisions.txt
import sys
from pathlib import Path
import numpy as np, polars as pl
from avito_ranker.metrics import per_feed_ndcg_fast
out, stems = Path(sys.argv[1]), [l.strip() for l in open(sys.argv[2]) if l.strip()]
z = np.load(out / "feeds_val.npz"); fe = np.repeat(z["feed_id"], np.diff(z["offsets"])).astype(np.int64)
y = z["target"].astype(np.float64); day = np.repeat(z["day"], np.diff(z["offsets"]))
key = pl.DataFrame({"feed_id": fe, "item_id": z["item_id"].astype(np.int64)}).with_row_index("r")
def val_nd(stem, m):
    d = pl.read_parquet(out / f"{stem}_val.parquet").select(pl.col("feed_id").cast(pl.Int64), pl.col("item_id").cast(pl.Int64), "score")
    s = key.join(d, on=["feed_id", "item_id"], how="left").sort("r")["score"].to_numpy().astype(np.float64)
    return per_feed_ndcg_fast(fe[m], y[m], s[m])[1]
def dval_nd(stem):
    p = out / f"{stem}_dval.parquet"
    if not p.exists():
        return None
    d = pl.read_parquet(p).sort("feed_id", maintain_order=True)
    return per_feed_ndcg_fast(d["feed_id"].to_numpy(), d["target"].to_numpy().astype(np.float64), d["score"].to_numpy().astype(np.float64))[1]
A, Bm = day < 20720, day >= 20720
def arm_of(st):
    return "KF1" if "_tf1" in st else "DW" if "_fw" in st else "PE" if "_pe" in st else "KC"
res = {st: (val_nd(st, A), val_nd(st, Bm), dval_nd(st)) for st in stems}
for st, (a, b, dv) in res.items():
    print(f"RD1 {arm_of(st):3s} {st[-40:]}: val-A {a.mean():.5f} val-B {b.mean():.5f} dval {'-' if dv is None else f'{dv.mean():.5f}'}")
for s in ("_s0_", "_s1_"):
    ctl = [st for st in stems if s in st and arm_of(st) == "KC"]
    if not ctl:
        continue
    ca, cb, cd = res[ctl[0]]
    for st in [x for x in stems if s in x and arm_of(x) != "KC"]:
        a, b, dv = res[st]
        dd = "" if dv is None or cd is None else f" dval {np.mean(dv - cd):+.5f} ± {np.std(dv - cd) / np.sqrt(len(dv)):.5f}"
        print(f"RD1 {arm_of(st)} seed {s.strip('_')}: arm - control val-A {a.mean() - ca.mean():+.5f} val-B {b.mean() - cb.mean():+.5f}{dd}")
PY

if [ ${#stems[@]} -gt 0 ]; then
  .venv/bin/python -I - "$OUT" logs/rd_stems.txt <<'PY'
import hashlib, os, sys, zipfile
from pathlib import Path
out, stems = Path(sys.argv[1]), [l.strip() for l in open(sys.argv[2]) if l.strip()]
names = []
for st in stems:
    for suf in ("_val.parquet", "_test.parquet", "_val_s2.parquet", "_val_s5.parquet", "_dval.parquet", ".pt"):
        if (out / f"{st}{suf}").exists():
            names.append(out / f"{st}{suf}")
    base = st[: -len("_last")] if st.endswith("_last") else st
    names += list(out.glob(f"{base}_log.json"))
names += [Path(p) for p in ("logs/rd_decisions.txt", "logs/rd_stems.txt") if Path(p).exists()]
dst = Path("results_l4_rd.zip")
with zipfile.ZipFile(str(dst) + ".part", "w", zipfile.ZIP_STORED) as z:
    for p in names:
        z.write(p)
os.replace(str(dst) + ".part", dst)
print(f"{dst}: {len(names)} files, {dst.stat().st_size / 1e6:.0f} MB, sha256 {hashlib.sha256(dst.read_bytes()).hexdigest()[:16]}")
PY
  sha256sum results_l4_rd.zip > logs/rd_files.sha256
fi
decide "stage RD done: ${#stems[@]} students (logs/rd_stems.txt), archive results_l4_rd.zip"
echo "$(ts) ${#stems[@]}" > logs/rd_done.txt
