#!/usr/bin/env bash
set -uo pipefail
cd ${MAIN_DATA_ROOT:-.}
SSH=(ssh -o ConnectTimeout=20 -o BatchMode=yes "${JH_HOST:?set JH_HOST}")
A=${WORK_ROOT:-.}/alt_2026-11-27
ARMS=${*:-"cfx cfo cfe cfc"}
sz=$(tools/rclone size --json "gdrive:avito_s10_v2/slot_cf_results.tar" 2> /dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('bytes', 0))" 2> /dev/null || echo 0)
[ "${sz:-0}" -gt 1000 ] || { echo "slot_cf_results.tar is empty (or rclone needs a reconnect)"; exit 1; }
echo "slot: $((sz / 1048576)) MB -> hub"
tools/rclone cat "gdrive:avito_s10_v2/slot_cf_results.tar" | "${SSH[@]}" "mkdir -p $A/cf/colab && cd $A/cf/colab && tar -xf -" || { echo "transfer FAILED"; exit 1; }
scp -q -o BatchMode=yes ${WORK_ROOT:-.}/cf/judge_pair.py "${JH_HOST:?set JH_HOST}:$A/cf/judge_pair.py"
"${SSH[@]}" "ARMS='$ARMS' bash -s" <<'EOS'
A=${WORK_ROOT:-.}/alt_2026-11-27; C=$A/cf/colab; P=${PY_TORCH:-python3}
for a in $ARMS; do
  [ -f $C/$a/scores.json ] || { echo "$a: not in the slot"; continue; }
  echo "== $a: $(tr -d '\n ' < $C/$a/scores.json)"
  OMP_NUM_THREADS=6 nice -n 10 $P -I $A/cf/judge_pair.py $C/$a $A/run_ln/t1 --twin-hold $A/x2/ctl_t1 --rows-val $C/rows_val.npz \
    --val-cand $A/store/val/cand.npz 2>&1 | sed 's/^/  pair /'
  ( cd $A/judge && ALT_H=$A/judge/H/ OMP_NUM_THREADS=6 POLARS_MAX_THREADS=6 nice -n 10 $P -I re/r53_member.py $a $C/r53_cf.tsv $C/$a --ref $A/run_ln/t1 ) 2>&1 | tail -12 | sed 's/^/  r53 /'
done
EOS
echo "deliveries: on the hub run  cd ${WORK_ROOT:-.} && ... ln/to_delivery.py  for the arms that pass (see LOG R81)"
