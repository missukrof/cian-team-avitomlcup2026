#!/usr/bin/env bash
set -uo pipefail
cd ${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack
SSH=(ssh -o ConnectTimeout=20 -o BatchMode=yes "${JH_HOST:?set JH_HOST}")
A=${WORK_ROOT:-.}/alt_2026-11-27
ARMS=${*:-"d0 d1 hr xd"}
for a in $ARMS; do
  sz=$(tools/rclone size --json "gdrive:avito_s10_v2/slot_x2b_$a.tar" 2> /dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('bytes', 0))" 2> /dev/null || echo 0)
  if [ "${sz:-0}" -lt 1000 ]; then echo "$a: slot empty - skipped"; continue; fi
  echo "$a: $((sz / 1048576)) MB -> hub"
  tools/rclone cat "gdrive:avito_s10_v2/slot_x2b_$a.tar" | "${SSH[@]}" "mkdir -p $A/x2/colab_b && cd $A/x2/colab_b && tar -xf -" || echo "$a: transfer FAILED"
done
tools/rclone cat "gdrive:avito_s10_v2/slot_x2b_logs.tar" 2> /dev/null | "${SSH[@]}" "mkdir -p $A/x2/colab_b/logs && cd $A/x2/colab_b/logs && tar -xf - 2> /dev/null" || true
"${SSH[@]}" "bash -s" <<'EOS'
A=${WORK_ROOT:-.}/alt_2026-11-27; C=$A/x2/colab_b; X=$A/x2/colab; P=${PY_TORCH:-python3}
cd $A/code6 || exit 1
[ -f ln/arm_judge.py ] || { echo "code5 has no ln/arm_judge.py - copy the current ln/ first"; exit 1; }
AJ() { tag=$1; shift; $P -m ln.arm_judge "$@" --out $C/judge_$tag.json > $C/judge_$tag.txt 2>&1; echo "== $tag"; sed 's/^/  /' $C/judge_$tag.txt; }
[ -f $C/d1/hold_natural.npy ] && [ -f $C/d0/hold_natural.npy ] && AJ d --ctl $C/d0 --x $C/d1
[ -f $C/hr/hold_natural.npy ] && { [ -f $X/ctl1/hold_natural.npy ] && AJ hr --ctl $X/ctl1 --x $C/hr || echo "hr: pilot ctl1 not on the hub yet"; }
if [ -f $C/xd/hold_x2off_public.npy ]; then
  if [ -f $X/xb0/hold_natural.npy ]; then
    $P -m ln.x2_judge --ctl $X/xb0 --x $C/xd --layer $A/x2/layer --out $C/judge_xd.json > $C/judge_xd.txt 2>&1
    echo "== xd (dense pool) vs twin xb0"; grep -h "hold-out\|members with X2 - control\|adj over\|layer - control\|P1 \|P2 \|P3 \|check:\|WARNING\|RULES" $C/judge_xd.txt | sed 's/^ */  /'
    [ -f $X/judge_xb.txt ] && { echo "== pilot xb (normal pool) vs twin xb0, for comparison"; grep -h "members with X2 - control\|P2 \|RULES" $X/judge_xb.txt | sed 's/^ */  /'; }
  else echo "xd: pilot xb0 not on the hub yet"; fi
  $P -m ln.x2_deliver --runs $C/xd --out $C/deliv_xd --name xd | tail -4
fi
cd $A/judge && export ALT_H=$A/judge/H/ OMP_NUM_THREADS=6 POLARS_MAX_THREADS=6
for m in d1 hr ctl1; do
  d=$C/$m; [ $m = ctl1 ] && d=$X/ctl1
  [ -f $d/val_fresh.npy ] && { $P -I re/r53_member.py $m $C/members.tsv $d > $C/r53_$m.log 2>&1; echo "== member $m over alt10:"; grep -h "single\|corr\|honest\|HONEST\|RULE" $C/r53_$m.log | head -8 | sed 's/^/  /'; }
done
if [ -d $C/deliv_xd ]; then
  for k in adj ln; do $P -I re/r60_x2layer_val.py $C/deliv_xd xd$k > $C/r60_xd$k.log 2>&1; echo "== val over alt10, xd$k:"; grep HONEST $C/r60_xd$k.log | sed 's/^/  /'; done
fi
EOS
