#!/usr/bin/env bash
set -uo pipefail
cd ${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack
SSH=(ssh -o ConnectTimeout=20 -o BatchMode=yes "${JH_HOST:?set JH_HOST}")
A=${WORK_ROOT:-.}/alt_2026-11-27
ARMS=${*:-"ctl1 ctl2 xb0 xb xf0 xf xs1 xs2"}
for a in $ARMS; do
  sz=$(tools/rclone size --json "gdrive:avito_s10_v2/slot_x2_$a.tar" 2> /dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('bytes', 0))" 2> /dev/null || echo 0)
  if [ "${sz:-0}" -lt 1000 ]; then echo "$a: slot empty - skipped"; continue; fi
  echo "$a: $((sz / 1048576)) MB -> hub"
  tools/rclone cat "gdrive:avito_s10_v2/slot_x2_$a.tar" | "${SSH[@]}" "mkdir -p $A/x2/colab && cd $A/x2/colab && tar -xf -" || echo "$a: transfer FAILED"
done
tools/rclone cat "gdrive:avito_s10_v2/slot_x2_logs.tar" 2> /dev/null | "${SSH[@]}" "mkdir -p $A/x2/colab/logs && cd $A/x2/colab/logs && tar -xf - 2> /dev/null" || true
"${SSH[@]}" "bash -s" <<'EOS'
A=${WORK_ROOT:-.}/alt_2026-11-27; C=$A/x2/colab; P=${PY_TORCH:-python3}
cd $A/code5 || exit 1
J() { tag=$1; shift; $P -m ln.x2_judge "$@" --out $C/judge_$tag.json > $C/judge_$tag.txt 2>&1 && echo "== $tag" && grep -h "hold-out\|members with X2 - control\|adj over\|layer - control\|P1 \|P2 \|P3 \|check:\|WARNING\|RULES" $C/judge_$tag.txt | sed 's/^ */  /'; }
for c in 1 2; do
  if [ -f $C/ctl$c/hold_natural.npy ]; then
    $P - <<EOF
import numpy as np
a = np.load("$C/ctl$c/hold_natural.npy"); b = np.load("$A/x2/ctl_t$c/hold_natural.npy")
ka, kb = np.load("$C/ctl$c/hold_rows.npz"), np.load("$A/x2/ctl_t$c/hold_rows.npz")
same = np.array_equal(ka["feed_id"], kb["feed_id"]) and np.array_equal(ka["item_id"], kb["item_id"])
print(f"== check ctl$c: hold-out rows equal {same}; max |Colab - hub| {np.abs(a - b).max():.2e} (bf16 on the GPU vs CPU: < 0.05 expected), corr {np.corrcoef(a, b)[0, 1]:.6f}")
EOF
  fi
done
L=$A/x2/layer
[ -f $C/xb/hold_x2off_public.npy ] && [ -f $C/xb0/hold_natural.npy ] && J xb --ctl $C/xb0 --x $C/xb --layer $L
[ -f $C/xf/hold_x2off_public.npy ] && [ -f $C/xf0/hold_natural.npy ] && J xf --ctl $C/xf0 --x $C/xf --layer $L
[ -f $C/xs1/hold_x2off_public.npy ] && J xs1 --ctl $C/ctl1 --x $C/xs1 --layer $L
[ -f $C/xs2/hold_x2off_public.npy ] && J xs2 --ctl $C/ctl2 --x $C/xs2 --layer $L
[ -f $C/xs1/hold_x2off_public.npy ] && [ -f $C/xs2/hold_x2off_public.npy ] && J xs12 --ctl $C/ctl1,$C/ctl2 --x $C/xs1,$C/xs2 --layer $L
runs=$(for a in xs1 xs2 xf xb; do [ -f $C/$a/test_x2off.npy ] && printf '%s,' $C/$a; done); runs=${runs%,}
if [ -n "$runs" ]; then
  $P -m ln.x2_deliver --runs "$runs" --out $C/deliv --name x2 | tail -5
  cd $A/judge && export ALT_H=$A/judge/H/ OMP_NUM_THREADS=6 POLARS_MAX_THREADS=6
  for k in adj ln; do $P -I re/r60_x2layer_val.py $C/deliv x2$k > $C/r60_x2$k.log 2>&1; echo "== val over alt10, x2$k:"; grep HONEST $C/r60_x2$k.log; done
fi
EOS
