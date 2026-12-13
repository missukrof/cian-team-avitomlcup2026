#!/usr/bin/env bash
set -uo pipefail
H=${SF_HOME:-${WORK_ROOT:-.}/hack}; G=$H/sf_2026-11-24
REPO_PKG=${REPO_PKG:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../../.." && pwd)}
if [ ! -d "$G/avito-ranker-v8" ]; then
  mkdir -p "$G" && cp -r "$REPO_PKG/pre_merge/src/avito_ranker_v8" "$G/avito-ranker-v8" || exit 1
fi
cd "$G" || exit 1
. "${SF_ENV:-$H/e4age_2026-11-20/env.sh}"
export V2_ART=$G/artifacts PYTHONPATH=$G/avito-ranker-v8${PYTHONPATH:+:$PYTHONPATH}
mkdir -p logs "$V2_ART"
echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
LOG=$G/logs/sf_driver.log
say() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG" >> "$H/sf_day.log"; }
runner=${SF_RUNNER:-$G/avito-ranker-v8/scripts/run_e4.sh}
ARMS=(${SF_ARMS:-sf398:90})
ACCUMS=(${SF_ACCUMS:-1 2 3})
PAR=${SF_PAR:-1}
mem_used_gib() { local f; for f in /sys/fs/cgroup/memory/memory.usage_in_bytes /sys/fs/cgroup/memory.current; do
  [ -r "$f" ] && { awk '{printf "%d", $1 / 2^30}' "$f"; return; }; done; echo 0; }
mem_limit_gib() { local f; for f in /sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/memory.max; do
  [ -r "$f" ] && { awk '{ if ($1 == "max") print 9999; else printf "%d", $1 / 2^30 }' "$f"; return; }; done; echo 9999; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1 | tr -dc 0-9 || echo 0; }
trainers() { pgrep -f "[a]vito_ranker_v8.train" | wc -l; }
mine_running() { local n=0 p; for p in "${!pid[@]}"; do kill -0 "${pid[$p]}" 2>/dev/null && n=$((n + 1)); done; echo $n; }
gate() {
  while :; do
    local all mine; all=$(trainers); mine=$(mine_running)
    if [ "$mine" -lt "$PAR" ] && [ $((all - mine)) -le "${SF_MAX_OTHERS:-0}" ] \
       && [ "$(mem_used_gib)" -lt $(( $(mem_limit_gib) - 27 )) ] \
       && [ "$(df -Pm "$H" | awk 'NR==2{print $4}')" -ge "${SF_MIN_FREE_MB:-4000}" ] \
       && [ "$(gpu_free_mb)" -ge "${SF_MIN_GPU_MB:-30000}" ]; then return; fi
    sleep 120
  done
}
need_stage0=0; need_teacher=0; need_anchor=0; need_e11=0
for x in "${ARMS[@]}"; do case ${x%%:*} in sf398|sfbase) need_stage0=1 ;; kdstu) need_teacher=1 ;; aa_g1|aa_g1c|aa_e7|ah_g1) need_anchor=1 ;;
  du0|du0c|duo_e7) ;; e11) need_e11=1 ;; e9|e10|e10gen) ;; *) say "SF FAILED: unknown arm $x"; exit 2 ;; esac; done
for t in $(seq 0 32 480); do
  st=$V2_STORE/train_${t}_$((t + 32))
  [ -z "${SF_OW:-}" ] || [ -s "$st/order_w_${SF_OW}.npy" ] || { say "SF FAILED: no $st/order_w_${SF_OW}.npy (avito_ranker_v8.order_weights)"; exit 2; }
  [ "$need_teacher" = 0 ] || [ -s "$st/teacher_${KD_TEACHER:-new4}.npy" ] || { say "SF FAILED: no $st/teacher_${KD_TEACHER:-new4}.npy (avito_ranker_v8.ens_teacher)"; exit 2; }
  for f in dom_${E11_DOM:-e11} order_w_${E11_OW:-e11} hold_${E11_HOLD:-e11}; do
    [ "$need_e11" = 0 ] || [ -s "$st/$f.npy" ] || { say "SF FAILED: no $st/$f.npy (avito_ranker_v8.domain)"; exit 2; }
  done
  [ "$need_anchor" = 0 ] || [ -s "$st/anchor_${AA_ANCHOR:-e4oof}.npy" ] || { say "SF FAILED: no $st/anchor_${AA_ANCHOR:-e4oof}.npy (avito_ranker_v8.anchor)"; exit 2; }
done
{ [ -f "$V2_STORE/.crosspop_done" ] && [ -f "$V2_STORE/.agepop_done" ]; } || { say "SF FAILED: no POP6 / age caches in $V2_STORE"; exit 2; }
[ "$need_stage0" = 0 ] || { [ -f "$G/sf_stage0.env" ] && grep -q "^SF_STAGE0_DECIDED=1$" "$G/sf_stage0.env"; } \
  || { say "SF FAILED: no decided $G/sf_stage0.env (stage-0 flags of plan §1)"; exit 2; }
"$PYTHON" -m pytest -q -p no:cacheprovider avito-ranker-v8/tests/test_sf.py avito-ranker-v8/tests/test_teacher_ow.py avito-ranker-v8/tests/test_ncl.py avito-ranker-v8/tests/test_e9.py avito-ranker-v8/tests/test_e10.py avito-ranker-v8/tests/test_e10gen.py avito-ranker-v8/tests/test_e11.py avito-ranker-v8/tests/test_accum_exact.py avito-ranker-v8/tests/test_s9.py avito-ranker-v8/tests/test_s10.py \
  avito-ranker-v8/tests/test_e5.py avito-ranker-v8/tests/test_e7v2.py avito-ranker-v8/tests/test_joint.py > logs/sf_tests.log 2>&1 \
  || { say "SF FAILED: tests, see $G/logs/sf_tests.log"; exit 3; }
say "SF tests: $(tail -1 logs/sf_tests.log); arms ${ARMS[*]}; parallel $PAR"

declare -A pid
for x in "${ARMS[@]}"; do
  arm=${x%%:*}; seed=${x##*:}; tag=${arm}_s${seed}
  unset SF_PIKD SF_COMPLEMENT SF_CONTENT_DEEP SF_INTENTS
  if [ "$need_stage0" = 1 ] && { [ "$arm" = sf398 ] || [ "$arm" = sfbase ]; }; then
    [ -s "logs/stage0_$tag" ] || cp "$G/sf_stage0.env" "logs/stage0_$tag"
    set -a; . "logs/stage0_$tag"; set +a
    say "SF $tag stage-0 flags: pi_kd ${SF_PIKD:-0}, complement ${SF_COMPLEMENT:-0} (content own loss ${SF_CONTENT_DEEP:-0.5}), intents ${SF_INTENTS:-0}"
  elif [ "$arm" = e11 ]; then
    say "SF $tag: I616 arm e11 (E10 preset + data recipe: domain ${E11_DOM:-e11}, order weights ${E11_OW:-e11}, hold-out ${E11_HOLD:-e11}, cool-down 0.2 / x0.2 / dose 0.02)"
  elif [ "$arm" = e10gen ]; then
    say "SF $tag: I614 arm e10gen (E10 preset + training-only generative head ${GEN_HEAD:-diff} on the collaborative user token)"
  elif [ "$arm" = e9 ] || [ "$arm" = e10 ]; then
    say "SF $tag: I604 arm $arm (preset of run_e4.sh: complement 1.0, content own loss 0.5$([ "$arm" = e10 ] && echo ", E8 S9 modules"))"
  elif [ "$arm" = kdstu ]; then
    say "SF $tag: teacher ${KD_TEACHER:-new4}, kd ${KD_W:-0.5} (mix), deep ${KD_DEEP:-0.5}, order weights ${SF_OW:-none}"
  else
    say "SF $tag: I570 NCL arm (anchor ${AA_ANCHOR:-e4oof} for aa_*, Дуэт budget ${DU_BUDGET:-default} for du*), order weights ${SF_OW:-none}"
  fi
  accum=""
  try_accums=("${ACCUMS[@]}")
  [ -s "logs/accum_$tag" ] && try_accums=("$(cat "logs/accum_$tag")")
  for n in "${try_accums[@]}"; do
    for try in $(seq 3); do
      gate
      SF_ACCUM=$n V2_ART=$V2_ART/smoke_$tag WORKERS=4 E4_TRAIN_STORES=train_0_32 bash "$runner" "$arm" "$seed" --cycles 1 --max_steps 32 \
        --warmup 5 --ckpt_every 20 --stop_at 20 --tag "smoke_$tag" > "logs/smoke_${tag}_a$n.log" 2>&1
      rm -rf "$V2_ART/smoke_$tag"
      grep -q "stopped at step 20" "logs/smoke_${tag}_a$n.log" && { accum=$n; break 2; }
      grep -qi "out of memory" "logs/smoke_${tag}_a$n.log" || { say "SF $tag FAILED: smoke at accum $n (not OOM), see $G/logs/smoke_${tag}_a$n.log"; continue 3; }
      [ "$(trainers)" -eq 0 ] && break
      say "SF $tag: smoke at accum $n out of memory next to other trainers - retry in 20 min ($try / 3)"; sleep ${SF_SLEEP:-1200}
    done
    say "SF $tag: accum $n does not fit"
  done
  [ -n "$accum" ] || { say "SF $tag FAILED: no accumulation of ${try_accums[*]} fits"; continue; }
  s=logs/smoke_${tag}_a$accum.log
  miss=()
  case $arm in sf398|sfbase) grep -q "S10 modules (I531): content_hyper 16, pi_kd ${SF_PIKD:-0}" "$s" || miss+=("content_hyper 16 / pi_kd ${SF_PIKD:-0}") ;; esac
  case $arm in
    du0|duo_e7) grep -q "I570 NCL: Дуэт (two towers.*lambda ${DU_NCL:-0.3}," "$s" || miss+=("Дуэт lambda ${DU_NCL:-0.3}") ;;
    du0c) grep -q "I570 NCL: Дуэт (two towers.*lambda 0.0," "$s" || miss+=("Дуэт lambda 0") ;;
    aa_g1|aa_e7) grep -q "I570 NCL: Анти-якорь, anchor ${AA_ANCHOR:-e4oof}, lambda ${AA_NCL:-0.3}," "$s" || miss+=("Анти-якорь lambda ${AA_NCL:-0.3}") ;;
    aa_g1c) grep -q "I570 NCL: Анти-якорь, anchor ${AA_ANCHOR:-e4oof}, lambda 0.0," "$s" || miss+=("Анти-якорь lambda 0") ;;
    ah_g1) grep -q "I570 NCL: Анти-якорь, anchor ${AA_ANCHOR:-e4oof}, lambda 0.0, topk 0, anchor_hard ${AH_W:-0.5}$" "$s" \
             || miss+=("трудные негативы якоря ${AH_W:-0.5} (I578)") ;;
  esac
  [ "$arm" != kdstu ] || grep -q "I568 modules: order weights ${SF_OW:-None}, teacher ${KD_TEACHER:-new4} kd ${KD_W:-0.5} (mix True, deep ${KD_DEEP:-0.5}" "$s" \
    || miss+=("ensemble teacher")
  [ -z "${SF_OW:-}" ] || grep -q "I568 modules: order weights ${SF_OW}," "$s" || miss+=("order weights")
  [ "$arm" != sf398 ] || grep -q "SF-398 modules (I564): accum $accum, content contour d ${SF_JX_D:-384} / heads ${SF_JX_HEADS:-12}, content_sibling True" "$s" \
    || miss+=("XL contour / content siblings")
  case $arm in e9|e10|e10gen|e11) grep -q "E9 complement (I554): complement 1.0" "$s" || miss+=("complement 1.0") ;; esac
  [ "$arm" != e10 ] || grep -q "S9 modules (I530): sibling=True, group_tokens=96" "$s" || miss+=("E8 S9 modules")
  [ "$arm" != e10gen ] || grep -q "S9 modules (I530): sibling=True, group_tokens=96" "$s" || miss+=("E8 S9 modules")
  [ "$arm" != e11 ] || grep -q "S9 modules (I530): sibling=True, group_tokens=96" "$s" || miss+=("E8 S9 modules")
  [ "$arm" != e11 ] || { grep -q "E11 data recipe (I616): domain ${E11_DOM:-e11} (eval 1.0), mass_flags True, dom_cdrop True, order weights ${E11_OW:-e11}, holdout ${E11_HOLD:-e11}, cool 0.2" "$s" \
    && grep -q "holdout ${E11_HOLD:-e11}: " "$s" && grep -q "cool-down from step" "$s"; } || miss+=("E11 data recipe")
  [ "$arm" != e10gen ] || grep -q "E10-GEN generative head ${GEN_HEAD:-diff} (I614): gen_w 0.02, gen_disc 0.1, on the collaborative contour" "$s" \
    || miss+=("generative head")
  [ "${SF_COMPLEMENT:-0}" = 0 ] || grep -q "E9 complement (I554): complement ${SF_COMPLEMENT}" "$s" || miss+=("complement")
  [ "${SF_INTENTS:-0}" = 0 ] || grep -q "content_intents ${SF_INTENTS}" "$s" || miss+=("content intents")
  [ ${#miss[@]} -eq 0 ] || { say "SF $tag FAILED: the smoke log does not show: ${miss[*]} ($G/$s)"; continue; }
  if [ "$arm" = e11 ] && [ ${#miss[@]} -eq 0 ] && [ ! -s "logs/xsmoke_ok_$tag" ]; then
    x=logs/xsmoke_${tag}.log
    SF_ACCUM=$accum V2_ART=$V2_ART/xsmoke_$tag WORKERS=4 E4_TRAIN_STORES=train_0_32 bash "$runner" "$arm" "$seed" --cycles 1 --max_steps 24 \
      --warmup 5 --ckpt_every 1000 --tag "xsmoke_$tag" > "$x" 2>&1
    for p in e5 e5c e5j; do for sp in val val_k4 val_k7 test hold; do
      [ -s "$V2_ART/xsmoke_$tag/${p}_xsmoke_${tag}_$sp.parquet" ] || miss+=("export ${p}_$sp")
    done; done
    grep -q "FINAL (ema)" "$x" && grep -q "hold-out e5j: " "$x" || miss+=("end-to-end smoke ($G/$x)")
    rm -rf "$V2_ART/xsmoke_$tag"
    [ ${#miss[@]} -eq 0 ] || { say "SF $tag FAILED: end-to-end smoke: ${miss[*]}"; continue; }
    grep -h 'hold-out e5j' "$x" | tail -1 > "logs/xsmoke_ok_$tag"
    say "SF $tag: end-to-end smoke ok ($(cut -c1-120 "logs/xsmoke_ok_$tag"))"
  fi
  [ "$accum" = 1 ] || say "SF NOTE: $tag trains with gradient accumulation $accum (same batches and budget 90 000; slower)"
  echo "$accum" > "logs/accum_$tag"
  gate
  SF_ACCUM=$accum WORKERS=6 bash "$runner" "$arm" "$seed" >> "logs/train_$tag.log" 2>&1 &
  pid[$tag]=$!; say "SF TRAIN $tag pid ${pid[$tag]} (accum $accum)"; sleep ${SF_SLEEP:-600}
done
ok=()
for tag in "${!pid[@]}"; do
  if wait "${pid[$tag]}" && grep -q FINAL "logs/train_$tag.log"; then ok+=("$tag"); say "SF DONE $tag: $(grep -h FINAL "logs/train_$tag.log" | tail -1 | cut -c1-200)"
  else say "SF $tag FAILED, see $G/logs/train_$tag.log"; fi
done
[ ${#ok[@]} -gt 0 ] || { say "SF FAILED: no arm finished"; exit 6; }
cd "$V2_ART"
files=$(for t in "${ok[@]}"; do ls *_"$t"_*.parquet "model_$t.pt" "result_$t.json" 2>/dev/null; done)
sha256sum $files > SHA256SUMS_sf
tar -cf "$G/results_sf.tar" $files SHA256SUMS_sf -C "$G" logs sf_stage0.env
say "SF ALL DONE (${ok[*]}): results_sf.tar $(sha256sum "$G/results_sf.tar" | cut -c1-16) - judge on the laptop: solution/probes/sf_judge.py + s11/zf11_probe.py"
