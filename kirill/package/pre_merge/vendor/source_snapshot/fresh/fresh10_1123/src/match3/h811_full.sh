#!/usr/bin/env bash
# Один прогон семьи C: ждёт свободную GPU (L4 или H100), учит с возобновлением из last.pt, считает chk_pred.
# Готовый прогон (H811_DONE в логе chk) пропускает, поэтому после перезапуска пода цепочку можно запустить заново.
set -euo pipefail
report_exit() {
    local status=$?
    if (( status != 0 )); then
        printf 'H811_FAILED %s status=%s\n' "$name" "$status" >&2
    fi
}
trap report_exit EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
name=${1:?имя варианта из RECIPES в src/match3/settings.py}
cd work/fresh10_1123
if grep -qs "^H811_DONE $name\$" "logs/${name}_chk.log"; then
    echo "H811_SKIP $name"
    exit 0
fi
export TZ=Europe/Moscow PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
exec 9>logs/.h811.lock
flock -n 9
cpus=$(python -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:6])))')
echo "H811_WAIT $name $(date -Is)"
while true; do
    gpu=$(nvidia-smi --id=0 --query-gpu=name,memory.used --format=csv,noheader,nounits 2>/dev/null || true)
    rss=$(awk '$1=="total_rss" {print $2}' /sys/fs/cgroup/memory/memory.stat)
    if [[ "$gpu" =~ (H100|L4)[^,]*,[[:space:]]*([0-9]+)$ ]] && (( BASH_REMATCH[2] <= 2000 )) &&
        [[ "$rss" =~ ^[0-9]+$ ]] && (( rss <= 40000000000 )); then
        if pgrep -f '[n]n7\.py|[t]rain\.py|[r]unpy' >/dev/null; then
            :
        elif [[ $? == 1 ]]; then
            break
        fi
    fi
    sleep 60
done
# Срок: H100 — 4 ч на обучение и прибор, L4 — 12 ч; запас 30% от фактического старта.
start=$(date +%s)
if [[ "$gpu" == *H100* ]]; then duration=$((4 * 3600)); else duration=$((12 * 3600)); fi
deadline=$((start + (duration * 13 + 9) / 10))
export CUDA_VISIBLE_DEVICES=0
printf 'H811_START %s %s deadline=%s gpu="%s" rss=%s\n' "$name" "$(date -Is)" "$(date -d "@$deadline" -Is)" "$gpu" "$rss"
timeout --foreground --kill-after=30s "$((deadline - start))" taskset -c "$cpus" \
    python -u src/match3/train.py "$name" >> "logs/${name}_train.log" 2>&1
run=runs/$name
shopt -s nullglob
directories=("$run" "$run"/step_*)
if [[ -d "$run/final" ]]; then
    directories+=("$run/final")
fi
for directory in "${directories[@]}"; do
    for tag in ema last; do
        [[ -s "$directory/val_pred_$tag.npy" && -s "$directory/test_pred_$tag.npy" ]]
    done
done
remaining=$((deadline - $(date +%s)))
(( remaining > 0 ))
# Первый прогноз — заранее выбранная EMA. Остальные показывают чувствительность к точке и усреднению.
predictions=("$run/val_pred_ema.npy" "$run/val_pred_last.npy" "$run"/final/val_pred_*.npy "$run"/step_*/val_pred_ema.npy)
printf '%s\n' "${predictions[@]}" > "logs/${name}_chk.log"
timeout --foreground --kill-after=30s "$remaining" taskset -c "$cpus" \
    python -u work/fresh7_1120/src/chk_pred.py "${predictions[@]}" | tee -a "logs/${name}_chk.log"
echo "H811_DONE $name" | tee -a "logs/${name}_chk.log"
