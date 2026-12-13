#!/usr/bin/env bash
set -euo pipefail
cd work/fresh7_1120
mode=${1:?}
case "$mode" in
    full2|dev|scale) ;;
    *) exit 2 ;;
esac
while true; do
    gpu=$(nvidia-smi --id=0 --query-gpu=name,memory.used,memory.total --format=csv,noheader,nounits)
    IFS=, read -r device used capacity <<< "$gpu"
    rss=$(awk '$1=="total_rss" {print $2}' /sys/fs/cgroup/memory/memory.stat)
    [[ "$rss" =~ ^[0-9]+$ && "$used" =~ ^[[:space:]]*[0-9]+$ ]] || exit 1
    echo "$(date -u +%FT%TZ) mode=$mode device=$device used_MiB=$used total_MiB=$capacity total_rss=$rss"
    if [[ "$device" == *H100* ]] && (( rss <= 100000000000 && used * 1048576 <= 78000000000 )); then
        if [[ "$mode" == full* ]] && (( used < 20000 )); then break; fi
        if [[ "$mode" != full* ]] && (( used + 16000 < 74386 )); then break; fi
    fi
    [[ "$mode" == full* ]] || exit 3
    sleep 60
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if [[ "$mode" == scale ]]; then
    shift
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    exec python -u src/matching/scale.py "$@"
fi
exec python -u src/matching/train.py "$@"
