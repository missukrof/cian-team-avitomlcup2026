#!/usr/bin/env bash
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
AR=".venv/bin/avito-ranker"

ts() { date '+%F %T'; }

mem_used_mb() {
  if [ -r /sys/fs/cgroup/memory.current ]; then echo $(( $(cat /sys/fs/cgroup/memory.current) / 1048576 ))
  elif [ -r /sys/fs/cgroup/memory/memory.usage_in_bytes ]; then echo $(( $(cat /sys/fs/cgroup/memory/memory.usage_in_bytes) / 1048576 ))
  else free -m | awk '/^Mem:/ {print $3}'; fi
}

step() {
  local name="$1"; shift
  local t0=$SECONDS peak=0 m
  echo "[$(ts)] >>> $name: $*"
  ( exec 9>&-; while sleep 5; do mem_used_mb; done ) > "logs/mem_${name}.txt" 2>/dev/null &
  local watcher=$!
  "$@"
  local rc=$?
  kill "$watcher" 2>/dev/null; wait "$watcher" 2>/dev/null
  peak=$(sort -n "logs/mem_${name}.txt" 2>/dev/null | tail -1)
  echo "[$(ts)] <<< $name: exit $rc, $(( (SECONDS - t0) / 60 )) min, peak used memory ${peak:-?} MB"
  return $rc
}
mkdir -p logs
if command -v flock >/dev/null 2>&1; then
  exec 9>logs/.gpu.lock
  flock -w 120 9 || { echo "[$(ts)] another GPU script holds logs/.gpu.lock for > 2 min (pgrep -fa 'avito-ranker|gpu_'): not starting"; exit 1; }
fi

npz_ok() { .venv/bin/python -I -c "import sys, numpy as np; np.load(sys.argv[1]).files" "$1" 2>/dev/null; }

need_free_gb() {
  local free; free=$(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}')
  if [ "$free" -lt "$1" ]; then
    echo "[$(ts)] only ${free} GB free, need >= $1 GB: free space (uv cache clean, old artifacts_*, competition.zip) and rerun"; return 1
  fi
  echo "[$(ts)] free disk ${free} GB (need >= $1 GB)"
}
