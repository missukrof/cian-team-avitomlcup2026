#!/usr/bin/env bash
A=${WORK_ROOT:-.}/alt_2026-11-27; RUN=$A/run_ln
export PYTHONPATH=$A/code2 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=$A/work/tmp
PY=${PY_TORCH:-python3}
COMMON=(--store "$A/store" --data ${AVITO_RAW:-data/competition} --assets "$A/work/ln_assets" --device cuda)
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$RUN/side.log"; }
until grep -q "ft t2" "$RUN/side.log"; do sleep 300; done
if [ ! -f "$RUN/d1/DONE" ]; then
  say "d1: training start / resume (cool-dose 0.25, pool p > 0.3, M >= 20, seed 956)"
  "$PY" -m ln.train fit "${COMMON[@]}" --out "$RUN/d1" --seed 956 --epochs 10 --cool-dose 0.25 --pool-p 0.3 --pool-min-m 20 >> "$RUN/train_d1.log" 2>&1 || { say "d1 training FAILED: $(tail -2 "$RUN/train_d1.log" | tr '\n' ' ')"; exit 1; }
fi
[ -f "$RUN/d1/scores.json" ] || "$PY" -m ln.train score "${COMMON[@]}" --out "$RUN/d1" >> "$RUN/train_d1.log" 2>&1 || { say "d1 scoring FAILED"; exit 1; }
say "d1: $(tr -d '\n' < "$RUN/d1/scores.json") | by step: $(grep -h 'EVAL' "$RUN/d1/log.txt" | sed 's/.*EVAL step //' | tr '\n' ';')"
