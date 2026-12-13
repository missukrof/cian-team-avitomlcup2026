#!/usr/bin/env bash
A=${WORK_ROOT:-.}/alt_2026-11-27; RUN=$A/run_ln
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$RUN/side.log"; }
export LOCAL=$A/work LN_RUN=$RUN LN_PY=${PY_TORCH:-python3} LN_DATA=${AVITO_RAW:-data/competition} LN_STORE=$A/store
say "chain7: start (s2 resume -> d1 -> s3)"
LN_MEMBERS="s2" bash "$A/lnkit/colab_ln.sh" >> "$A/ln_driver7.nohup" 2>&1 || { say "chain7: s2 driver FAILED"; exit 1; }
say "chain7: s2 done"
export PYTHONPATH=$A/code2 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=$A/work/tmp
PY=$LN_PY; COMMON=(--store "$A/store" --data "$LN_DATA" --assets "$A/work/ln_assets" --device cuda)
if [ ! -f "$RUN/d1/DONE" ]; then
  say "d1: training start / resume (cool-dose 0.25, pool p > 0.3, M >= 20, seed 956)"
  "$PY" -m ln.train fit "${COMMON[@]}" --out "$RUN/d1" --seed 956 --epochs 10 --cool-dose 0.25 --pool-p 0.3 --pool-min-m 20 >> "$RUN/train_d1.log" 2>&1 || { say "d1 training FAILED: $(tail -2 "$RUN/train_d1.log" | tr '\n' ' ')"; exit 1; }
fi
[ -f "$RUN/d1/scores.json" ] || "$PY" -m ln.train score "${COMMON[@]}" --out "$RUN/d1" >> "$RUN/train_d1.log" 2>&1 || { say "d1 scoring FAILED"; exit 1; }
say "d1: $(tr -d '\n' < "$RUN/d1/scores.json") | by step: $(grep -h 'EVAL' "$RUN/d1/log.txt" | sed 's/.*EVAL step //' | tr '\n' ';')"
unset PYTHONPATH
LN_MEMBERS="s3" bash "$A/lnkit/colab_ln.sh" >> "$A/ln_driver7.nohup" 2>&1 || { say "chain7: s3 driver FAILED"; exit 1; }
say "chain7: ALL DONE"
