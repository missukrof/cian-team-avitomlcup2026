#!/usr/bin/env bash
A=${WORK_ROOT:-.}/alt_2026-11-27; RUN=$A/run_ln
export PYTHONPATH=$RUN/code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TMPDIR=$A/work/tmp
PY=${PY_TORCH:-python3}
COMMON=(--store "$A/store" --data ${AVITO_RAW:-data/competition} --assets "$A/work/ln_assets" --device cuda)
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$RUN/side.log"; }
case $1 in
  ft)  for m in t1 t2; do
         if [ ! -f "$RUN/$m/ft_scores.json" ]; then
           say "ft $m: start"
           "$PY" -m ln.train ft "${COMMON[@]}" --out "$RUN/$m" >> "$RUN/side_ft_$m.log" 2>&1 || { say "ft $m FAILED: $(tail -2 "$RUN/side_ft_$m.log" | tr '\n' ' ')"; exit 1; }
         fi
         say "ft $m: $(tr -d '\n' < "$RUN/$m/ft_scores.json")"
       done ;;
  t4c) if [ ! -f "$RUN/t4c/DONE" ]; then
         say "t4c: training start / resume"
         "$PY" -m ln.train fit "${COMMON[@]}" --out "$RUN/t4c" --seed 954 --epochs 6 --cool 0.5 >> "$RUN/train_t4c.log" 2>&1 || { say "t4c training FAILED: $(tail -2 "$RUN/train_t4c.log" | tr '\n' ' ')"; exit 1; }
         [ -f "$RUN/t4c/DONE" ] || { say "t4c ended without DONE"; exit 1; }
       fi
       if [ ! -f "$RUN/t4c/scores.json" ]; then
         "$PY" -m ln.train score "${COMMON[@]}" --out "$RUN/t4c" >> "$RUN/train_t4c.log" 2>&1 || { say "t4c scoring FAILED"; exit 1; }
       fi
       say "t4c: $(tr -d '\n' < "$RUN/t4c/scores.json") | by step: $(grep -h 'EVAL' "$RUN/t4c/log.txt" | sed 's/.*EVAL step //' | tr '\n' ';')" ;;
  n1)
       until [ -f "$RUN/t4c/scores.json" ] || grep -q "t4c.*FAILED\|t4c ended" "$RUN/side.log" 2> /dev/null; do sleep 120; done
       REC=(--epochs 10)
       if [ -f "$RUN/t4c/scores.json" ] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$RUN/t4c/scores.json'))['val_fresh'] >= 0.3950 else 1)"; then REC=(--epochs 6 --cool 0.5); fi
       if [ ! -f "$RUN/n1/DONE" ]; then
         say "n1: training start / resume (--no-expo, seed 955, ${REC[*]})"
         "$PY" -m ln.train fit "${COMMON[@]}" --out "$RUN/n1" --seed 955 --no-expo "${REC[@]}" >> "$RUN/train_n1.log" 2>&1 || { say "n1 training FAILED: $(tail -2 "$RUN/train_n1.log" | tr '\n' ' ')"; exit 1; }
         [ -f "$RUN/n1/DONE" ] || { say "n1 ended without DONE"; exit 1; }
       fi
       if [ ! -f "$RUN/n1/scores.json" ]; then
         "$PY" -m ln.train score "${COMMON[@]}" --out "$RUN/n1" >> "$RUN/train_n1.log" 2>&1 || { say "n1 scoring FAILED"; exit 1; }
       fi
       say "n1: $(tr -d '\n' < "$RUN/n1/scores.json")" ;;
  dump) # R43-GB step 1: LN inputs of val / test rows (code copy in gb/code)
       G=$A/gb; mkdir -p "$G/feats"
       PYTHONPATH=$G/code "$PY" -m ln.dump_feats "${COMMON[@]}" --out "$G/feats" >> "$G/dump.log" 2>&1 && say "dump: done $(ls "$G/feats" | tr '\n' ' ')" || say "dump FAILED: $(tail -2 "$G/dump.log" | tr '\n' ' ')" ;;
  *) echo "usage: side_h100.sh ft|t4c|n1|dump"; exit 2 ;;
esac
