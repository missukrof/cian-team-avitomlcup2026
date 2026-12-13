#!/bin/bash
# H100 window 04.11 evening (~3-4 h). Restore if needed, then two processes on the GPU:
#  A: larger model from scratch (d 512, 8 layers), old stats like the main line, 3 cycles x 16000 steps, then fine-tune on val (2 seeds);
#  B: short probes against adapt6k_o (0.38592 / 0.38563) that have no result yet: adapt6k_i (same-item attention bias),
#     adapt6k_u (top-3 over distinct items), adapt6k_s (item state from other occurrences, TGA-style); adapt6k_g done on L4.
# Then compare with the best nets. log logs/h100_nov4.log, stop: touch logs/h100_nov4.STOP
cd ~/avito_claude
L=logs/h100_nov4.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
[ -f work/tmp/avito_claude/RESTORED ] || { say restore; bash restore_t4.sh; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
say "restored, $(nvidia-smi --query-gpu=name --format=csv,noheader)"
ft() {  # ft SCRIPT SRC RUN: fine-tune on val, 2 seeds
  for k in 0 1; do
    [ -f runs/$3_s$k/test_scores.npy ] && continue
    python3 $1 --src $2 --run $3_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/$3_s$k.log 2>&1
    say "finetune $3_s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$3_s$k.log | tail -1)"
  done
}
(
  RUN=big512
  say "A train $RUN"
  python3 overnight_t4.py --run $RUN --resume --cycles 3 --cycle-steps 16000 --warmup 1000 --peak 2e-4 --d 512 --layers 8 --heads 8 \
    --seed 51 --amp bf16 --local-only --workers 8 >> logs/$RUN.log 2>&1
  say "A train rc=$? $(grep -h '"snapshot"' runs/$RUN/train.jsonl | cut -c1-120 | tr '\n' ' ')"
  for c in 3 2; do [ -f runs/$RUN/snapshots/c$c/model.pt ] && { ft finetune_t4.py $RUN/snapshots/c$c ftval_${RUN}c$c; break; }; done
  say "A done"
) &
for V in i s u; do
  [ -f logs/h100_nov4.STOP ] && break
  RUN=adapt6k_$V
  [ -f runs/ftval_${RUN}_s1/test_scores.npy ] && continue
  OV=overnight_t4$V.py; FT=finetune_t4$V.py
  if [ ! -f runs/$RUN/snapshots/c1/model.pt ]; then
    rm -rf runs/$RUN
    say "B train $RUN"
    python3 $OV --run $RUN --init runs/main_t4c4/snapshots/c1/model.pt --resume --cycles 1 --cycle-steps 6000 --warmup 300 --peak 3e-5 --seed 47 \
      --amp fp16 --local-only --workers 6 --micro 64 --accum 2 >> logs/$RUN.log 2>&1
    say "B train $RUN rc=$? $(grep -h '"snapshot"' runs/$RUN/train.jsonl | cut -c1-120)"
  fi
  ft $FT $RUN/snapshots/c1 ftval_$RUN
done
say "B done"
wait
NETS="ftval_lagc2_s0,ftval_lagc2_s1,ftval_t4c4_s0,ftval_t4c4_s1,seed102_lag/snapshots/c3"
for r in ftval_big512c3_s0 ftval_big512c3_s1 ftval_big512c2_s0 ftval_big512c2_s1; do [ -f runs/$r/test_scores.npy ] && NETS="$NETS,$r"; done
python3 compare.py --runs $NETS --max-k 6 --out logs/compare_h100_nov4.md >> logs/compare_h100_nov4.log 2>&1
say DONE
