#!/bin/bash
# Repeat the four fine-tunes of the best blend with scores averaged over 8 candidate orders (finetune_t4p.py), then compare
# blends: original runs, same re-fine-tuned runs with one order (k1), and with 8 orders. Waits for tta8_s102c3 (tta_c3.sh).
cd ~/avito_claude
L=logs/tta_ft.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done  # h100_nov4.sh restores
say start
for spec in "lagc2_s0 night_lag/snapshots/c2 0 c_stats_lag.npy" "lagc2_s1 night_lag/snapshots/c2 1 c_stats_lag.npy" \
            "t4c4_s0 main_t4c4/snapshots/c1 0 c_stats.npy" "t4c4_s1 main_t4c4/snapshots/c1 1 c_stats.npy"; do
  set -- $spec
  [ -f logs/tta_ft.STOP ] && { say STOP; exit 0; }
  if [ ! -f runs/ftp_$1/test_scores.npy ]; then
    rm -rf runs/ftp_$1
    python3 finetune_t4p.py --src $2 --run ftp_$1 --lr 3e-5 --epochs 1 --seed $3 --train-stats $4 --tta 8 > logs/ftp_$1.out 2>&1
    say "ftp_$1 rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftp_$1.out) $(grep -o '"finetuned_oof_k1": {"val_all": [0-9.]*' logs/ftp_$1.out)"
  fi
  mkdir -p runs/ftp_$1_k1 && ln -sf ../ftp_$1/val_scores_k1.npy runs/ftp_$1_k1/val_scores.npy
done
if [ ! -f runs/tta8_s102c3/test_scores.npy ]; then
  python3 tta_snap.py --src seed102_lag/snapshots/c3 --run tta8_s102c3 --k 8 >> $L 2>&1
fi
for B in "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:2" \
         "ftp_lagc2_s0_k1:1,ftp_lagc2_s1_k1:1,ftp_t4c4_s0_k1:1,ftp_t4c4_s1_k1:1,seed102_lag/snapshots/c3:2" \
         "ftp_lagc2_s0:1,ftp_lagc2_s1:1,ftp_t4c4_s0:1,ftp_t4c4_s1:1,tta8_s102c3:2"; do
  say "blend $B"
  python3 blend.py --runs $B 2>&1 | grep -v Warning | grep -E "val_all" | head -3 >> $L
done
say DONE
