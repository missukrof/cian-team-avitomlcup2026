#!/bin/bash
# fine-tuning with extra weight on positives unseen among train candidates (test is colder than val)
cd ~/avito_claude
say() { echo "$(date -u +%H:%M:%S) $*" >> logs/ft_clean.log; }
while pgrep -f '[f]t_clean.sh' > /dev/null; do sleep 20; done
run() {
  [ -f logs/ft_clean.STOP ] && { say STOP; exit 0; }
  [ -f runs/$1/test_scores.npy ] && { say skip $1; return; }
  env $2 python3 $3 --src $4 --run $1 --lr $5 --epochs 1 --seed 0 >> logs/$1.log 2>&1
  say "$1 rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$1.log | tail -1)"
}
run ftc_sslc1_coldw1_lr1e-5_s0 AV_FT_COLDW=1 finetune_t4v10c.py seed103_ssl/snapshots/c1 1e-5
run ftc_lagc2_coldw1_s0 AV_FT_COLDW=1 finetune_t4c.py night_lag/snapshots/c2 3e-5
say DONE_COLDW
