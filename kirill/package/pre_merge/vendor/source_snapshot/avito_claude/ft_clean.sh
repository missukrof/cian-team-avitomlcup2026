#!/bin/bash
# fine-tuning without history masking (mlm/nce off) vs the usual masked fine-tuning; and masked + InfoNCE loss
cd ~/avito_claude
say() { echo "$(date -u +%H:%M:%S) $*" >> logs/ft_clean.log; }
while pgrep -f '[s]sl_ftlr2.sh' > /dev/null; do sleep 20; done
say start
run() {  # name env script src lr
  [ -f logs/ft_clean.STOP ] && { say STOP; exit 0; }
  [ -f runs/$1/test_scores.npy ] && { say skip $1; return; }
  env $2 python3 $3 --src $4 --run $1 --lr $5 --epochs 1 --seed 0 >> logs/$1.log 2>&1
  say "$1 rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$1.log | tail -1)"
}
run ftc_sslc1_clean_lr1e-5_s0 AV_FT_CLEAN=1 finetune_t4v10c.py seed103_ssl/snapshots/c1 1e-5
run ftc_lagc2_clean_s0 AV_FT_CLEAN=1 finetune_t4c.py night_lag/snapshots/c2 3e-5
run ftc_sslc1_clean_lr3e-5_s0 AV_FT_CLEAN=1 finetune_t4v10c.py seed103_ssl/snapshots/c1 3e-5
run ftc_sslc1_nce_lr1e-5_s0 AV_FT_SSL=0.1 finetune_t4v10c.py seed103_ssl/snapshots/c1 1e-5
say DONE
