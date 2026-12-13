#!/bin/bash
# SSL experiments (overnight2.py, v10 model): in-batch InfoNCE on masked history events, masking of the most recent
# 1-8 events, SSL-only batches from val/test histories.
#   ssl_ft_c1    - fine-tune of main c1 with the scr_recent_lag recipe + SSL (compare with scr_recent_lag c1)
#   seed103_ssl  - from scratch like seed_chain.sh + SSL (compare with seed101_lag / seed102_lag), then recency fine-tune
cd ~/avito_claude
L=logs/ssl_chain.log
say() { echo "$(date +%T) $*" >> $L; }
PY=/opt/conda/bin/python
SSL="--nce 0.1 --span 0.5 --ssl-extra val,test --ssl-every 4"
run() {  # run NAME ARGS...: retry until runs/NAME/DONE
  local name=$1; shift
  for i in 1 2 3 4; do
    [ -f runs/$name/DONE ] && break
    say "start $name try $i"
    $PY overnight2.py --run $name "$@" >> logs/$name.log 2>&1
    say "exit $name rc=$?"
    sleep 20
  done
  [ -f runs/$name/DONE ] || { say "FAILED $name"; return 1; }
}
case $1 in
  ft)
    run ssl_ft_c1 --init runs/night_dcn_mlm/snapshots/c1/model.pt --cycles 1 --cycle-steps 6000 --peak 1e-4 --warmup 300 \
      --train-from-day 11 --eval-every 3000 --local-only --workers 4 --amp bf16 --seed 51 --train-stats c_stats_lag.npy $SSL ;;
  seed)
    run seed103_ssl --resume --cycles 3 --seed 103 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 $SSL && \
    run seed103_ssl_rec --init runs/seed103_ssl/snapshots/c3/model.pt --cycles 1 --cycle-steps 6000 --peak 1e-4 --warmup 300 \
      --train-from-day 11 --eval-every 3000 --local-only --workers 4 --amp bf16 --seed 103 --train-stats c_stats_lag.npy $SSL ;;
esac
say "$1 done"
