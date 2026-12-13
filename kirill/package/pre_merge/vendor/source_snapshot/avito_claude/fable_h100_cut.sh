#!/bin/bash
# fable 05.11: next-k self-supervision from a random cut depth (fable_train_nn_v11.py + fable_overnight3.py, --cut SHARE):
# in a share SHARE of sequences (train batches and SSL-only batches) every history event fresher than d + k is hidden, d ~ U{0..64},
# k ~ U{1..16}, the InfoNCE / MLM targets are the k events in [d, d + k). Recipe otherwise as seed103_ssl (lag stats, --nce 0.1
# --span 0.5 --ssl-extra val,test --ssl-every 4). Each line is stopped after the eval at step 18000: compare val_all at
# 6000 / 12000 / 18000 with seed103_ssl 0.37496 / 0.37855 / 0.38170, the lines without SSL 0.3783-0.3787 at 18000, and with
# seed110_ssl_cut (cut only in SSL-only batches, fixed k = 16, --ssl-every 2) and seed109_ssl_dense.
# Usage: bash fable_h100_cut.sh [0.5|1.0|sslonly|both]   (both = 0.5 and 1.0 in parallel)
#   0.5     seed111_ssl_cut05  --cut 0.5
#   1.0     seed112_ssl_cut10  --cut 1.0            (every train sequence is ranked with its freshest d + k events hidden)
#   sslonly seed113_ssl_cutso  --cut 1.0 --cut-ssl-only  (train batches as seed103_ssl; cut only on val/test histories)
# log logs/fable_h100_cut.log; stop before start: touch logs/fable_h100_cut.STOP; stop a line: pkill -f "fable_overnight3.py --run NAME "
cd ~/avito_claude
L=logs/fable_h100_cut.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
[ -f logs/fable_h100_cut.STOP ] && { say STOP; exit 0; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
say "start, $(nvidia-smi --query-gpu=name --format=csv,noheader)"
PY=/opt/conda/bin/python
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume"
SSL="--nce 0.1 --span 0.5 --ssl-extra val,test --ssl-every 4"
line() {  # line NAME SEED ARGS...
  local name=$1 seed=$2; shift 2
  say "start $name $*"
  $PY fable_overnight3.py --run $name --seed $seed $COMMON "$@" >> logs/$name.log 2>&1
  say "exit $name rc=$? $(grep -h '"eval"\|"snapshot"' runs/$name/train.jsonl 2>/dev/null | grep -o '"step": [0-9]*, "val_all": [0-9.]*' | tr '\n' ' ')"
}
stop_at() {  # stop_at NAME STEP: kill the run after its eval at STEP
  until grep -q "\"event\": \"eval\", \"step\": $2," runs/$1/train.jsonl 2>/dev/null; do
    sleep 60; pgrep -f "[f]able_overnight3.py --run $1 " > /dev/null || return
  done
  say "$1 eval $2 reached: $(grep -h '"eval"' runs/$1/train.jsonl | grep -o '"step": [0-9]*, "val_all": [0-9.]*' | tr '\n' ' ')"
  pkill -f "[f]able_overnight3.py --run $1 "
}
W=${1:-both}
case $W in
  0.5|both) line seed111_ssl_cut05 111 $SSL --cut 0.5 & stop_at seed111_ssl_cut05 18000 & ;;
esac
case $W in
  1.0|both) line seed112_ssl_cut10 112 $SSL --cut 1.0 & stop_at seed112_ssl_cut10 18000 & ;;
esac
case $W in
  sslonly) line seed113_ssl_cutso 113 $SSL --cut 1.0 --cut-ssl-only & stop_at seed113_ssl_cutso 18000 & ;;
esac
wait
say DONE
