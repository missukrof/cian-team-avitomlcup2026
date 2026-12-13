# fresh4: incremental val-f5x inference for finished t_* heads while the campaign runs. Stops when campaign done and nothing pending.
cd work/fresh4_1118
export EMBCPU=1 BUDGET=15000 OMP_NUM_THREADS=4
while true; do
  P=$(for d in runs/t_*; do r=$(basename $d); [ -f $d/test_pred_best.npy ] && [ ! -f preds/f5x/val_${r}_best.npy ] && echo -n "$r:best,"; done)
  if [ -n "$P" ]; then
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$used" -lt 70000 ]; then echo "$(date +%T) pred ${P%,}"; python src/pred4.py f5x val f5w=f5wx ${P%,}; fi
  elif grep -q "campaign t done" logs/chain_camp.log; then echo "pred_tinc done"; break; fi
  sleep 60
done
