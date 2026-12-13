#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}; T=interface/train_dom.parquet; X=interface/extra_hist.parquet; L=runs/gpu_chain.log
RECIPE="--cooldown 0.2 --cool-dose 0.02 --ema 0.999 --holdout 30000 --xfeat"
free_gpu() { n=0; while [ $n -lt 10 ]; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); if [ "$u" -lt 2000 ]; then n=$((n+1)); else n=0; fi; sleep 60; done; }
echo "v6 waiting for a free GPU since $(date -u +%F\ %T)" >> $L; free_gpu; echo "GPU free, start $(date -u +%F\ %T)" >> $L
for sd in 0 1; do for arm in ctrl hist; do
  n=s1_${arm}_s$sd; free_gpu
  case $arm in ctrl) fl="--extra-hist $X --extra-mask-only";; hist) fl="--extra-hist $X";; fut) fl="--extra-hist $X --extra-mask-only --fut-live";; ctext) fl="--extra-hist $X --extra-mask-only --cat-text interface/cat_text.npy";;
               recipe) fl="--extra-hist $X --extra-mask-only --cooldown 0.2 --cool-dose 0.02 --ema 0.999 --holdout 2000 --hold-min-p 0.8 --xfeat";;
               recent) fl="--extra-hist $X --extra-mask-only --cooldown 0.2 --cool-dose 0.02 --cool-recent 4 --ema 0.999 --holdout 2000 --hold-min-p 0.8 --xfeat";;
               cdrop) fl="--extra-hist $X --extra-mask-only --cooldown 0.2 --cool-dose 0.02 --cand-drop 0.2 --ema 0.999 --holdout 2000 --hold-min-p 0.8 --xfeat";; esac
  echo "=== ARM $n $(date -u +%T)" >> $L
  $PY gen/xrank.py --mode rank --file-stride 16 --epochs 5 --no-test --rand-p $T --rand-col pc $fl --seed $sd --out runs/$n --data $D > runs/$n.out 2>&1
  grep -E '^== epoch|^FINAL|^hold-out|^future|^recovered|Error|Traceback' runs/$n.out >> $L
  if [ $arm != fut ]; then $PY gen/xrank.py --mode tholdout --no-test --load runs/$n/ckpt.pt --file-offset 1 --file-stride 2 --rand-p $T --rand-col pc --read-min-p 0.5 --val-dom 1 $(echo $fl | sed 's/--cooldown.*--xfeat/--xfeat/') --out runs/th_tmp --data $D 2>&1 | grep -E 'TRAIN-HOLDOUT|Error|Traceback' >> $L; fi
  if [ $arm = fut ]; then $PY -u -I gen/eval_stack.py --data $D --iface interface --layer interface/f5t2_val.parquet runs/$n 2>&1 | grep -E 'ensemble|== ' | cut -c1-330 >> $L; fi
done; done
echo "recovered-history arms finished $(date -u +%F\ %T)" >> $L
bash gen/run_gmax_precheck.sh; echo "generative precheck finished $(date -u +%F\ %T)" >> $L
for sd in 0 1; do for arm in fut ctext recipe recent cdrop; do
  n=s1_${arm}_s$sd; free_gpu
  case $arm in ctrl) fl="--extra-hist $X --extra-mask-only";; hist) fl="--extra-hist $X";; fut) fl="--extra-hist $X --extra-mask-only --fut-live";; ctext) fl="--extra-hist $X --extra-mask-only --cat-text interface/cat_text.npy";;
               recipe) fl="--extra-hist $X --extra-mask-only --cooldown 0.2 --cool-dose 0.02 --ema 0.999 --holdout 2000 --hold-min-p 0.8 --xfeat";;
               recent) fl="--extra-hist $X --extra-mask-only --cooldown 0.2 --cool-dose 0.02 --cool-recent 4 --ema 0.999 --holdout 2000 --hold-min-p 0.8 --xfeat";;
               cdrop) fl="--extra-hist $X --extra-mask-only --cooldown 0.2 --cool-dose 0.02 --cand-drop 0.2 --ema 0.999 --holdout 2000 --hold-min-p 0.8 --xfeat";; esac
  echo "=== ARM $n $(date -u +%T)" >> $L
  $PY gen/xrank.py --mode rank --file-stride 16 --epochs 5 --no-test --rand-p $T --rand-col pc $fl --seed $sd --out runs/$n --data $D > runs/$n.out 2>&1
  grep -E '^== epoch|^FINAL|^hold-out|^future|^recovered|Error|Traceback' runs/$n.out >> $L
  if [ $arm != fut ]; then $PY gen/xrank.py --mode tholdout --no-test --load runs/$n/ckpt.pt --file-offset 1 --file-stride 2 --rand-p $T --rand-col pc --read-min-p 0.5 --val-dom 1 $(echo $fl | sed 's/--cooldown.*--xfeat/--xfeat/') --out runs/th_tmp --data $D 2>&1 | grep -E 'TRAIN-HOLDOUT|Error|Traceback' >> $L; fi
  if [ $arm = fut ]; then $PY -u -I gen/eval_stack.py --data $D --iface interface --layer interface/f5t2_val.parquet runs/$n 2>&1 | grep -E 'ensemble|== ' | cut -c1-330 >> $L; fi
done; done
echo "step-1 arms finished $(date -u +%F\ %T)" >> $L
free_gpu; echo "XRANK full-train recipe start $(date -u +%F\ %T)" >> $L
$PY gen/xrank.py --mode rank --file-stride 1 --epochs 5 --rand-p $T --rand-col pc $RECIPE --score-test --out runs/full_x_s0 --data $D > runs/full_x_s0.out 2>&1
grep -E '^== epoch|^FINAL|^feeds|^hold-out|Error|Traceback' runs/full_x_s0.out >> $L
$PY -I gen/eval_rank.py runs/full_x_s0 --data $D --iface interface >> $L 2>&1
$PY -u -I gen/eval_stack.py --data $D --iface interface --layer interface/f5t2_val.parquet runs/full_x_s0 >> $L 2>&1
echo "=== val fine-tuning (out-of-fold, LoRA) $(date -u +%T)" >> $L
$PY gen/xrank.py --mode ft --load runs/full_x_s0/ckpt.pt --xfeat --lora 8 --ft-head --ft-lr 1e-3 --ft-epochs 3 --val-dom 1 --score-test --out runs/full_x_s0_ft --data $D > runs/full_x_s0_ft.out 2>&1
grep -E '^before|^fold|^OOF|Error|Traceback' runs/full_x_s0_ft.out >> $L
$PY -u -I gen/eval_stack.py --data $D --iface interface --layer interface/f5t2_val.parquet runs/full_x_s0 runs/full_x_s0_ft >> $L 2>&1
echo "ALT GPU CHAIN DONE $(date -u +%F\ %T)" >> $L
