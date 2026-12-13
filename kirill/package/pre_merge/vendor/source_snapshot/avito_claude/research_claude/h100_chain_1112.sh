#!/bin/bash
# 12.11 claude: one command for the new server (H100). Restores work/tmp/avito_claude (pack.py val,test,train 12 + stats_to_cache_20261110.py, file
# sizes against research_claude/cache_manifest_1112.txt), resumes line 149 and its tail, checks research_claude/cfv_ft_fut2_c0.py on the GPU with
# the probe snapshot cfv_s8, and, when line 149 has its snapshot c3, starts the full line with own item vectors (seed 150, tag 50) and its tail.
# Log logs/h100_chain_1112.log. The line with vectors was approved by Kirill on 12.11.
cd ~/avito_claude; L=logs/h100_chain_1112.log; PY=/opt/conda/bin/python
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
say "start on $(nvidia-smi --query-gpu=name --format=csv,noheader)"
if [ ! -f work/tmp/avito_claude/RESTORED ]; then
  R=research_claude/restore_20261112a.log
  echo "$(date -u +%T) pack start" >> $R
  $PY pack.py val,test,train 12 >> $R 2>&1; echo "$(date -u +%T) pack rc=$?" >> $R
  $PY research_claude/stats_to_cache_20261110.py >> $R 2>&1; echo "$(date -u +%T) stats rc=$?" >> $R
  find work/tmp/avito_claude -type f ! -name RESTORED -printf '%s %P\n' | sort -k2 > work/tmp/cache_manifest_now.txt
  if cmp -s work/tmp/cache_manifest_now.txt research_claude/cache_manifest_1112.txt; then
    touch work/tmp/avito_claude/RESTORED; say "cache restored, sizes match the manifest"
  else
    say "cache differs from the manifest, stop: $(diff work/tmp/cache_manifest_now.txt research_claude/cache_manifest_1112.txt | head -5 | tr '\n' ';')"; exit 1
  fi
fi
N9=seed149_d512L10_preM60L64_cmlm2_k3past; N0=seed150_d512L10_init145p10_cfv
nohup bash research_claude/line_train_k3_b128_1111.sh 149 512 10 49 > logs/line_train_49_h100_1112.out 2>&1 &
nohup bash research_claude/line_tail_1110.sh 49 $N9 research_fable2/k3_ft_fut2_c0.py > logs/line_tail_49_h100_1112.out 2>&1 &
say "line 149 resumed, tail started"
(
  [ -e runs/cfvft_check_1112 ] && exit 0
  $PY research_claude/cfv_ft_fut2_c0.py --src ../research_claude/runs_kf1111/cfv_s8/snapshots/c1 --run cfvft_check_1112 --seed 0 --full-p 1.0 > logs/cfvft_check_1112.log 2>&1
  say "fine-tune check of the net with vectors rc=$? $(tail -c 400 logs/cfvft_check_1112.log | grep -o '"base": [0-9.]*\|"finetuned_oof": [0-9.]*' | tr '\n' ' ')"
) &
until [ -f runs/$N9/snapshots/c3/test_scores.npy ]; do sleep 20; done
say "line 149 has c3, starting the line with vectors $N0"
nohup bash research_claude/line_train_cfv_1112.sh 150 512 10 50 > logs/line_train_50_h100_1112.out 2>&1 &
nohup bash research_claude/line_tail_1110.sh 50 $N0 research_claude/cfv_ft_fut2_c0.py > logs/line_tail_50_h100_1112.out 2>&1 &
say "line 150 and its tail started"
wait
