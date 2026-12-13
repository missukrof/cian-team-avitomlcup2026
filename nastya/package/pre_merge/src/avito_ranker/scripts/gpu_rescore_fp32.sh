#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
grep -q "def fp32_out" avito_ranker/nn/ranker.py || { echo "old code: unzip the current avito-ranker-code.zip first"; exit 1; }
E4=NN_BNEG40_ep4_b_hist; E6=NN_BNEG40_ep6_b_hist
STEMS=(
  ${E4}_ple_tower_aux0.5_s0 ${E4}_ple_tower_s0 ${E4}_ple_tower_pd0.3_aux0.5_s0
  ${E4}_ple_tower_pd0.3_aux0.5_wa_s1 ${E4}_ple_tower_pd0.3_aux0.5_wa_s1_last
  ${E4}_ple_tower_pd0.3_aux0.5_wa_s2 ${E4}_ple_tower_pd0.3_aux0.5_wa_s2_last
  ${E6}_ple_tower_pd0.3_aux0.5_wa_s0 ${E6}_ple_tower_pd0.3_aux0.5_wa_s0_last
  ${E4}_ple_s0 ${E4}_ple_s1 ${E4}_ple_s2 ${E6}_ple_s0 ${E4}_s0
)
for s in "${STEMS[@]}"; do
  if [ ! -f "$OUT/$s.pt" ]; then echo "[$(ts)] skip $s: no checkpoint here"; continue; fi
  step "fp32_${s#NN_BNEG40_}" $AR --config $C rescore --model "$OUT/$s.pt" --label "${s}_fp32"
done
scripts/pack_results.sh rescore_fp32 $(for s in "${STEMS[@]}"; do echo "${s}_fp32"; done)
echo "[$(ts)] fp32 rescoring done"
