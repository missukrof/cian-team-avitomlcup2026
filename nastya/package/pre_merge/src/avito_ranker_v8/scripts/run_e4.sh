#!/usr/bin/env bash
set -euo pipefail
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=$(dirname "$CODE")
export V2_STORE="${V2_STORE:-$ROOT/avito-ranker-v2/store}"
export V2_DATA="${V2_DATA:-$ROOT/files/competition}"
export V2_ART="${V2_ART:-$CODE/e4_artifacts}"
export PYTHONPATH="$CODE:$ROOT/avito-ranker-v7:$ROOT/avito-ranker-v2${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
PYTHON=${PYTHON:-$ROOT/avito-ranker-v2/.venv/bin/python}

arm=${1:?usage: run_e4.sh control\|category\|stats\|stats_recipe\|stats_enhanced\|stats_relations\|stats_heads\|stats_crosspop\|stats_geometry\|stats_refine\|stats_distill\|stats_calibrated\|stats_calibrated_age\|boost_cal\|e10\|e10gen\|e11\|stats_calibrated_age_b\|e5_gate\|e5_fixed\|e5L\|e5L_nomix\|e7_intent\|e7_dro\|e7_ndcg\|e5_router\|e7v2\|e7v3\|e9\|s9\|s9_nosib\|s9_nohb\|s9_noobj\|s10\|s10_nokd\|s10_nohyp\|sf398\|sfbase\|kdstu\|du0\|du0c\|aa_g1\|aa_g1c\|aa_e7\|duo_e7\|joint_free\|joint_shared SEED [trainer options]}
seed=${2:?pass a seed}
shift 2
enhanced=(--click_form vs_negatives --aux 5 --stats --stats_drop 0.30 --aged_scores
          --lmax 256 --d 256 --heads 8 --decoder_layers 3 --metrics 4 --slate_geometry --item_mlp
          --pos_dropout 1 --cdrop 0.5 --budget 32000 --cycles 4 --continuous_lr)
crosspop=(--crosspop --budget 70000 --warmup 1000 --wd 0.05 --ema 0.9996 --official_eval --gate 0.390)
refine=(--aux 0.50 --lr 0.00012 --warmup 500 --ema 0.999 --budget 42000 --cycles 3 --official_eval --gate 0.390
        --init_e4 "$V2_ART/model_stats_enhanced_s${seed}_c1.pt")
joint=(--arch jx --calibrated --time_context --numeric_encoding --d 256 --heads 8 --layers 4 --lmax 256
       --metrics 4 --metric_dim 32 --nearest 0 --click_form vs_negatives --aux 5 --pos_dropout 1 --cdrop 0.5
       --cycles 4 --continuous_lr --warmup 1000 --ema 0.9996 --wd 0.05 --budget 90000 --score_budget 24000
       --official_eval --bf16_seeded_eval --gate 0)
arch=e4
case "$arm" in
  control) flags=(--aux_prefix) ;;
  category) flags=(--aux_prefix --category_loss 0.25) ;;
  stats) flags=(--aux_prefix --category_loss 0.25 --stats --stats_drop 0.30 --aged_scores) ;;
  stats_recipe) flags=(--click_form vs_negatives --aux 5 --stats --stats_drop 0.30 --aged_scores) ;;
  stats_enhanced) flags=("${enhanced[@]}") ;;
  stats_relations) flags=("${enhanced[@]}" --cross_relations --official_eval --gate 0.390) ;;
  stats_heads) flags=("${enhanced[@]}" --separate_order_head --official_eval --gate 0.390) ;;
  stats_crosspop) flags=("${enhanced[@]}" "${crosspop[@]}") ;;
  stats_geometry) flags=("${enhanced[@]}" "${crosspop[@]}" --metric_dim 32 --numeric_encoding --cross_relations --time_context) ;;
  stats_refine) flags=("${enhanced[@]}" "${refine[@]}") ;;
  stats_distill) flags=("${enhanced[@]}" "${refine[@]}" --teacher t4a --kd 0.50) ;;
  stats_calibrated) flags=(--calibrated --crosspop --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
                           --d 256 --heads 8 --lmax 256 --decoder_layers 3 --metrics 4 --metric_dim 32
                           --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
                           --cycles 4 --continuous_lr --warmup 1000 --ema 0.9996 --wd 0.05
                           --budget 90000 --score_budget 24000 --official_eval --bf16_seeded_eval --gate 0) ;;
  boost_cal) flags=(--calibrated --crosspop --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
                    --d 256 --heads 8 --lmax 256 --decoder_layers 3 --metrics 4 --metric_dim 32
                    --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
                    --cycles "${BOOST_CYCLES:-2}" --continuous_lr --warmup 1000 --ema 0.9996 --wd 0.05
                    --budget 90000 --score_budget 24000 --official_eval --bf16_seeded_eval --gate 0
                    --teacher "${BOOST_TEACHER:-new5}" --boost "${BOOST:-1.0}" --boost_own "${BOOST_OWN:-0.5}") ;;
  stats_calibrated_age) flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
                           --d 256 --heads 8 --lmax 256 --decoder_layers 3 --metrics 4 --metric_dim 32
                           --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
                           --cycles 4 --continuous_lr --warmup 1000 --ema 0.9996 --wd 0.05
                           --budget 90000 --score_budget 24000 --official_eval --bf16_seeded_eval --gate 0) ;;
  stats_calibrated_age_b) flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.45 --cdrop 0.5 --time_context --numeric_encoding
                           --d 256 --heads 8 --lmax 256 --decoder_layers 3 --metrics 4 --metric_dim 32
                           --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
                           --cycles 4 --continuous_lr --warmup 1000 --ema 0.9996 --wd 0.05
                           --budget 90000 --score_budget 24000 --official_eval --bf16_seeded_eval --gate 0) ;;
  e5_gate|e5_fixed) arch=e5
                    flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
                           --d 256 --heads 8 --lmax 256 --decoder_layers 3 --jx_layers 4 --metrics 4 --metric_dim 32
                           --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
                           --cycles 4 --continuous_lr --warmup 1000 --ema 0.9996 --wd 0.05 --e5_deep 1.0
                           --budget 90000 --score_budget 24000 --official_eval --bf16_seeded_eval --gate 0)
                    [ "$arm" = e5_gate ] && flags+=(--e5_gate maturity) || flags+=(--e5_gate fixed) ;;
  e5L|e5L_nomix) arch=e5
                    d=${E5L_D:-384}; heads=$(( d / 32 ))
                    flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
                           --d "$d" --heads "$heads" --lmax 256 --layers 3 --decoder_layers 4 --jx_layers 6 --metrics 4 --metric_dim 32
                           --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
                           --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate "${E5_GATE:-maturity}"
                           --budget 90000 --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0)
                    [ "$arm" = e5L ] && flags+=(--feature_mixer 8) ;;
  e7_intent|e7_dro|e7_ndcg)
                    flags=(--calibrated --crosspop --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
                           --d 256 --heads 8 --lmax 256 --decoder_layers 3 --metrics 4 --metric_dim 32
                           --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
                           --cycles 4 --continuous_lr --warmup 1000 --ema 0.9996 --wd 0.05
                           --budget 90000 --score_budget 24000 --official_eval --bf16_seeded_eval --gate 0)
                    case "$arm" in e7_intent) flags+=(--intents 4) ;; e7_dro) flags+=(--dro 0.5 --dro_tau 1.0) ;;
                                   e7_ndcg) flags+=(--ndcg_loss 0.5) ;; esac ;;
  e5_router) arch=e5
                    flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
                           --d 256 --heads 8 --lmax 256 --decoder_layers 3 --jx_layers 4 --metrics 4 --metric_dim 32
                           --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
                           --cycles 4 --continuous_lr --warmup 1000 --ema 0.9996 --wd 0.05 --e5_deep 1.0
                           --budget 90000 --score_budget 24000 --official_eval --bf16_seeded_eval --gate 0 --e5_gate router) ;;
  e7v2) arch=e5
        d=${E7V2_D:-256}; heads=$(( d / 32 ))
        flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d "$d" --heads "$heads" --lmax 256 --layers 3 --decoder_layers 4 --jx_layers 6 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate maturity
               --budget 90000 --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --feature_mixer 8
               --refine_k 32 --refine_layers 2 --ens_heads 4 --ens_keep 0.75 --ens_member_loss 1.0) ;;
  e7v3) arch=e5
        d=${E7V2_D:-256}; heads=$(( d / 32 ))
        flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d "$d" --heads "$heads" --lmax 256 --layers 3 --decoder_layers 4 --jx_layers 6 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate maturity
               --budget 90000 --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --feature_mixer 8
               --refine_k 32 --refine_layers 2 --ens_heads 4 --ens_keep 0.75 --ens_member_loss 1.0 --hyper 16) ;;
  e9) arch=e5
        d=${E7V2_D:-256}; heads=$(( d / 32 ))
        flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d "$d" --heads "$heads" --lmax 256 --layers 3 --decoder_layers 4 --jx_layers 6 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate maturity
               --budget 90000 --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --feature_mixer 8
               --refine_k 32 --refine_layers 2 --ens_heads 4 --ens_keep 0.75 --ens_member_loss 1.0 --hyper 16
               --complement 1.0 --content_deep 0.5) ;;
  s9|s9_nosib|s9_nohb|s9_noobj)
        flags=(--calibrated --crosspop --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d 256 --heads 8 --lmax 256 --decoder_layers 3 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1000 --ema 0.9996 --wd 0.05
               --budget 90000 --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --hyper 16 --group_tokens 96)
        [ "$arm" = s9_nosib ] || flags+=(--sibling --hier_slate)
        [ "$arm" = s9_nohb ] || flags+=(--hyper_blocks 16)
        [ "$arm" = s9_noobj ] || flags+=(--cat_head --category_loss 0.5 --ndcg_loss 0.3) ;;
  s10|s10_nokd|s10_nohyp) arch=e5
        flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d 256 --heads 8 --lmax 256 --layers 3 --decoder_layers 4 --jx_layers 6 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate maturity
               --budget 90000 --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --feature_mixer 8 --hyper 16)
        [ "$arm" = s10_nohyp ] || flags+=(--content_hyper 16)
        [ "$arm" = s10_nokd ] || flags+=(--pi_kd 0.5) ;;
  sf398|sfbase) arch=e5
        flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d 256 --heads 8 --lmax 256 --layers 3 --decoder_layers 4 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate maturity
               --budget 90000 --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --feature_mixer 8
               --refine_k 32 --refine_layers 2 --ens_heads 4 --ens_keep 0.75 --ens_member_loss 1.0 --hyper 16
               --content_hyper 16 --accum "${SF_ACCUM:-1}")
        if [ "$arm" = sf398 ]; then
          flags+=(--jx_layers "${SF_JX_LAYERS:-8}" --jx_d "${SF_JX_D:-384}" --jx_heads "${SF_JX_HEADS:-12}" --content_sibling)
        else
          flags+=(--jx_layers 6)
        fi
        [ "${SF_PIKD:-0}" = 0 ] || flags+=(--pi_kd "$SF_PIKD")
        [ "${SF_COMPLEMENT:-0}" = 0 ] || flags+=(--complement "$SF_COMPLEMENT" --content_deep "${SF_CONTENT_DEEP:-0.5}")
        [ "${SF_INTENTS:-0}" = 0 ] || flags+=(--content_intents "$SF_INTENTS")
        [ -z "${SF_OW:-}" ] || flags+=(--order_weights "$SF_OW") ;;
  kdstu) arch=e5
        flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d 256 --heads 8 --lmax 256 --layers 3 --decoder_layers 4 --jx_layers 6 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate maturity
               --budget 90000 --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --feature_mixer 8
               --refine_k 32 --refine_layers 2 --ens_heads 4 --ens_keep 0.75 --ens_member_loss 1.0 --hyper 16
               --teacher "${KD_TEACHER:-new4}" --kd "${KD_W:-0.5}" --kd_mix --kd_deep "${KD_DEEP:-0.5}" --accum "${SF_ACCUM:-1}")
        [ "${KD_INTENTS:-0}" = 0 ] || flags+=(--intents "$KD_INTENTS")     # I572: IN-0 PASS -> the mixture of intents (collab contour)
        [ -z "${SF_OW:-}" ] || flags+=(--order_weights "$SF_OW") ;;
  du0|du0c|aa_g1|aa_g1c|ah_g1) arch=e4
        flags=(--calibrated --crosspop --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d 256 --heads 8 --lmax 256 --decoder_layers 3 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1000 --ema 0.9996 --wd 0.05
               --budget 90000 --score_budget 24000 --official_eval --bf16_seeded_eval --gate 0 --hyper 16)
        case $arm in
          du0) flags+=(--duo --ncl "${DU_NCL:-0.3}" --budget "${DU_BUDGET:-45000}") ;;
          du0c) flags+=(--duo --ncl 0 --budget "${DU_BUDGET:-45000}") ;;
          aa_g1) flags+=(--anchor "${AA_ANCHOR:-e4oof}" --ncl "${AA_NCL:-0.3}") ;;
          aa_g1c) flags+=(--anchor "${AA_ANCHOR:-e4oof}" --ncl 0) ;;
          ah_g1) flags+=(--anchor "${AA_ANCHOR:-e4oof}" --ncl 0 --anchor_hard "${AH_W:-0.5}") ;;
        esac
        [ -z "${SF_OW:-}" ] || flags+=(--order_weights "$SF_OW") ;;
  aa_e7|duo_e7) arch=e5
        flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d 256 --heads 8 --lmax 256 --layers 3 --decoder_layers 4 --jx_layers 6 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate maturity
               --budget 90000 --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --feature_mixer 8
               --refine_k 32 --refine_layers 2 --ens_heads 4 --ens_keep 0.75 --ens_member_loss 1.0 --hyper 16)
        if [ "$arm" = aa_e7 ]; then flags+=(--anchor "${AA_ANCHOR:-e4oof}" --ncl "${AA_NCL:-0.3}" --accum "${SF_ACCUM:-1}")
        else flags+=(--duo --ncl "${DU_NCL:-0.3}" --budget "${DU_BUDGET:-90000}"); fi
        [ -z "${SF_OW:-}" ] || flags+=(--order_weights "$SF_OW") ;;
  e10)  arch=e5
        flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d 256 --heads 8 --lmax 256 --layers 3 --decoder_layers 4 --jx_layers 6 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate maturity
               --budget "${E10_BUDGET:-90000}" --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --feature_mixer 8
               --refine_k 32 --refine_layers 2 --ens_heads 4 --ens_keep 0.75 --ens_member_loss 1.0 --hyper 16
               --group_tokens 96 --sibling --hier_slate --hyper_blocks 16 --cat_head --category_loss 0.5 --ndcg_loss 0.3
               --complement 1.0 --content_deep 0.5) ;;
  e10gen) arch=e5   # I614 E10-GEN: the E10 recipe + the training-only diffusion head (I515) on the collaborative user token
        flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d 256 --heads 8 --lmax 256 --layers 3 --decoder_layers 4 --jx_layers 6 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate maturity
               --budget "${E10_BUDGET:-90000}" --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --feature_mixer 8
               --refine_k 32 --refine_layers 2 --ens_heads 4 --ens_keep 0.75 --ens_member_loss 1.0 --hyper 16
               --group_tokens 96 --sibling --hier_slate --hyper_blocks 16 --cat_head --category_loss 0.5 --ndcg_loss 0.3
               --complement 1.0 --content_deep 0.5 --gen_head "${GEN_HEAD:-diff}") ;;
  e11)  arch=e5
        flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d 256 --heads 8 --lmax 256 --layers 3 --decoder_layers 4 --jx_layers 6 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate maturity
               --budget "${E10_BUDGET:-90000}" --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --feature_mixer 8
               --refine_k 32 --refine_layers 2 --ens_heads 4 --ens_keep 0.75 --ens_member_loss 1.0 --hyper 16
               --group_tokens 96 --sibling --hier_slate --hyper_blocks 16 --cat_head --category_loss 0.5 --ndcg_loss 0.3
               --complement 1.0 --content_deep 0.5 --accum "${SF_ACCUM:-${E11_ACCUM:-1}}"
               --domain "${E11_DOM:-pc}" --domain_eval 1.0 --order_weights "${E11_OW:-det1}" --mass_flags --dom_cdrop
               --holdout "${E11_HOLD:-h30}" --cool "${E11_COOL:-0.2}" --cool_aux "${E11_COOL_AUX:-0.2}" --cool_dose "${E11_DOSE:-0.02}")
        [ -z "${E11_XHIST:-}" ] || flags+=(--xhist "$E11_XHIST" --xlen "${E11_XLEN:-128}")
        [ -z "${E11_XCAND:-}" ] || flags+=(--xcand "$E11_XCAND") ;;
  joint_free) arch=jx; flags=("${joint[@]}") ;;
  joint_shared) arch=jx; flags=("${joint[@]}" --relation_form shared) ;;
  *) echo "unknown arm: $arm" >&2; exit 2 ;;
esac
train=()
if [ -n "${E4_TRAIN_STORES:-}" ]; then
  IFS=' ' read -r -a stores <<< "$E4_TRAIN_STORES"
else
  stores=()
  for ((i=0; i<512; i+=32)); do stores+=("train_${i}_$((i+32))"); done
fi
for store in "${stores[@]}"; do train+=(--train "$store"); done

exec "$PYTHON" -m avito_ranker_v8.train "${train[@]}" --arch "$arch" --tag "${arm}_s${seed}" --seed "$seed" \
  --d 192 --heads 6 --lmax 128 --layers 2 --decoder_layers 2 --metrics 2 --nearest 8 --metric_bias \
  --aux_form listsm --aux_tau 10 --aux 1 --pos_dropout 0.5 --cdrop 0.35 \
  --budget 16000 --score_budget 16000 --cycles 3 --lr 0.0005 --warmup 1500 --ema 0.9995 \
  --device cuda --amp bf16 --workers "${WORKERS:-4}" --resume --score_test "${flags[@]}" "$@"
