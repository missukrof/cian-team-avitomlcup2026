#!/usr/bin/env bash
# ==============================================================================
# Post-Merge Stage (Cross-Pollinated): Train all 9 PairEdge-V4-KFEAT59 models (s2501..s2509)
# Exact 1:1 reproduction of post_merge/configs/kfeat59_pe_v4__*/args.json!
# Combines Sasha's PairEdge-V4 / BiGRU + pop6 + X2(37) + CF24 pipeline with:
#   - Kirill's 59 tabular cross-features (--kfeat 59 --kfeat_drop 0.2:
#       f5w [22, val_f5w_hmatch] + covis2 [8] + ist2c [6] + ab_counts_AB [23])
#   - Upgraded pairwise attention bias (--pbias 1), history item pop (--hpop 1),
#     Hadamard user-item products (--had 1), BiGRU history encoder (s2503, s2507),
#     and Softmax+LambdaRank loss (s2504).
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="$(cd "$ROOT/.." && pwd)"
PY="${PY:-python3}"
export CUP3_DATA="${CUP3_DATA:-$PKG/data/cup3}"
export CUP3_POP="${CUP3_POP:-$PKG/data/pop14}"
X2_DIR="${CUP3_X2:-$PKG/data/x2_37}"
CF24_DIR="${CUP3_CF24:-$PKG/data/cf24}"
KFEAT_DIR="${KFEAT_DIR:-$PKG/data/kfeat59}"
HPOP_DIR="${HPOP_DIR:-$PKG/data/hpop}"
OUT_DIR="${OUT_DIR:-$ROOT/runs_post_merge/runs_pe_kfeat}"

mkdir -p "$OUT_DIR"
export PYTHONPATH="$PKG/pre_merge/src/prep:$ROOT/src/train:${PYTHONPATH:-}"

COMMON="--stage pre --out $OUT_DIR \
  --arch xdec --heads 8 --le 2 --ff 4 --drop 0.0 --hcap 256 \
  --bias 1 --cbias 3 --xfeat 1 --imlp 2 --lsim 4 --lsf 2 \
  --pbias 1 --hpop 1 --hpop_dir $HPOP_DIR --had 1 --save_best 1 \
  --pop 6 --pop_drop 0.6 --x2 37 --x2_dir $X2_DIR --x2_drop 0.35 --cf 24 --cf_dir $CF24_DIR --cf_drop 0.25 \
  --kfeat 59 --kfeat_dir $KFEAT_DIR --kfeat_drop 0.2 \
  --aux_w 5.0 --aux_kind list --aux_tau 10.0 --aux_cat 5.0 --aux_ctau 3.0 \
  --ssl_vt 8 --ssl_w 0.5 --ssl_bs 256 --ssl_rate 0.15 \
  --lr 4.5e-4 --wd 0.05 --warm 1000 --ema 0.9996 --fp16 0 \
  --train_lo 0 --data_dev cpu --threads 8"

run_kfeat () {
  local NAME=$1; shift
  echo ">>> Training Post-Merge KFEAT59 model: $NAME"
  $PY -u "$ROOT/src/train/cup3_v6x_pe_pro.py" --name "$NAME" "$@" $COMMON
}

# Wave 1 (5x block: s2501..s2505)
run_kfeat pe_v4_KFEAT59_d384_ld5_pb_hp_had_ep3_s2501       --henc tf  --d 384 --ld 5 --loss sm     --colddrop 0.00 --epochs 3.0 --bs 208 --tok 78000 --eval_every 12000 --seed 2501
run_kfeat pe_v4_KFEAT59_d320_ld5_cd15_pb_hp_had_ep3_s2502  --henc tf  --d 320 --ld 5 --loss sm     --colddrop 0.15 --epochs 3.0 --bs 208 --tok 78000 --eval_every 12000 --seed 2502
run_kfeat pe_v4_KFEAT59_gru_d320_ld5_pb_hp_had_ep3_s2503   --henc gru --d 320 --ld 5 --loss sm     --colddrop 0.00 --epochs 3.0 --bs 208 --tok 78000 --eval_every 12000 --seed 2503
run_kfeat pe_v4_KFEAT59_d384_ld5_smlam_pb_hp_had_ep3_s2504 --henc tf  --d 384 --ld 5 --loss sm+lam --colddrop 0.00 --epochs 3.0 --bs 208 --tok 78000 --eval_every 12000 --seed 2504
run_kfeat pe_v4_KFEAT59_d384_ld5_pb_hp_had_ep28_s2505      --henc tf  --d 384 --ld 5 --loss sm     --colddrop 0.00 --epochs 2.8 --bs 208 --tok 78000 --eval_every 11500 --seed 2505

# Wave 2 (+4 models -> 9x & top6 blocks: s2506..s2509)
run_kfeat pe_v4_KFEAT59_d384_ld5_pb_hp_had_ep28_s2506      --henc tf  --d 384 --ld 5 --loss sm     --colddrop 0.00 --epochs 2.8 --bs 208 --tok 78000 --eval_every 11500 --seed 2506
run_kfeat pe_v4_KFEAT59_gru_d384_ld5_pb_hp_had_ep28_s2507  --henc gru --d 384 --ld 5 --loss sm     --colddrop 0.00 --epochs 2.8 --bs 192 --tok 72000 --eval_every 11500 --seed 2507
run_kfeat pe_v4_KFEAT59_d448_ld5_pb_hp_had_ep28_s2508      --henc tf  --d 448 --ld 5 --loss sm     --colddrop 0.00 --epochs 2.8 --bs 192 --tok 68000 --eval_every 11500 --seed 2508
run_kfeat pe_v4_KFEAT59_d384_ld6_pb_hp_had_ep28_s2509      --henc tf  --d 384 --ld 6 --loss sm     --colddrop 0.00 --epochs 2.8 --bs 192 --tok 66000 --eval_every 11500 --seed 2509

echo "All 9 KFEAT59 models completed."
