#!/usr/bin/env bash
H=${WORK_ROOT:-.}/hack; G=$H/alt_2026-11-25/boostoof
. $H/e4age_2026-11-20/env.sh
SRC=$V2_STORE; OV=$G/store
rm -rf $OV; mkdir -p $OV
for x in $SRC/* $SRC/.[!.]*; do [ -e "$x" ] && ln -s "$x" "$OV/$(basename "$x")"; done
rm $OV/train_0_32; mkdir $OV/train_0_32
for x in $SRC/train_0_32/* $SRC/train_0_32/.[!.]*; do [ -e "$x" ] && ln -s "$x" "$OV/train_0_32/$(basename "$x")"; done
cp $H/alt_2026-11-25/r40/teacher_e4oof_train_0_32.npy $OV/train_0_32/teacher_e4oof.npy
export V2_STORE=$OV V2_ART=$G/smoke_art PYTHONPATH=$H/e10_2026-11-24/avito-ranker-v8:$PYTHONPATH OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
mkdir -p $V2_ART; cd $G
SF_ACCUM=1 WORKERS=2 E4_TRAIN_STORES=train_0_32 bash pkg/avito-ranker-v8/scripts/run_e4.sh boost_oof 66 --cycles 1 --max_steps 6 --warmup 2 --ckpt_every 4 --stop_at 4 --tag smoke_boost_oof --device cpu --amp off --budget 3000
echo SMOKE_EXIT $?
