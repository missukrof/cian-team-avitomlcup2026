#!/bin/bash
# Б10, ночь 26–27.11 на H100: дообучение на val каждого ученика h100_chain.sh сразу после него и срез смеси веток
# 0.5 / 0.5 (как их W8); после цепочки — ещё 4 ученика (сиды 955–958) с дообучением и срез пула 8.
# Запуск: tools/launch hv_night_full 'bash ranker/l4/night_full.sh'

cd work/fresh12_1126/ranker || exit 1
source l4/hv_lib.sh
for seed in 951 952 953 954; do
    until grep -q "HV_s_noenc_s${seed}_DONE" ../logs/hv_h100.log; do sleep 60; done
    finetune "s_noenc_s$seed"
    slice "s_noenc_s${seed}_tf" "t:s_noenc_s$seed" "f:s_noenc_s$seed" > "../logs/hv_slice_s_noenc_s${seed}_tf.log" 2>&1 &
done
slice spool4_tf t:s_noenc_s951 t:s_noenc_s952 t:s_noenc_s953 t:s_noenc_s954 \
    f:s_noenc_s951 f:s_noenc_s952 f:s_noenc_s953 f:s_noenc_s954 > ../logs/hv_slice_spool4_tf.log 2>&1 &
until grep -q HV_H100_DONE ../logs/hv_h100.log; do sleep 60; done
for seed in 955 956 957 958; do
    train_native student_noenc "$seed" "s_noenc_s$seed"
    finetune "s_noenc_s$seed"
done
members=()
for seed in 951 952 953 954 955 956 957 958; do
    members+=("t:s_noenc_s$seed" "f:s_noenc_s$seed")
done
slice spool8_tf "${members[@]}" > ../logs/hv_slice_spool8_tf.log 2>&1
wait
echo HV_NIGHT_FULL_DONE
