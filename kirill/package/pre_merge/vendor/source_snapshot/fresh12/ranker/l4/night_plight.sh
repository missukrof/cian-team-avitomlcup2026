#!/bin/bash
# Б10, ночь 26–27.11 на H100: два ученика вида popularity_light без энкодера (их FD16P20 подмешивает таких с весом 0.2,
# на паблике +0.00052). Учатся с train в памяти CPU рядом с основной цепочкой h100_chain.sh, после учителя mean4.
# Запуск: tools/launch hv_night_plight 'bash ranker/l4/night_plight.sh'

cd work/fresh12_1126/ranker || exit 1
source l4/hv_lib.sh
until grep -q "HV_MEAN4 rc" ../logs/hv_h100.log; do sleep 60; done
grep -q "HV_MEAN4 rc 0" ../logs/hv_h100.log || exit 1
for seed in 951 952; do
    train_host student_plight_noenc "$seed" "p_noenc_s$seed"
    finetune "p_noenc_s$seed"
    slice "p_noenc_s${seed}_tf" "t:p_noenc_s$seed" "f:p_noenc_s$seed" > "../logs/hv_slice_p_noenc_s${seed}_tf.log" 2>&1 &
done
slice ppool2_tf t:p_noenc_s951 t:p_noenc_s952 f:p_noenc_s951 f:p_noenc_s952 > ../logs/hv_slice_ppool2_tf.log 2>&1
wait
echo HV_NIGHT_PLIGHT_DONE
