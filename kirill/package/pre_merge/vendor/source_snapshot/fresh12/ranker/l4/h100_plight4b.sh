#!/bin/bash
# Б10 карточка 25, 28.11 19:55: досчёт после гибели 994 (OOM CPU на шаге ≈ 78 тыс.) — 994 с промежуточного чекпойнта,
# его дообучение и срез, пул четырёх лёгких, цена на свежем val. Тяжёлого на CPU рядом не запускать.
# Запуск: tools/launch hv_plight4b 'bash ranker/l4/h100_plight4b.sh'

cd work/fresh12_1126/ranker || exit 1
source l4/hv_lib.sh

train_host student_plight_gen4_noenc 994 p4_noenc_s994
finetune p4_noenc_s994
slice p4_noenc_s994_tf t:p4_noenc_s994 f:p4_noenc_s994 > ../logs/hv_slice_p4_noenc_s994_tf.log 2>&1
slice ppool4_tf t:p_noenc_s951 t:p_noenc_s952 t:p4_noenc_s993 t:p4_noenc_s994 \
    f:p_noenc_s951 f:p_noenc_s952 f:p4_noenc_s993 f:p4_noenc_s994 > ../logs/hv_slice_ppool4_tf.log 2>&1
bash l4/plight_price.sh ppool4 p_noenc_s951 p_noenc_s952 p4_noenc_s993 p4_noenc_s994
echo HV_PLIGHT4B_DONE
