#!/bin/bash
# Б10 карточка 25, 28.11 на H100: два ученика лёгкой популярности без энкодера от учителя s3mean2 — 993 родным путём,
# 994 с train в памяти CPU, параллельно; дообучение на val и срезы; затем пул четырёх лёгких (951, 952 от mean4,
# 993, 994 от s3mean2).
# Запуск: tools/launch hv_plight4 'bash ranker/l4/h100_plight4.sh'

cd work/fresh12_1126/ranker || exit 1
source l4/hv_lib.sh

student() {
    # Ученик, его дообучение и срез: student train_native|train_host СИД
    "$1" student_plight_gen4_noenc "$2" "p4_noenc_s$2"
    finetune "p4_noenc_s$2"
    slice "p4_noenc_s$2_tf" "t:p4_noenc_s$2" "f:p4_noenc_s$2" > "../logs/hv_slice_p4_noenc_s$2_tf.log" 2>&1
}

student train_native 993 &
sleep 600
student train_host 994 &
wait
slice ppool4_tf t:p_noenc_s951 t:p_noenc_s952 t:p4_noenc_s993 t:p4_noenc_s994 \
    f:p_noenc_s951 f:p_noenc_s952 f:p4_noenc_s993 f:p4_noenc_s994 > ../logs/hv_slice_ppool4_tf.log 2>&1
echo HV_PLIGHT4_DONE
