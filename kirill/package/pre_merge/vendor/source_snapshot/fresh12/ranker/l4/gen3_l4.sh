#!/bin/bash
# Б10 шаг 10 на L4 (27.11): ученик третьего поколения 981 заново — на H100 его прервала смена пода на шаге 40 000.
# Учитель s2mean2 уже собран (artifacts/teachers/teacher_s2mean2.npy); train в памяти CPU (train_host), затем
# дообучение на val и срез.
# Запуск: tools/launch hv_gen3_l4 'bash ranker/l4/gen3_l4.sh'

cd work/fresh12_1126/ranker || exit 1
source l4/hv_lib.sh
train_host student_gen3_noenc 981 s3_noenc_s981
finetune s3_noenc_s981
slice s3_noenc_s981_tf t:s3_noenc_s981 f:s3_noenc_s981 > ../logs/hv_slice_s3_noenc_s981_tf.log 2>&1
echo HV_GEN3_L4_DONE
