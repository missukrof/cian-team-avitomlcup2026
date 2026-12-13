#!/bin/bash
# Б10 шаг 14 (в), 28.11 на H100: ученик третьего поколения 982 заново (ночная цепочка на L4 погибла при переезде пода
# на шаге 85 000), train на GPU, дообучение на val и срез; затем пул c23 со средним веток f учеников 981 и 982.
# Запуск: tools/launch hv_h100_982 'bash ranker/l4/h100_982.sh'
cd work/fresh12_1126/ranker || exit 1
source l4/hv_lib.sh

train_native student_gen3_noenc 982 s3_noenc_s982
finetune s3_noenc_s982
slice s3_noenc_s982_tf t:s3_noenc_s982 f:s3_noenc_s982 > ../logs/hv_slice_s3_noenc_s982_tf.log 2>&1
bash l4/c25_gen3pair.sh 999999 > ../logs/c25_gen3pair.log 2>&1
echo HV_H100_982_DONE
