#!/bin/bash
# Б10 шаг 10, 27.11 на H100: третье поколение учеников. Учитель s2mean2 — среднее учеников второго поколения 971, 972;
# ученик 981 с дообучением и срез. Если под переедет на L4 до конца, ученик учится там заново (train_host).
# Запуск: tools/launch hv_gen3 'bash ranker/l4/gen3.sh'

cd work/fresh12_1126/ranker || exit 1
source l4/hv_lib.sh

PYTHONPATH=$PWD/code env/bin/python code/scripts/05_build_teacher.py dump "$CHECKPOINTS/s2_noenc_s971.pt" \
    "$CHECKPOINTS/s2_noenc_s972.pt" --out-file artifacts/teachers/student_gen2_a.npy
echo "HV_DUMP_S2 rc $?"
PYTHONPATH=$PWD/code env/bin/python code/scripts/05_build_teacher.py average l4/recipes/teacher_s2mean2.toml
echo "HV_S2MEAN2 rc $?"

train_native student_gen3_noenc 981 s3_noenc_s981
finetune s3_noenc_s981
slice s3_noenc_s981_tf t:s3_noenc_s981 f:s3_noenc_s981 > ../logs/hv_slice_s3_noenc_s981_tf.log 2>&1
echo HV_GEN3_DONE
