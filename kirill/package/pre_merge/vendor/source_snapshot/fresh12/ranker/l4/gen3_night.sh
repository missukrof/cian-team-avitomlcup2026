#!/bin/bash
# Б10 шаг 12, ночь 27–28.11 на L4 (Кирилл: «ставь на ночь на l4 что-то пусть обучается»): два ученика третьего поколения
# 981 и 982 на учителе s2mean2 (среднее учеников 971 и 972), train в памяти CPU, дообучение на val и срезы; затем срез
# пары. Ждёт конца сборки c22 (PID из аргумента): сеть держит 38 ГБ из 62 ГБ памяти пода.
# Запуск: tools/launch hv_gen3_night 'bash ranker/l4/gen3_night.sh PID'

cd work/fresh12_1126/ranker || exit 1
source l4/hv_lib.sh
while kill -0 "$1" 2>/dev/null; do sleep 20; done

gen3=()
for seed in 981 982; do
    train_host student_gen3_noenc "$seed" "s3_noenc_s$seed"
    finetune "s3_noenc_s$seed"
    slice "s3_noenc_s${seed}_tf" "t:s3_noenc_s$seed" "f:s3_noenc_s$seed" > "../logs/hv_slice_s3_noenc_s${seed}_tf.log" 2>&1
    gen3+=("t:s3_noenc_s$seed" "f:s3_noenc_s$seed")
done
slice s3pool2_tf "${gen3[@]}" > ../logs/hv_slice_s3pool2_tf.log 2>&1
echo HV_GEN3_NIGHT_DONE
