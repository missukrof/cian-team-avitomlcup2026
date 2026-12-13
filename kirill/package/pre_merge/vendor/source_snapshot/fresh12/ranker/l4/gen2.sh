#!/bin/bash
# Б10 шаг 9, 27.11 на H100: второе поколение учеников. Ночная цепочка night_full.sh останавливается после дообучения
# ученика 955 (её ученики 956–958 не запускаются), срез пула 5 учеников; учитель smean4 — среднее 4 учеников 951–954;
# ученики второго поколения 971 и 972 с дообучением; срезы каждого, их пары и пула 5 + 2.
# Запуск: tools/launch hv_gen2 'bash ranker/l4/gen2.sh'

cd work/fresh12_1126/ranker || exit 1
source l4/hv_lib.sh
NIGHT_PID=4806

until grep -q "HV_FT_s_noenc_s955 rc" ../logs/hv_night_full.log; do sleep 5; done
kill "$NIGHT_PID"
sleep 3
next_run=$(pgrep -f -- "04_train_member.py .*--member s_noenc_s956")
echo "night_full $NIGHT_PID остановлена, ученик 956: ${next_run:-не начат}"
[ -n "$next_run" ] && kill $next_run
echo "HV_NIGHT_FULL_DONE: остановлена после дообучения 955 ради второго поколения (gen2.sh)" >> ../logs/hv_night_full.log

gen1=()
for seed in 951 952 953 954 955; do
    gen1+=("t:s_noenc_s$seed" "f:s_noenc_s$seed")
done
slice spool5_tf "${gen1[@]}" > ../logs/hv_slice_spool5_tf.log 2>&1 &

PYTHONPATH=$PWD/code env/bin/python code/scripts/05_build_teacher.py dump "$CHECKPOINTS/s_noenc_s951.pt" \
    "$CHECKPOINTS/s_noenc_s952.pt" "$CHECKPOINTS/s_noenc_s953.pt" "$CHECKPOINTS/s_noenc_s954.pt" \
    --out-file artifacts/teachers/student_noenc_a.npy
echo "HV_DUMP_S rc $?"
PYTHONPATH=$PWD/code env/bin/python code/scripts/05_build_teacher.py average l4/recipes/teacher_smean4.toml
echo "HV_SMEAN4 rc $?"

gen2=()
for seed in 971 972; do
    train_native student_gen2_noenc "$seed" "s2_noenc_s$seed"
    finetune "s2_noenc_s$seed"
    slice "s2_noenc_s${seed}_tf" "t:s2_noenc_s$seed" "f:s2_noenc_s$seed" > "../logs/hv_slice_s2_noenc_s${seed}_tf.log" 2>&1 &
    gen2+=("t:s2_noenc_s$seed" "f:s2_noenc_s$seed")
done
slice s2pool2_tf "${gen2[@]}" > ../logs/hv_slice_s2pool2_tf.log 2>&1 &
slice smix7_tf "${gen1[@]}" "${gen2[@]}" > ../logs/hv_slice_smix7_tf.log 2>&1
wait
echo HV_GEN2_DONE
