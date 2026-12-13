#!/bin/bash
# Б10 шаг 15, 28.11 на H100: четвёртое поколение учеников. Учитель s3mean2 — среднее учеников третьего поколения 981,
# 982; ученики 991 и 992 (train на GPU по очереди: сеть держит 53 ГБ), дообучение и срезы; затем пул c23 со
# средним веток f третьего и четвёртого поколений (981, 982, 991, 992) с долей 0.4 и 0.5. Ждёт конца цепочки 982
# (PID из аргумента).
# Запуск: tools/launch hv_h100_gen4 'bash ranker/l4/h100_gen4.sh PID'
cd work/fresh12_1126/ranker || exit 1
source l4/hv_lib.sh
while kill -0 "$1" 2>/dev/null; do sleep 20; done

PYTHONPATH=$PWD/code env/bin/python code/scripts/05_build_teacher.py dump "$CHECKPOINTS/s3_noenc_s981.pt" \
    "$CHECKPOINTS/s3_noenc_s982.pt" --out-file artifacts/teachers/student_gen3_a.npy
echo "HV_DUMP_S3 rc $?"
PYTHONPATH=$PWD/code env/bin/python code/scripts/05_build_teacher.py average l4/recipes/teacher_s3mean2.toml
echo "HV_S3MEAN2 rc $?"

for seed in 991 992; do
    train_native student_gen4_noenc "$seed" "s4_noenc_s$seed"
    finetune "s4_noenc_s$seed"
    slice "s4_noenc_s${seed}_tf" "t:s4_noenc_s$seed" "f:s4_noenc_s$seed" > "../logs/hv_slice_s4_noenc_s${seed}_tf.log" 2>&1
done

for split in val test; do
    suffix=$([ "$split" = val ] && echo val_oof || echo test)
    members=()
    for member in s3_noenc_s981 s3_noenc_s982 s4_noenc_s991 s4_noenc_s992; do
        members+=("$PREDICTIONS/nn_${member}_${FINETUNE_TAG}_${suffix}.npy")
    done
    PYTHONPATH=work/fresh_1113/pylib python l4/hv_scores.py "${members[@]}" "$split" "$SCORES/s34pool4_f_${split}.parquet"
    for share in 40 50; do
        PYTHONPATH=work/fresh_1113/pylib python l4/hv_mix.py "$SCORES/g12m5f_${split}.parquet" \
            "$SCORES/s34pool4_f_${split}.parquet" "0.$share" "$SCORES/g15f${share}_${split}.parquet"
    done
done
for share in 40 50; do
    PYTHONPATH=work/fresh11_1124/src:work/fresh_1113/pylib python \
        work/fresh12_1126/src/blend_hv.py "$SCORES/g15f${share}_val.parquet" "$SCORES/g15f${share}_test.parquet" \
        > "../logs/hv_slice_g15f${share}.log" 2>&1
    echo "SLICE_g15f${share} rc $?"
done
echo HV_H100_GEN4_DONE
