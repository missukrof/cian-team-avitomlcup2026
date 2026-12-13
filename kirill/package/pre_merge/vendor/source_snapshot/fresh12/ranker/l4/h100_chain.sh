#!/bin/bash
# Б10 на H100 (26.11): после сети учителя 953 — сети 954 и 951, выгрузки и среднее учителя mean4, ученики 951–954.
# Сети и выгрузки — их родным путём (train на GPU). Срезы смеси с c10 (fresh12/src/blend_hv.py) идут фоном в
# logs/hv_slice_<имя>.log: пул из 4 сетей учителя, каждый ученик, среднее 2 и 4 учеников.
# Запуск: tools/launch hv_h100 'bash ranker/l4/h100_chain.sh'

cd work/fresh12_1126/ranker || exit 1
SCORES=work/fresh12_1126/hv_scores
export AVITO_PATHS=$PWD/l4/paths_l4.toml
CHECKPOINTS=artifacts/runs/checkpoints
PREDICTIONS=artifacts/runs/predictions

slice() {
    # Срез смеси с c10 по среднему предсказаний сетей: slice ИМЯ СЕТЬ [СЕТЬ ...]
    local name=$1
    shift
    local val=() test=()
    for member in "$@"; do
        val+=("$PREDICTIONS/nn_${member}_trainonly_val.npy")
        test+=("$PREDICTIONS/nn_${member}_trainonly_test.npy")
    done
    PYTHONPATH=work/fresh_1113/pylib python l4/hv_scores.py "${val[@]}" val "$SCORES/${name}_val.parquet"
    PYTHONPATH=work/fresh_1113/pylib python l4/hv_scores.py "${test[@]}" test "$SCORES/${name}_test.parquet"
    PYTHONPATH=work/fresh11_1124/src:work/fresh_1113/pylib python work/fresh12_1126/src/blend_hv.py \
        "$SCORES/${name}_val.parquet" "$SCORES/${name}_test.parquet"
    echo "HV_SLICE_${name} rc $?"
}

train_member() {
    # Одна сеть их 04_train_member.py: train_member РЕЦЕПТ СИД ИМЯ
    PYTHONPATH=$PWD/code env/bin/python code/scripts/04_train_member.py "l4/recipes/$1.toml" --seed "$2" --member "$3"
    echo "HV_${3}_DONE rc $?"
}

until grep -q HV_T953_DONE ../logs/hv_h953.log; do sleep 60; done
for seed in 954 951; do
    train_member teacher_noenc "$seed" "t_noenc_s$seed"
done
slice tpool4 t_noenc_s951 t_noenc_s952 t_noenc_s953 t_noenc_s954 > ../logs/hv_slice_tpool4.log 2>&1 &

mkdir -p artifacts/teachers
PYTHONPATH=$PWD/code env/bin/python code/scripts/05_build_teacher.py dump \
    "$CHECKPOINTS/t_noenc_s951.pt" "$CHECKPOINTS/t_noenc_s952.pt" --out-file artifacts/teachers/teacher_noenc_a.npy
echo "HV_DUMP_A rc $?"
PYTHONPATH=$PWD/code env/bin/python code/scripts/05_build_teacher.py dump \
    "$CHECKPOINTS/t_noenc_s953.pt" "$CHECKPOINTS/t_noenc_s954.pt" --out-file artifacts/teachers/teacher_noenc_b.npy
echo "HV_DUMP_B rc $?"
PYTHONPATH=$PWD/code env/bin/python code/scripts/05_build_teacher.py average l4/recipes/teacher_mean4.toml
echo "HV_MEAN4 rc $?"

for seed in 951 952 953 954; do
    train_member student_noenc "$seed" "s_noenc_s$seed"
    slice "s_noenc_s$seed" "s_noenc_s$seed" > "../logs/hv_slice_s_noenc_s$seed.log" 2>&1 &
    if [ "$seed" = 952 ]; then
        slice spool2 s_noenc_s951 s_noenc_s952 > ../logs/hv_slice_spool2.log 2>&1 &
    fi
done
slice spool4 s_noenc_s951 s_noenc_s952 s_noenc_s953 s_noenc_s954 > ../logs/hv_slice_spool4.log 2>&1
wait
echo HV_H100_DONE
