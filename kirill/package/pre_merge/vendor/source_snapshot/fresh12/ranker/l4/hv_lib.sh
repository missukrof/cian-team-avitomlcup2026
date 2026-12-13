#!/bin/bash
# Б10: общие шаги ночных цепочек H100 — сеть, дообучение на val и срез смеси с c10. Подключается через source из
# ranker/l4/night_*.sh; рабочая папка — work/fresh12_1126/ranker.

export AVITO_PATHS=work/fresh12_1126/ranker/l4/paths_l4.toml
CHECKPOINTS=artifacts/runs/checkpoints
PREDICTIONS=artifacts/runs/predictions
SCORES=work/fresh12_1126/hv_scores
FINETUNE_TAG=n2cpv3s3

train_native() {
    # Сеть их родным путём (train на GPU) с промежуточным чекпойнтом раз в 10 минут: train_native РЕЦЕПТ СИД ИМЯ
    PYTHONPATH=$PWD/code env/bin/python l4/hv_resume.py code/scripts/04_train_member.py "l4/recipes/$1.toml" \
        --seed "$2" --member "$3"
    echo "HV_${3}_DONE rc $?"
}

train_host() {
    # Сеть с train в памяти CPU (hv_l4.py, тоже с промежуточным чекпойнтом), GPU 4–8 ГБ: train_host РЕЦЕПТ СИД ИМЯ
    PYTHONPATH=$PWD/code OMP_NUM_THREADS=10 NUMBA_NUM_THREADS=10 POLARS_MAX_THREADS=10 \
        env/bin/python l4/hv_l4.py code/scripts/04_train_member.py "l4/recipes/$1.toml" --seed "$2" --member "$3"
    echo "HV_${3}_DONE rc $?"
}

finetune() {
    # Их дообучение на val по 5 фолдам пользователей, 31 доп. вход без энкодера: finetune ИМЯ
    PYTHONPATH=$PWD/code OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 \
        env/bin/python l4/hv_l4.py code/scripts/07_finetune.py --checkpoint "$CHECKPOINTS/$1.pt" --member "$1"
    echo "HV_FT_$1 rc $?"
}

slice() {
    # Срез смеси с c10 по среднему предсказаний: slice ИМЯ t:СЕТЬ|f:СЕТЬ ... (t — только train, f — дообученная)
    local name=$1
    shift
    local val=() test=() kind member
    for item in "$@"; do
        kind=${item%%:*}
        member=${item#*:}
        if [ "$kind" = f ]; then
            val+=("$PREDICTIONS/nn_${member}_${FINETUNE_TAG}_val_oof.npy")
            test+=("$PREDICTIONS/nn_${member}_${FINETUNE_TAG}_test.npy")
        else
            val+=("$PREDICTIONS/nn_${member}_trainonly_val.npy")
            test+=("$PREDICTIONS/nn_${member}_trainonly_test.npy")
        fi
    done
    PYTHONPATH=work/fresh_1113/pylib python l4/hv_scores.py "${val[@]}" val "$SCORES/${name}_val.parquet"
    PYTHONPATH=work/fresh_1113/pylib python l4/hv_scores.py "${test[@]}" test "$SCORES/${name}_test.parquet"
    PYTHONPATH=work/fresh11_1124/src:work/fresh_1113/pylib python \
        work/fresh12_1126/src/blend_hv.py "$SCORES/${name}_val.parquet" "$SCORES/${name}_test.parquet"
    echo "HV_SLICE_${name} rc $?"
}
