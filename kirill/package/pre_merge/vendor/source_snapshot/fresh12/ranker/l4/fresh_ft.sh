#!/bin/bash
# Карточка 27: дообучение на val членов пула c24 (ветки f 951–955, 971, 972, 981) из освежённого кэша K в две
# очереди, пул как g13f40 и его срез с c10. Запуск: tools/launch fresh_ft 'K=4 bash ranker/l4/fresh_ft.sh'
cd work/fresh12_1126/ranker || exit 1
source l4/hv_lib.sh
root=artifacts/fresh_k$K
fresh=$root/runs/predictions

fresh_finetune() {
    PYTHONPATH=$PWD/code AVITO_PATHS=$PWD/$root/paths.toml OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 POLARS_MAX_THREADS=4 \
        OPENBLAS_NUM_THREADS=1 env/bin/python l4/hv_l4.py code/scripts/07_finetune.py \
        --checkpoint "$CHECKPOINTS/$1.pt" --member "$1" --out-dir "$root/runs" > "../logs/fresh_ft_k${K}_$1.log" 2>&1
    echo "FT $1 rc $?"
}

lane() {
    for member in "$@"; do
        fresh_finetune "$member"
    done
}

lane s_noenc_s951 s_noenc_s953 s_noenc_s955 s2_noenc_s972 &
lane s_noenc_s952 s_noenc_s954 s2_noenc_s971 s3_noenc_s981 &
wait
for split in val test; do
    suffix=$([ "$split" = val ] && echo val_oof || echo test)
    first=()
    for seed in 951 952 953 954 955; do
        first+=("$fresh/nn_s_noenc_s${seed}_${FINETUNE_TAG}_${suffix}.npy")
    done
    PYTHONPATH=work/fresh_1113/pylib python l4/hv_scores.py "${first[@]}" "$split" \
        "$SCORES/fk${K}_spool5_f_${split}.parquet"
    PYTHONPATH=work/fresh_1113/pylib python l4/hv_scores.py "$fresh/nn_s2_noenc_s971_${FINETUNE_TAG}_${suffix}.npy" \
        "$fresh/nn_s2_noenc_s972_${FINETUNE_TAG}_${suffix}.npy" "$split" "$SCORES/fk${K}_s2pool2_f_${split}.parquet"
    PYTHONPATH=work/fresh_1113/pylib python l4/hv_scores.py "$fresh/nn_s3_noenc_s981_${FINETUNE_TAG}_${suffix}.npy" \
        "$split" "$SCORES/fk${K}_s3_981_f_${split}.parquet"
    PYTHONPATH=work/fresh_1113/pylib python l4/hv_mix.py "$SCORES/fk${K}_spool5_f_${split}.parquet" \
        "$SCORES/fk${K}_s2pool2_f_${split}.parquet" 0.5 "$SCORES/fk${K}_g12m5f_${split}.parquet"
    PYTHONPATH=work/fresh_1113/pylib python l4/hv_mix.py "$SCORES/fk${K}_g12m5f_${split}.parquet" \
        "$SCORES/fk${K}_s3_981_f_${split}.parquet" 0.4 "$SCORES/fk${K}_g13f40_${split}.parquet"
done
PYTHONPATH=work/fresh11_1124/src:work/fresh_1113/pylib python work/fresh12_1126/src/blend_hv.py \
    "$SCORES/fk${K}_g13f40_val.parquet" "$SCORES/fk${K}_g13f40_test.parquet"
echo "FRESH_FT_DONE k $K"
