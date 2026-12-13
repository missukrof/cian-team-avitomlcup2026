#!/bin/bash
# Карточка 27: освежённые it_hist учеников на val — сборка кэша при K = 37, 10, 4, прогноз учеников только train,
# сравнение с обычным прогнозом. Рабочая папка — work/fresh12_1126/ranker.
cd work/fresh12_1126/ranker || exit 1
MEMBERS="s_noenc_s951 s_noenc_s952 s_noenc_s953 s_noenc_s954 s_noenc_s955 t_noenc_s951 t_noenc_s952 t_noenc_s953
t_noenc_s954 s2_noenc_s971 s2_noenc_s972 s3_noenc_s981 s3_noenc_s982 s4_noenc_s991"
for K in ${DOSES:-37 10 4}; do
    root=artifacts/fresh_k$K
    env/bin/python ../src/hist_refresh.py build "$K"
    for member in $MEMBERS; do
        PYTHONPATH=$PWD/code AVITO_PATHS=$PWD/$root/paths.toml env/bin/python code/scripts/06_predict.py \
            --checkpoint "artifacts/runs/checkpoints/$member.pt" --member "$member" --splits val \
            --out-dir "$root/runs" > "../logs/hist_refresh_predict_k${K}_$member.log" 2>&1
    done
    env/bin/python ../src/hist_refresh.py compare "fresh_k$K" stored $MEMBERS
done
echo HIST_REFRESH_DONE
