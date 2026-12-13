#!/usr/bin/env bash
set -euo pipefail
A=${WORK_ROOT:-.}; SRC=${TMP_ROOT:-tmp}/e10_colab/e10kit; O=$A/e8kd_colab; K=$O/e8kdkit; PY=${MAIN_DATA_ROOT:-.}/avito-ranker/.venv/bin/python
[ -s "$O/store_fingerprint.json" ] || { echo "no $O/store_fingerprint.json (fingerprint.py write on the hub)"; exit 2; }
rm -rf "$K"; mkdir -p "$K"
rsync -a --exclude __pycache__ --exclude .pytest_cache --exclude SHA256SUMS_kit "$SRC/" "$K/"
cp "$O/fingerprint.py" "$O/store_fingerprint.json" "$K/"
"$PY" -I - "$K" <<'PY'
import sys, pathlib
K = pathlib.Path(sys.argv[1])
def sub(path, old, new, count=1):
    t = path.read_text()
    assert t.count(old) == count, (str(path), old, t.count(old))
    path.write_text(t.replace(old, new))
r4 = K / "sf_2026-11-24/avito-ranker-v8/scripts/run_e4.sh"
E8KD = '''  e8kd) arch=e5      # E8 (= preset e10 without the complement contour) distilled from the ensemble teacher (I568 flags)
        flags=(--calibrated --crosspop --pop_age 2 4 6 8 10 --stats_drop 0.30 --cdrop 0.5 --time_context --numeric_encoding
               --d 256 --heads 8 --lmax 256 --layers 3 --decoder_layers 4 --jx_layers 6 --metrics 4 --metric_dim 32
               --nearest 0 --cross_relations --click_form vs_negatives --aux 5 --pos_dropout 1
               --cycles 5 --continuous_lr --warmup 1500 --ema 0.9996 --wd 0.05 --e5_deep 1.0 --e5_gate maturity
               --budget "${E10_BUDGET:-90000}" --score_budget 16000 --official_eval --bf16_seeded_eval --gate 0 --feature_mixer 8
               --refine_k 32 --refine_layers 2 --ens_heads 4 --ens_keep 0.75 --ens_member_loss 1.0 --hyper 16
               --group_tokens 96 --sibling --hier_slate --hyper_blocks 16 --cat_head --category_loss 0.5 --ndcg_loss 0.3
               --teacher "${KD_TEACHER:-new5}" --kd "${KD_W:-0.5}" --kd_mix --kd_deep "${KD_DEEP:-0.5}" --accum "${SF_ACCUM:-1}") ;;
'''
sub(r4, "  e10)  arch=e5\n", E8KD + "  e10)  arch=e5\n")
rs = K / "sf_2026-11-24/run_sf.sh"
sub(rs, "du0|du0c|duo_e7) ;; e9|e10) ;; *)", "du0|du0c|duo_e7) ;; e9|e10) ;; e8kd) need_teacher=1 ;; *)")
sub(rs, '  elif [ "$arm" = kdstu ]; then', '  elif [ "$arm" = kdstu ] || [ "$arm" = e8kd ]; then')
sub(rs, '  [ "$arm" != kdstu ] || grep -q "I568 modules: order weights',
        '  { [ "$arm" != kdstu ] && [ "$arm" != e8kd ]; } || grep -q "I568 modules: order weights')
sub(rs, '  [ "$arm" != e10 ] || grep -q "S9 modules (I530): sibling=True, group_tokens=96" "$s" || miss+=("E8 S9 modules")',
        '  { [ "$arm" != e10 ] && [ "$arm" != e8kd ]; } || grep -q "S9 modules (I530): sibling=True, group_tokens=96" "$s" || miss+=("E8 S9 modules")\n'
        '  [ "$arm" != e8kd ] || ! grep -q "E9 complement (I554): complement 1.0" "$s" || miss+=("NO complement contour (the E8 recipe)")')
cs = K / "colab_sf.sh"
sub(cs, 'if [ "$MODE" = teacher ] || [[ " $ARMS " == *" kdstu:"* ]]; then',
        'if [ "$MODE" = teacher ] || [[ " $ARMS " == *" kdstu:"* ]] || [[ " $ARMS " == *" e8kd:"* ]]; then')
sub(cs, '      say "teacher $TEACHER: building $st"\n',
        '      [ "$TEACHER" != new5 ] || { say "STOP: no $CACHE/$st.npy - teacher new5 comes only from the Drive cache (hub build), it is not rebuilt here"; exit 3; }\n'
        '      say "teacher $TEACHER: building $st"\n')
sub(cs, '  say "teacher $TEACHER: all 16 train stores ready (cache $CACHE)"\n',
        '  say "teacher $TEACHER: all 16 train stores ready (cache $CACHE)"\n'
        '  if [ "$TEACHER" = new5 ]; then      # the teacher was built on the hub store - use it only if this store is the same row by row\n'
        '    "$PY" "$KIT/fingerprint.py" check "$KIT/store_fingerprint.json" new5 > "$RUN/fingerprint.log" 2>&1 \\\n'
        '      || { say "STOP: the Colab store / teacher differs from the hub reference: $(head -4 "$RUN/fingerprint.log" | tr "\\n" " ")"; exit 3; }\n'
        '    say "$(tail -1 "$RUN/fingerprint.log")"\n'
        '  fi\n')
PY
chmod +x "$K/colab_sf.sh" "$K/sf_2026-11-24/run_sf.sh"
bash -n "$K/colab_sf.sh" && bash -n "$K/sf_2026-11-24/run_sf.sh" && bash -n "$K/sf_2026-11-24/avito-ranker-v8/scripts/run_e4.sh"
(cd "$K" && find . -type f ! -name SHA256SUMS_kit -print0 | sort -z | xargs -0 shasum -a 256 > SHA256SUMS_kit)
COPYFILE_DISABLE=1 tar --no-xattrs -cf "$O/e8kd_colab_kit.tar" -C "$O" e8kdkit 2>/dev/null || COPYFILE_DISABLE=1 tar -cf "$O/e8kd_colab_kit.tar" -C "$O" e8kdkit
echo "kit: $(du -h "$O/e8kd_colab_kit.tar" | cut -f1) $(shasum -a 256 "$O/e8kd_colab_kit.tar" | cut -c1-16)"

"$PY" -I - "$O" <<'PY'
import json, sys
out = sys.argv[1]
D = "${DRIVE_ROOT:-drive}/avito_s10_v2"
def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(True)}
def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}
arm, seed = "e8kd", 80
n = f"{arm}s{seed}"; run = f"{D}/run_sf_{arm}_{seed}"; tag = f"{arm}_s{seed}"
cells = [
    md(f"""# Ученик E8 от учителя-ансамбля , сид {seed}
Рецепт лучшей одиночной сети e8 (0.3986 на val) + цель «половина — клики, половина — оценки пятёрки моделей №96» (учитель new5, посчитан на хабе).
GPU: **A100 80 ГБ / H100 / RTX PRO 6000** (на 40 ГБ пойдёт с накоплением градиента, ≈ в 1.5 раза дольше), «Высокий объём RAM». Обучение ≈ 16–20 ч.
На Drive в `avito_s10_v2/`: `e8kd_colab_kit.tar`, `competition/`, `s10_store.tar`, `teacher_cache_new5/` (16 файлов .npy + 16 .json).
Порядок: ячейки 1 → 2 → 3 → 4 → 5, затем 7 (держит сессию). Ячейку 6 можно запускать когда угодно. Результат сохраняется через канал `{n}`."""),
    code("from google.colab import drive\ndrive.mount('${COLAB_ROOT:-.}/drive')"),
    code(f"""!ls -la {D}/e8kd_colab_kit.tar {D}/s10_store.tar {D}/slot_{n}_results.tar {D}/cmd_{n}.sh || echo 'НЕТ ФАЙЛА - проверьте входные файлы'
!echo "файлов учителя: $(ls {D}/teacher_cache_new5/*.npy 2>/dev/null | wc -l) npy, $(ls {D}/teacher_cache_new5/*.json 2>/dev/null | wc -l) json (нужно 16 и 16)\""""),
    code(f"""!mkdir -p /content && tar -xf {D}/e8kd_colab_kit.tar -C /content
!cd ${COLAB_ROOT:-.}/e8kdkit && sha256sum -c SHA256SUMS_kit --quiet && echo 'kit OK'
!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; free -g | head -2"""),
    code(f"""%%bash
export DRIVE_DIR={D} SF_ARMS="{arm}:{seed}" SF_SLOT=slot_{n}_results.tar KD_TEACHER=new5
if pgrep -f "[c]olab_sf.sh" > /dev/null; then
  echo "УЖЕ ЗАПУЩЕНО - второй экземпляр не запускаю"
  exit 0
fi
cd /content
setsid nohup bash ${COLAB_ROOT:-.}/e8kdkit/colab_sf.sh > {D}/colab_{n}.nohup 2>&1 < /dev/null &
echo "запущено; первые минуты - PyTorch и распаковка хранилища (≈ 10–20 мин), затем учитель из кэша, сверка отпечатков, тесты и смоук\""""),
    code(f"""%%bash
if [ -f ${COLAB_ROOT:-.}/cmdloop.pid ]; then
  kill "$(cat ${COLAB_ROOT:-.}/cmdloop.pid)" 2> /dev/null
fi
setsid nohup bash -c '
  D={D}; N={n}; last=""
  while true; do
    h=$(md5sum "$D/cmd_$N.sh" 2> /dev/null | cut -d" " -f1)
    if [ -n "$h" ] && [ "$h" != "$last" ]; then
      last=$h
      echo "=== $(date -u +%FT%TZ) run $h" > ${TMP_ROOT:-tmp}/out_$N.txt
      timeout 600 bash "$D/cmd_$N.sh" >> ${TMP_ROOT:-tmp}/out_$N.txt 2>&1 < /dev/null
      echo "=== exit $?" >> ${TMP_ROOT:-tmp}/out_$N.txt
      tail -c 60000 ${TMP_ROOT:-tmp}/out_$N.txt > "$D/out_$N.txt"
    fi
    sleep 20
  done' > /dev/null 2>&1 < /dev/null &
echo $! > ${COLAB_ROOT:-.}/cmdloop.pid
if ! pgrep -f "[s]tatus_{n}.txt" > /dev/null; then
  setsid nohup bash -c '
    D={D}; R={run}
    while true; do
      {{ date -u; tail -n 12 $R/colab_sf.log; tail -n 4 $R/sf_2026-11-24/logs/sf_driver.log; grep -h "step " $R/sf_2026-11-24/logs/train_{tag}.log | tail -1; grep -h "EMA\\|cycle" $R/sf_2026-11-24/logs/train_{tag}.log | tail -4; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; }} > ${TMP_ROOT:-tmp}/st_{n}.txt 2>&1
      cat ${TMP_ROOT:-tmp}/st_{n}.txt > $D/status_{n}.txt
      sleep 300
    done' > /dev/null 2>&1 < /dev/null &
fi
echo "канал и статус запущены\""""),
    code(f"""# проверять сколько угодно раз
!tail -6 {run}/colab_sf.log; tail -4 {run}/sf_2026-11-24/logs/sf_driver.log 2>/dev/null
!grep -h 'step ' {run}/sf_2026-11-24/logs/train_{tag}.log 2>/dev/null | tail -1 | cut -c1-220"""),
    code("""# держит сессию активной; остановить - кнопкой «стоп», обучение не прервётся
import time, datetime
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print('жив', datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'), flush=True)
    time.sleep(600)"""),
    md(f"""Если сессия оборвалась: заново ячейки 1, 3, 4, 5, 7 — обучение продолжится с последнего чекпойнта.
Готово, когда в журнале драйвера `SF ALL DONE`; результат копируется в `avito_s10_v2/slot_{n}_results.tar`."""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"machine_shape": "hm", "gpuType": "A100"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(f"{out}/{arm}_s{seed}_colab.ipynb", "w"), ensure_ascii=False, indent=1)
print("notebook", f"{out}/{arm}_s{seed}_colab.ipynb")
PY
