import json
import sys

D = '${DRIVE_ROOT:-drive}/avito_s10_v2'
N = 'x2b'
cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s})


md(f"""# Рукава R65 рядом с пилотом X2 
Отдельная папка `run_x2b` и своя копия кода — идущий пилот (`run_x2`) эта тетрадь не трогает; её можно запускать во второй сессии Colab
одновременно с пилотом или после него. Рукава (все — продолжение готовой сети t1, сид 951):
- `d1` — 1 проход по лентам train со случайным показом (тестовый домен), `d0` — близнец: то же продолжение по всем лентам на ту же долю прохода (≈ 15 + 15 мин);
- `hr` — готовая t1, оценённая с восстановленными векторами истории val / test (без обучения, ≈ 6 мин);
- `xd` — как `xb` пилота, но пул X2 плотнее (множитель 1.5–4 вместо 0.6–1.6) (≈ 50 мин).
Проверка выполняется на сервере (близнецы: `hr` — `ctl1` пилота, `xd` — `xb0` / `xb` пилота). Всё возобновляется с чекпойнта.
На Drive в `avito_s10_v2/`: `ln_x2b_kit.tar`, `competition/`, `s10_store.tar`, `run_div/import/`, `run_x2/import/t1_final.pt`, `run_x2b/import/restore.tar`.
Порядок: ячейки 1 → 2 → 3 → 4 → 5, затем 7 (держит сессию). Ячейку 6 можно запускать когда угодно.
**Две сессии:** в ячейке 4 на одной раскомментируйте `X2B_CARD=a` (hr d1 d0), на другой — `X2B_CARD=b` (xd). Одна сессия: ничего не меняйте (≈ 1 ч).""")
code("from google.colab import drive\ndrive.mount('${COLAB_ROOT:-.}/drive')")
code(f"""!ls -la {D}/ln_x2b_kit.tar {D}/s10_store.tar {D}/run_div/import/store_fp_h100.json {D}/run_div/import/stats_expo_16.pt {D}/run_x2/import/t1_final.pt {D}/run_x2b/import/restore.tar || echo 'НЕТ ФАЙЛА - проверьте входные файлы'
!ls {D}/slot_x2b_*.tar | wc -l; ls -d {D}/competition {D}/competition.tar 2>/dev/null || echo 'НЕТ данных соревнования на Drive - проверьте входные файлы'""")
code(f"""!mkdir -p /content && rm -rf ${COLAB_ROOT:-.}/x2bkit && tar -xf {D}/ln_x2b_kit.tar -C /content
!cd ${COLAB_ROOT:-.}/x2bkit && sha256sum -c SHA256SUMS_kit --quiet && echo 'kit OK'
!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; free -g | head -2""")
code(f"""%%bash
# запуск в фоне: ячейка сразу завершается
# одна сессия: ничего не меняйте (все рукава по порядку)
# две сессии - раскомментируйте ОДНУ строку на каждой:
# export X2B_CARD=a
# export X2B_CARD=b
export DRIVE_DIR={D}
if pgrep -f "[c]olab_x2b.sh" > /dev/null; then
  echo "УЖЕ ЗАПУЩЕНО - второй экземпляр не запускаю"
  exit 0
fi
cd /content
setsid nohup bash ${COLAB_ROOT:-.}/x2bkit/colab_x2b.sh > {D}/colab_{N}_${{X2B_CARD:-one}}.nohup 2>&1 < /dev/null &
echo "запущено; первые минуты - PyTorch, распаковка стора и сверка с H100 (≈ 15–25 мин), затем тесты, сверка GPU с CPU и смоук" """)
code(f"""%%bash
# канал команд (cmd_{N}.sh -> out_{N}.txt) и статус status_{N}.txt на Drive - состояние доступно через канал
if [ -f ${COLAB_ROOT:-.}/cmdloop_{N}.pid ]; then
  kill "$(cat ${COLAB_ROOT:-.}/cmdloop_{N}.pid)" 2> /dev/null
fi
setsid nohup bash -c '
  D={D}; N={N}; last=""
  while true; do
    h=$(md5sum "$D/cmd_$N.sh" 2> /dev/null | cut -d" " -f1)
    if [ -n "$h" ] && [ "$h" != "$last" ]; then
      last=$h
      echo "=== $(date -u +%FT%TZ) run $h" > ${COLAB_ROOT:-.}/out_$N.txt
      timeout 600 bash "$D/cmd_$N.sh" >> ${COLAB_ROOT:-.}/out_$N.txt 2>&1 < /dev/null
      echo "=== exit $?" >> ${COLAB_ROOT:-.}/out_$N.txt
      tail -c 60000 ${COLAB_ROOT:-.}/out_$N.txt > "$D/out_$N.txt"
    fi
    sleep 20
  done' > /dev/null 2>&1 < /dev/null &
echo $! > ${COLAB_ROOT:-.}/cmdloop_{N}.pid
if ! pgrep -f "[s]tatus_{N}.txt" > /dev/null; then
  setsid nohup bash -c '
    D={D}; R={D}/run_x2b
    while true; do
      {{ date -u; tail -q -n 12 $R/x2b_driver_*.log; for f in $(ls -t $R/train_*.log 2> /dev/null | head -2); do echo "--- $f"; grep -h "step \\|EVAL\\|FINAL\\|GUARD\\|X2 since\\|Error\\|error" $f | tail -5; done; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; }} > ${COLAB_ROOT:-.}/st_{N}.txt 2>&1
      cat ${COLAB_ROOT:-.}/st_{N}.txt > $D/status_{N}.txt
      sleep 300
    done' > /dev/null 2>&1 < /dev/null &
fi
echo "канал и статус запущены" """)
code(f"""# проверять сколько угодно раз
!tail -q -n 10 {D}/run_x2b/x2b_driver_*.log
!for f in $(ls -t {D}/run_x2b/train_*.log 2>/dev/null | head -1); do echo "--- $f"; grep -h 'step \\|EVAL\\|FINAL\\|X2 since' $f | tail -4 | cut -c1-220; done""")
code("""# держит сессию активной; остановить - кнопкой «стоп», обучение не прервётся
import time, datetime
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print('жив', datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'), flush=True)
    time.sleep(600)""")
md(f"""Если сессия оборвалась: заново ячейки 1, 3, 4, 5, 7 — пилот продолжится с последнего чекпойнта (всё лежит в `avito_s10_v2/run_x2b`).
Готово, когда в журнале драйвера `X2B ARMS DONE`. Остановить карту после текущего рукава: создать файл `avito_s10_v2/run_x2b/STOP`.
Строка `STOP: the stores here differ from the H100 stores` — пилот не запускается: проверьте входные файлы (несовпадение хранилищ останавливает запуск).""")
nb = {
    'cells': cells,
    'metadata': {
        'accelerator': 'GPU',
        'colab': {'provenance': [], 'machine_shape': 'hm', 'gpuType': 'A100'},
        'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
        'language_info': {'name': 'python'},
    },
    'nbformat': 4,
    'nbformat_minor': 0,
}
json.dump(nb, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
print('notebook ->', sys.argv[1], f'({len(cells)} cells)')
