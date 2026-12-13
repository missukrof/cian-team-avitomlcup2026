import json
import sys

D = '${DRIVE_ROOT:-drive}/avito_s10_v2'
ARM, N = sys.argv[2], sys.argv[3]
TAG, SEED, X2 = ARM.split(':')
X2TXT = (
    'плюс вход X2 (41 признак будущих и прошлых показов товара, свой розыгрыш пула на каждый цикл)'
    if X2 == '1'
    else 'без X2'
)
cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s})


md(f"""# E12-пул: сеть {TAG} (сид {SEED}, {'с X2' if X2 == '1' else 'без X2'})
Новое поколение ядра стека: E11 «Домен» с нуля по рецепту s82 (вход домена, вес лосса порядка 1 − p, полные списки тестового домена, домешивание
тестового домена на стадии охлаждения, состаренная популярность, 30 000 отложенных лент; 5 циклов) **+ учитель-ансамбль new5** (пятёрка членов №96, флаги e8kd:
kd 0.5, mix, deep 0.5), {X2TXT}. **Одна сессия = одна сеть**; другие сети пула — в своих тетрадях (`e12_*.ipynb`), их можно запускать параллельно.
Перед обучением: проверка отложенных лент; учитель из кэша Drive и сверка стора с хабом построчно; тесты; смоук.
На Drive в `avito_s10_v2/`: `e12_kit.tar`, `competition/`, `s10_store.tar`, `slot_e11s82_results.tar`, `teacher_cache_new5/`.
GPU: **A100 / H100 / RTX PRO 6000** (≥ 40 ГБ), «Высокий объём RAM». Порядок: ячейки 1 → 2 → 3 → 4 → 5, затем 7 (держит сессию).
Всего ≈ 11–13 ч на RTX PRO 6000 (A100 — дольше), чекпойнт каждые 2000 шагов.""")
code("from google.colab import drive\ndrive.mount('${COLAB_ROOT:-.}/drive')")
code(f"""!ls -la {D}/e12_kit.tar {D}/s10_store.tar {D}/slot_e11s82_results.tar || echo 'НЕТ ФАЙЛА - проверьте входные файлы'
!ls {D}/teacher_cache_new5/*.npy | wc -l; ls {D}/slot_e12_{TAG}*.tar; ls -d {D}/competition {D}/competition.tar 2>/dev/null || echo 'НЕТ данных соревнования на Drive - проверьте входные файлы'""")
code(f"""!mkdir -p /content && rm -rf ${COLAB_ROOT:-.}/e12kit && tar -xf {D}/e12_kit.tar -C /content
!cd ${COLAB_ROOT:-.}/e12kit && sha256sum -c SHA256SUMS_kit --quiet && echo 'kit OK'
!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; free -g | head -2""")
code(f"""%%bash
# запуск в фоне: ячейка сразу завершается
export DRIVE_DIR={D} E12_ARM={ARM}
if pgrep -f "[c]olab_e12.sh" > /dev/null; then
  echo "УЖЕ ЗАПУЩЕНО - второй экземпляр не запускаю"
  exit 0
fi
cd /content
setsid nohup bash ${COLAB_ROOT:-.}/e12kit/colab_e12.sh > {D}/colab_{N}.nohup 2>&1 < /dev/null &
echo "запущено; первые ≈ 40–50 мин - PyTorch, распаковка стора, проверка отложенных лент, учитель и сверка стора, розыгрыши X2 (если есть), тесты, смоук" """)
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
    D={D}; R={D}/run_e12_{TAG}
    while true; do
      {{ date -u; tail -q -n 12 $R/e12_driver.log; for f in $(ls -t $R/train_*.log 2> /dev/null | head -2); do echo "--- $f"; grep -h "step \\|EVAL\\|FINAL\\|GUARD\\|X2 since\\|Error\\|error" $f | tail -5; done; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; }} > ${COLAB_ROOT:-.}/st_{N}.txt 2>&1
      cat ${COLAB_ROOT:-.}/st_{N}.txt > $D/status_{N}.txt
      sleep 300
    done' > /dev/null 2>&1 < /dev/null &
fi
echo "канал и статус запущены" """)
code(f"""# проверять сколько угодно раз
!tail -q -n 10 {D}/run_e12_{TAG}/e12_driver.log
!for f in $(ls -t {D}/run_e12_{TAG}/train_*.log 2>/dev/null | head -1); do echo "--- $f"; grep -h 'step \\|EVAL\\|FINAL\\|X2 since' $f | tail -4 | cut -c1-220; done""")
code("""# держит сессию активной; остановить - кнопкой «стоп», обучение не прервётся
import time, datetime
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print('жив', datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'), flush=True)
    time.sleep(600)""")
md(f"""Если сессия оборвалась: заново ячейки 1, 3, 4, 5, 7 — обучение продолжится с последнего чекпойнта (всё в `avito_s10_v2/run_e12_{TAG}`).
Готово, когда в журнале драйвера `E12 DONE`.
`STOP: hold-out differs from baseline` или `STOP: the Colab store / teacher differs from the hub reference` — обучение не запускается: проверьте входные файлы.""")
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
