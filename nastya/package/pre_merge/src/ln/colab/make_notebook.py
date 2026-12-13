import json
import sys

D = '${DRIVE_ROOT:-drive}/avito_s10_v2'
N = 'ln'
cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s})


md(f"""# «Вторая семья» LN : своя маленькая сеть + дистилляция от своего пула
Независимая от стека семья моделей: содержание + структура ленты + один счётчик показов с честным возрастом, без статистик по товарам.
Цепочка: проверки → калибровка на 1/8 train (≈ 30–40 мин, правило R42-CAL) → три сети на кликах → учитель → два ученика → дообучение на val.
GPU: **A100 / H100 / RTX PRO 6000** (не меньше 40 ГБ), «Высокий объём RAM». Всего ≈ 1–1.5 суток одной карты; после обрыва сессии цепочка продолжается.
На Drive в `avito_s10_v2/`: `ln_colab_kit.tar`, `competition/` (или `competition.tar`), `s10_store.tar`.
Порядок: ячейки 1 → 2 → 3 → 4 → 5, затем 7 (держит сессию). Ячейку 6 можно запускать когда угодно. Результаты сохраняются через канал `{N}`.""")
code("from google.colab import drive\ndrive.mount('${COLAB_ROOT:-.}/drive')")
code(f"""!ls -la {D}/ln_colab_kit.tar {D}/s10_store.tar {D}/slot_{N}_results.tar {D}/cmd_{N}.sh || echo 'НЕТ ФАЙЛА - проверьте входные файлы'
!ls -d {D}/competition {D}/competition.tar 2>/dev/null || echo 'НЕТ данных соревнования на Drive - проверьте входные файлы'""")
code(f"""!mkdir -p /content && tar -xf {D}/ln_colab_kit.tar -C /content
!cd ${COLAB_ROOT:-.}/lnkit && sha256sum -c SHA256SUMS_kit --quiet && echo 'kit OK'
!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; free -g | head -2""")
code(f"""%%bash
# запуск в фоне: ОДНА простая команда с перенаправленными потоками - ячейка сразу завершается
# вторая карта: раскомментируйте строку ниже (и на первой карте задайте LN_MEMBERS="t1 t3 s1")
# export LN_CARD=b LN_MEMBERS="t2 s2"
export DRIVE_DIR={D}
if pgrep -f "[c]olab_ln.sh" > /dev/null; then
  echo "УЖЕ ЗАПУЩЕНО - второй экземпляр не запускаю"
  exit 0
fi
cd /content
setsid nohup bash ${COLAB_ROOT:-.}/lnkit/colab_ln.sh > {D}/colab_{N}_${{LN_CARD:-a}}.nohup 2>&1 < /dev/null &
echo "запущено; первые минуты - PyTorch и распаковка хранилища (≈ 10–20 мин), затем тесты, смоук и калибровка" """)
code(f"""%%bash
# канал команд (cmd_{N}.sh -> out_{N}.txt) и статус status_{N}.txt на Drive - состояние доступно через канал
if [ -f ${COLAB_ROOT:-.}/cmdloop.pid ]; then
  kill "$(cat ${COLAB_ROOT:-.}/cmdloop.pid)" 2> /dev/null
fi
setsid nohup bash -c '
  D={D}; N={N}; last=""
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
if ! pgrep -f "[s]tatus_{N}.txt" > /dev/null; then
  setsid nohup bash -c '
    D={D}; R={D}/run_ln
    while true; do
      {{ date -u; tail -q -n 14 $R/ln_driver_*.log; for f in $(ls -t $R/train_*.log 2> /dev/null | head -2); do echo "--- $f"; grep -h "step \\|EVAL\\|FINAL\\|Error\\|error" $f | tail -4; done; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; }} > ${TMP_ROOT:-tmp}/st_{N}.txt 2>&1
      cat ${TMP_ROOT:-tmp}/st_{N}.txt > $D/status_{N}.txt
      sleep 300
    done' > /dev/null 2>&1 < /dev/null &
fi
echo "канал и статус запущены" """)
code(f"""# проверять сколько угодно раз
!tail -q -n 8 {D}/run_ln/ln_driver_*.log
!for f in $(ls -t {D}/run_ln/train_*.log 2>/dev/null | head -1); do echo "--- $f"; grep -h 'step \\|EVAL\\|FINAL' $f | tail -3 | cut -c1-200; done""")
code("""# держит сессию активной; остановить - кнопкой «стоп», обучение не прервётся
import time, datetime
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print('жив', datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'), flush=True)
    time.sleep(600)""")
md(f"""Если сессия оборвалась: заново ячейки 1, 3, 4, 5, 7 — цепочка продолжится с последнего чекпойнта (всё лежит в `avito_s10_v2/run_ln`).
Готово, когда в журнале драйвера `LN ALL DONE`; результаты после каждого шага копируются в `avito_s10_v2/slot_{N}_results.tar`.
Остановка по правилу (`STOP by rule R42-CAL` или `R42-T`) — это штатный исход: значит, семья слишком слаба, карту можно освобождать.""")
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
