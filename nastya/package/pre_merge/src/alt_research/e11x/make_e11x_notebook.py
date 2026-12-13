import json
import sys

D = '${DRIVE_ROOT:-drive}/avito_s10_v2'
N = 'e11x'
cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s})


md(f"""# E11: доучивание с признаками последующих показов
Доучивание E11 на позднем блоке train с дополнительным входом признаков последующих и прошлых показов товара (нулевая инициализация проекции входа).
Два рукава с общим планом батчей: `e11c0` (контроль без доп. входа) и `e11x` (с доп. входом).""")
code("from google.colab import drive\ndrive.mount(__import__('os').path.abspath('drive'))")
code(f"""!ls -la {D}/e11x_kit.tar {D}/s10_store.tar {D}/slot_e11s82_results.tar || echo 'НЕТ ФАЙЛА - проверьте входные файлы'
!ls {D}/slot_e11x_*.tar | wc -l; ls -d {D}/competition {D}/competition.tar 2>/dev/null || echo 'НЕТ данных соревнования на Drive - проверьте входные файлы'""")
code(f"""!mkdir -p /content && rm -rf ${COLAB_ROOT:-.}/e11xkit && tar -xf {D}/e11x_kit.tar -C /content
!cd ${COLAB_ROOT:-.}/e11xkit && sha256sum -c SHA256SUMS_kit --quiet && echo 'kit OK'
!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; free -g | head -2""")
code(f"""%%bash
# запуск в фоне: ячейка сразу завершается
export DRIVE_DIR={D}
if pgrep -f "[c]olab_e11x.sh" > /dev/null; then
  echo "УЖЕ ЗАПУЩЕНО - второй экземпляр не запускаю"
  exit 0
fi
cd /content
setsid nohup bash ${COLAB_ROOT:-.}/e11xkit/colab_e11x.sh > {D}/colab_{N}.nohup 2>&1 < /dev/null &
echo "запущено; первые ≈ 25–35 мин - PyTorch, распаковка стора, таблицы E11 и проверка отложенных лент, колонки X2, тесты, смоук" """)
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
    D={D}; R={D}/run_e11x
    while true; do
      {{ date -u; tail -q -n 12 $R/e11x_driver.log; for f in $(ls -t $R/train_*.log 2> /dev/null | head -2); do echo "--- $f"; grep -h "step \\|EVAL\\|FINAL\\|GUARD\\|X2 since\\|Error\\|error" $f | tail -5; done; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; }} > ${COLAB_ROOT:-.}/st_{N}.txt 2>&1
      cat ${COLAB_ROOT:-.}/st_{N}.txt > $D/status_{N}.txt
      sleep 300
    done' > /dev/null 2>&1 < /dev/null &
fi
echo "канал и статус запущены" """)
code(f"""# проверять сколько угодно раз
!tail -q -n 10 {D}/run_e11x/e11x_driver.log
!for f in $(ls -t {D}/run_e11x/train_*.log 2>/dev/null | head -1); do echo "--- $f"; grep -h 'step \\|EVAL\\|FINAL\\|X2 since' $f | tail -4 | cut -c1-220; done""")
code("""# держит сессию активной; остановить - кнопкой «стоп», обучение не прервётся
import time, datetime
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print('жив', datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'), flush=True)
    time.sleep(600)""")
md(f"""Если сессия оборвалась: заново ячейки 1, 3, 4, 5, 7 — доучивание продолжится с последнего чекпойнта (всё лежит в `avito_s10_v2/run_e11x`).
Готово, когда в журнале драйвера `E11X DONE`. Остановить после текущего рукава: создать файл `avito_s10_v2/run_e11x/STOP`.
Строка `STOP: hold-out differs from baseline` — доучивание не запускается (иначе сеть училась бы на лентах, отложенных ранее): проверьте входные файлы.""")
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
