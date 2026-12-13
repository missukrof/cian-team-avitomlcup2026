import json
import sys

D = '${DRIVE_ROOT:-drive}/avito_s10_v2'
N = 'div'
cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s})


md(f"""# Очередь «разнообразие ансамбля» семьи LN  — перенос с H100
Те же сети и флаги, что стояли в очереди H100: h1 → опорная вне фолда → ncl1, aug1, bst1, nh1, rec1, long1, lam1, wb1, n1, chr1 → sw1.
h0 уже обучен на H100 и лежит в `avito_s10_v2/run_div/h0`; там же `import/` (отпечаток сторов H100, оценки t1–t3, кэш статистик).
GPU: **A100 / H100 / RTX PRO 6000** или **L4** (на L4 данные train лежат в оперативной памяти, режим `--host-data` включается сам; нужен «Высокий объём RAM», ≥ 40 ГБ).
Чекпойнты на Drive; после обрыва сессии — те же ячейки, очередь продолжится. L4 заметно медленнее A100: первая строка журнала после смоука покажет скорость.
На Drive в `avito_s10_v2/`: `ln_div_kit.tar`, `competition/`, `s10_store.tar`, `run_div/`.
Порядок: ячейки 1 → 2 → 3 → 4 → 5, затем 7 (держит сессию). Ячейку 6 можно запускать когда угодно. Результаты сохраняются (слот `slot_{N}_results.tar`).
**Две карты:** в ячейке 4 на первой сессии раскомментируйте строку карты `a`, на второй — строку карты `b`.""")
code("from google.colab import drive\ndrive.mount('${COLAB_ROOT:-.}/drive')")
code(f"""!ls -la {D}/ln_div_kit.tar {D}/s10_store.tar {D}/slot_{N}_results.tar {D}/cmd_{N}.sh {D}/run_div/h0/train_scores.npy {D}/run_div/import/store_fp_h100.json || echo 'НЕТ ФАЙЛА - проверьте входные файлы'
!ls -d {D}/competition {D}/competition.tar 2>/dev/null || echo 'НЕТ данных соревнования на Drive - проверьте входные файлы'""")
code(f"""!mkdir -p /content && rm -rf ${COLAB_ROOT:-.}/divkit && tar -xf {D}/ln_div_kit.tar -C /content
!cd ${COLAB_ROOT:-.}/divkit && sha256sum -c SHA256SUMS_kit --quiet && echo 'kit OK'
!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; free -g | head -2""")
code(f"""%%bash
# запуск в фоне: ячейка сразу завершается
# одна карта A100/H100: ничего не меняйте (вся очередь по порядку)
# одна карта L4 - сначала дешёвые и самые нужные сети:
# export LN_CARD=l4 LN_MEMBERS="rec1 aug1 h1 ncl1 long1 nh1 bst1 lam1 wb1 n1 chr1 sw1"
# две карты (любые) - раскомментируйте ОДНУ строку на каждой сессии:
# export LN_CARD=a LN_MEMBERS="h1 ncl1 bst1 wb1 lam1 sw1"
# export LN_CARD=b LN_MEMBERS="rec1 aug1 long1 nh1 n1 chr1"
# три карты L4 - по одной строке на сессию:
# export LN_CARD=c1 LN_MEMBERS="rec1 aug1 long1 nh1"
# export LN_CARD=c2 LN_MEMBERS="h1 ncl1 bst1 wb1"
# export LN_CARD=c3 LN_MEMBERS="lam1 n1 chr1 sw1"
export DRIVE_DIR={D}
if pgrep -f "[c]olab_div.sh" > /dev/null; then
  echo "УЖЕ ЗАПУЩЕНО - второй экземпляр не запускаю"
  exit 0
fi
cd /content
setsid nohup bash ${COLAB_ROOT:-.}/divkit/colab_div.sh > {D}/colab_{N}_${{LN_CARD:-a}}.nohup 2>&1 < /dev/null &
echo "запущено; первые минуты - PyTorch, распаковка стора и сверка с H100 (≈ 15–25 мин), затем тесты и смоук" """)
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
    D={D}; R={D}/run_div
    while true; do
      {{ date -u; tail -q -n 12 $R/div_driver_*.log; for f in $(ls -t $R/train_*.log 2> /dev/null | head -2); do echo "--- $f"; grep -h "step \\|EVAL\\|FINAL\\|GUARD\\|Error\\|error" $f | tail -4; done; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; }} > ${COLAB_ROOT:-.}/st_{N}.txt 2>&1
      cat ${COLAB_ROOT:-.}/st_{N}.txt > $D/status_{N}.txt
      sleep 300
    done' > /dev/null 2>&1 < /dev/null &
fi
echo "канал и статус запущены" """)
code(f"""# проверять сколько угодно раз
!tail -q -n 8 {D}/run_div/div_driver_*.log
!for f in $(ls -t {D}/run_div/train_*.log 2>/dev/null | head -1); do echo "--- $f"; grep -h 'step \\|EVAL\\|FINAL' $f | tail -3 | cut -c1-200; done""")
code("""# держит сессию активной; остановить - кнопкой «стоп», обучение не прервётся
import time, datetime
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print('жив', datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'), flush=True)
    time.sleep(600)""")
md(f"""Если сессия оборвалась: заново ячейки 1, 3, 4, 5, 7 — очередь продолжится с последнего чекпойнта (всё лежит в `avito_s10_v2/run_div`).
Готово, когда в журнале драйвера `DIV QUEUE DONE`. Остановить карту после текущей сети: создать файл `avito_s10_v2/run_div/STOP`.
Строка `WARNING: the stores here differ from the H100 stores` — не ошибка: тогда h0 переобучается здесь (+≈ 2–3 ч), очередь идёт дальше.""")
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
