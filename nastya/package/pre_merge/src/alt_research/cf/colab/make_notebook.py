import json
import sys

D = '${DRIVE_ROOT:-drive}/avito_s10_v2'
N = 'cf'
cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s})


md(f"""# CF:: поведенческие представления товаров как вход ранкера, обучение с нуля
Таблицы товаров из историй ВСЕХ пользователей по каузальным корпусам (строка train читает корпус, закончившийся до её дня):
направленная «событие → клик из ленты» (sampled softmax + logQ, отношения типа события), симметричная ко-вовлечённость (SGNS), точная ко-визитация.
Вектор товара = MLP(контент, категория) + свободная поправка частого товара, поэтому вектор есть и у холодных товаров.
Затем ранкер LN **с нуля** с этими входами; близнец без CF — уже обученный LN t1 (тот же сид 951 и рецепт).
GPU: **A100 80 / H100 / RTX PRO 6000**, «Высокий объём RAM». Таблицы ≈ 1–1.5 ч, каждый рукав ≈ 4–6 ч (A100). После обрыва сессии цепочка продолжается.
На Drive в `avito_s10_v2/`: `cf_colab_kit.tar`, `competition/` (с impressions: из них при первом запуске строятся id товаров истории, ≈ 20–40 мин), `s10_store.tar`.
Порядок: ячейки 1 → 2 → 3 → 4 → 5, затем 7 (держит сессию). Ячейку 6 можно запускать когда угодно.""")
code("from google.colab import drive\ndrive.mount(__import__('os').path.abspath('drive'))")
code(f"""!ls -la {D}/cf_colab_kit.tar {D}/s10_store.tar {D}/slot_{N}_results.tar {D}/cmd_{N}.sh || echo 'НЕТ ФАЙЛА - проверьте входные файлы'
!ls -d {D}/competition {D}/competition.tar 2>/dev/null || echo 'НЕТ данных соревнования на Drive - проверьте входные файлы'""")
code(f"""!mkdir -p /content && tar -xf {D}/cf_colab_kit.tar -C /content
!cd ${COLAB_ROOT:-.}/cfkit && sha256sum -c SHA256SUMS_kit --quiet && echo 'kit OK'
!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; free -g | head -2""")
code(f"""%%bash
# запуск в фоне: ОДНА простая команда с перенаправленными потоками - ячейка сразу завершается
# по умолчанию одна карта делает таблицы и оба рукава (cfx, затем cfo).
# две карты параллельно: на обеих export CF_SAVE_TABLES=1 (таблицы ~15-18 ГБ на Drive); на первой CF_ARMS="cfx", на второй CF_CARD=b CF_ARMS="cfo"
# export CF_SAVE_TABLES=1 CF_CARD=b CF_ARMS="cfo"
export DRIVE_DIR={D}
if pgrep -f "[c]olab_cf.sh" > /dev/null; then
  echo "УЖЕ ЗАПУЩЕНО - второй экземпляр не запускаю"
  exit 0
fi
cd /content
setsid nohup bash ${COLAB_ROOT:-.}/cfkit/colab_cf.sh > {D}/colab_{N}_${{CF_CARD:-a}}.nohup 2>&1 < /dev/null &
echo "запущено; первые минуты - PyTorch и распаковка хранилища (≈ 10–20 мин), затем тесты, таблицы, смоук и рукава" """)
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
    D={D}; R={D}/run_cf
    while true; do
      {{ date -u; tail -q -n 14 $R/cf_driver_*.log; for f in $(ls -t $R/train_*.log 2> /dev/null | head -2); do echo "--- $f"; grep -h "step \\|EVAL\\|FINAL\\|Error\\|error" $f | tail -4; done; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; }} > ${TMP_ROOT:-tmp}/st_{N}.txt 2>&1
      cat ${TMP_ROOT:-tmp}/st_{N}.txt > $D/status_{N}.txt
      sleep 300
    done' > /dev/null 2>&1 < /dev/null &
fi
echo "канал и статус запущены" """)
code(f"""# проверять сколько угодно раз
!tail -q -n 8 {D}/run_cf/cf_driver_*.log
!for f in $(ls -t {D}/run_cf/train_*.log 2>/dev/null | head -1); do echo "--- $f"; grep -h 'step \\|EVAL\\|FINAL' $f | tail -3 | cut -c1-200; done""")
code("""# держит сессию активной; остановить - кнопкой «стоп», обучение не прервётся
import time, datetime
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print('жив', datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'), flush=True)
    time.sleep(600)""")
md(f"""Если сессия оборвалась: заново ячейки 1, 3, 4, 5, 7 — цепочка продолжится (таблицы и чекпойнты лежат в `avito_s10_v2/run_cf`).
Готово, когда в журнале драйвера `CF ALL DONE`; результаты после каждого рукава копируются в `avito_s10_v2/slot_{N}_results.tar`.
Остановок по качеству в цепочке нет: вердикт выносит судья после обучения (честное чтение поверх alt10 и пара с близнецом t1).""")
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
