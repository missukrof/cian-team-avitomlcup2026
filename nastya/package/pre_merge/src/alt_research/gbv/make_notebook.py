import json, sys

D = '${DRIVE_ROOT:-drive}/avito_s10_v2'
cells = []
md = lambda s: cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s})
code = lambda s: cells.append(
    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s}
)
md("""# GBV (R95): другие модели на тех же входах, что у `gbdt_300k`
Шесть вариантов на одной табличной матрице (рандомизированные ленты train; X2_ext, CF18, Module A, Graph-SVD, популярность):
другие сиды (`x83`, `x84`), другая ранжирующая цель (`lam`), поточечный логлосс (`bin`), случайное подпространство (`sub`), listwise-MLP (`mlp`).
Среда: **High-RAM** (от 80 ГБ). GPU не обязателен (его использует только `mlp`). Время: подготовка ≈ 30–50 мин, затем ≈ 30–60 мин на вариант.
Порядок: ячейки 1 → 2 → 3 → 4 → 5, затем 7 (держит сессию). После обрыва: заново 1, 3, 4, 5, 7 — готовые варианты пропускаются.""")
code("from google.colab import drive\ndrive.mount('${COLAB_ROOT:-.}/drive')")
code(f"""!ls -lh {D}/recipes_0400/kits/v2_kit.tar.gz {D}/s10_store.tar {D}/colab_gbv/colab_gbv.sh {D}/colab_gbv/train_gbv.py {D}/recipes_0400/kits/r1_kit.tar {D}/slot_gbv_results.tar {D}/gbv_watch.txt || echo 'НЕТ ФАЙЛА - проверьте входные файлы'
!ls -d {D}/competition {D}/store_x2_cf {D}/store_modA_v2 || echo 'НЕТ ПАПКИ - проверьте входные файлы'
!free -g | head -2; df -h /content | tail -1; nproc; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'без GPU (допустимо)'""")
code(f"""!mkdir -p /content && rm -rf ${COLAB_ROOT:-.}/v2_kit && tar -xzf {D}/recipes_0400/kits/v2_kit.tar.gz -C /content
!mkdir -p ${COLAB_ROOT:-.}/v2_kit/gbv && cp {D}/colab_gbv/train_gbv.py {D}/colab_gbv/colab_gbv.sh ${COLAB_ROOT:-.}/v2_kit/gbv/ && touch ${COLAB_ROOT:-.}/v2_kit/gbv/__init__.py
!cp {D}/colab_gbv/module_d_graph_svd.py {D}/colab_gbv/train_gbdt_300k.py ${COLAB_ROOT:-.}/v2_kit/recipes_0400/v2_0406/
!rm -rf ${COLAB_ROOT:-.}/r1tmp && mkdir -p ${COLAB_ROOT:-.}/r1tmp && tar -xf {D}/recipes_0400/kits/r1_kit.tar -C ${COLAB_ROOT:-.}/r1tmp --wildcards '*train_dom.parquet' && cp $(find ${COLAB_ROOT:-.}/r1tmp -name train_dom.parquet | head -1) ${COLAB_ROOT:-.}/v2_kit/train_dom.parquet
!cd ${COLAB_ROOT:-.}/v2_kit && sha256sum -c {D}/colab_gbv/SHA256SUMS_gbv --quiet && echo 'GBV KIT OK'""")
code(f"""%%bash
export DRIVE_DIR={D}
if pgrep -f "[c]olab_gbv.sh" > /dev/null; then echo "УЖЕ ЗАПУЩЕНО - второй экземпляр не запускаю"; exit 0; fi
cd /content
setsid nohup bash ${COLAB_ROOT:-.}/v2_kit/gbv/colab_gbv.sh > ${COLAB_ROOT:-.}/colab_gbv.nohup 2>&1 < /dev/null &
sleep 3; echo "запущено"; tail -n 5 ${COLAB_ROOT:-.}/colab_gbv.nohup""")
code(f"""%%bash
# канал команд: cmd_gbv.sh -> gbv_out.txt (ход доступен через канал)
if [ -f ${COLAB_ROOT:-.}/cmdloop_gbv.pid ]; then kill "$(cat ${COLAB_ROOT:-.}/cmdloop_gbv.pid)" 2> /dev/null; fi
setsid nohup bash -c '
  D={D}; last=""
  while true; do
    h=$(md5sum "$D/cmd_gbv.sh" 2> /dev/null | cut -d" " -f1)
    if [ -n "$h" ] && [ "$h" != "$last" ] && [ -s "$D/cmd_gbv.sh" ]; then
      last=$h
      {{ echo "=== $(date -u +%FT%TZ) run $h"; timeout 900 bash "$D/cmd_gbv.sh"; echo "=== exit $?"; }} > ${COLAB_ROOT:-.}/gbv_out.tmp 2>&1 < /dev/null
      tail -c 60000 ${COLAB_ROOT:-.}/gbv_out.tmp > "$D/gbv_out.txt"
    fi
    sleep 20
  done' > /dev/null 2>&1 < /dev/null &
echo $! > ${COLAB_ROOT:-.}/cmdloop_gbv.pid
echo "канал запущен" """)
code('!tail -n 25 ${COLAB_ROOT:-.}/v2work/driver_gbv.log 2>/dev/null || tail -n 25 ${COLAB_ROOT:-.}/colab_gbv.nohup')
code("""# держит сессию активной; остановить - кнопкой «стоп», обучение не прервётся
import time, datetime
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    print('жив', datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC'), flush=True)
    time.sleep(600)""")
md(
    'Готово, когда в журнале `GBV ALL DONE`. Результаты после каждого этапа попадают в `slot_gbv_results.tar` на Drive; проверка выполняется на ноутбуке.'
)
nb = {
    'cells': cells,
    'metadata': {
        'colab': {'provenance': [], 'machine_shape': 'hm'},
        'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
        'language_info': {'name': 'python'},
    },
    'nbformat': 4,
    'nbformat_minor': 0,
}
json.dump(nb, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
print('notebook ->', sys.argv[1], f'({len(cells)} cells)')
