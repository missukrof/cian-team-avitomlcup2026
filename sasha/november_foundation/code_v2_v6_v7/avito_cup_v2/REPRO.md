# Avito ML Cup 2026 — решение v2 («с чистого листа»): как воспроизвести

Код — `src/` (копия на шаре: `$SASHA_STORE/avito_cup_v2/src/`). Интерпретаторы: gpu2 — `./envs/cup/bin/python`
(пакеты не менялись); kek — до 13.11 16:40 `$PY`, после пересоздания пода (новый адрес <pod-ip>,
пустой домашний том) — своё окружение `./cup2/venv` (см. раздел 0). H100 и cpu2 не использовались (адреса H100 не было, cpu2 не отвечал).

## 0. Восстановление рабочего места на kek после пересоздания пода

Под kek пересоздавался дважды (13.11 ≈ 16:40 и 14.11 ≈ 09:00; сейчас адрес <pod-ip>, он прописан в `bin/kek` и `bin/xfer_chunk.sh`).
Всё нужное лежит на шаре, восстановление — один скрипт, трогает только `./cup2` и `./tmp/cup2`:
```bash
mkdir -p ./cup2/logs && cp $SASHA_STORE/avito_cup_v2/bin/kek_restore.sh ./cup2/ && nohup bash ./cup2/kek_restore.sh > ./cup2/logs/restore.log 2>&1 &
```
Скрипт копирует `src/`, ставит окружение `./cup2/venv` (`./opt/conda/bin/python -m venv`, пакеты только через
`pip install --isolated --index-url <internal-pypi-index>`: numpy 2.2.6, polars 2.0.0, pyarrow, lightgbm 4.7.0),
собирает массивы val/test из кусков и сверяет с `data/MD5_whole.txt`, раскладывает метки типа лент (`data/extra/ftype/`),
копирует прогоны и последние файлы смеси со сверкой md5; в конце пишет `RESTORE_DONE` (14.11: ≈ 5 минут, расхождений 0).
Проверка после восстановления 14.11: `blend_groups.py` с параметрами `v2_08` (раздел 4) пересобрал файл с тем же md5 `e52e60c421e6a9f231ba07340a72f146`.
torch на kek не ставится: `blend.py`, `blend_groups.py` и `forecast.py` берут функции из `cupnp.py` (копия numpy-функций `cup.py`).
Тяжёлые процессы на kek — с потолком памяти: `ulimit -v 40000000` перед запуском python (предел пода 136 ГБ).
Массивы train для kek (нужны только бустингу и исследовательским скриптам) собираются так же из `data/train/*.part.*` и сверяются с `MD5_whole.txt`.

## 1. Сырые данные → компактные массивы (kek, ~3 мин)

```bash
mkdir -p ./tmp/cup2/data ./tmp/cup2/chunks
cd $AVITO_RAW
cat train/item_embeddings_fixed/data.memmap.part.?? val/item_embeddings/data.memmap test/item_embeddings/data.memmap > ./tmp/cup2/data/emb_all.i8
head -c 10439416832 ./tmp/cup2/data/emb_all.i8 | md5sum     # 518b205916780cf4c670fd41ca8554e0
cd ./cup2 && $PY build_data.py val test train
```

`build_data.py`: каждая часть (train/val/test) → `./tmp/cup2/data/<part>/*.npy`; ленты отсортированы по (timestamp, feed_id),
кандидаты и история — плоские массивы со смещениями `c_off`/`h_off`; индексы эмбеддингов переведены в общую таблицу
`emb_all.i8` (train, затем val, затем test; 88 785 603 × 128 int8). Копия массивов на шаре: `avito_cup_v2/data/<part>/<имя>.npy.part.NN`
(куски ≤ 1 ГБ, суммы кусков — `data/MD5.txt`, суммы целых файлов — `data/MD5_whole.txt`); сборка: `cat x.npy.part.* > x.npy`
(или `src/setup_h100.sh` — разворачивает всё в `./tmp/cup2/data` на машине с шарой).

## 2. Перенос на gpu2 (нет шары)

```bash
bin/xfer.sh 14 logs/xfer_list.txt        # kek → Mac → gpu2, 14 потоков по 64 МиБ, ~20 ГБ за 25 мин; затем md5 на обеих сторонах
```
Данные на gpu2: `./shm/cup2/data/` (в памяти, ~20 ГБ; без `c_item`, `h_item`, `c_pos`).

## 3. Модели

`src/cup.py` — один файл: загрузка, батчи, модели, обучение, оценка, предсказания. Запуск на gpu2: `bin/g2run <карта> <имя> <аргументы>`.
Точная командная строка каждого прогона — строка `ARGS` в `runs/<имя>/log.txt`.

Прогоны итоговой смеси (все: `--loss softmax --lr 5e-4 --warm 2000`, EMA 0,999, fp16, весь train):

| имя | аргументы (сверх общих) |
|---|---|
| `L1_dec256_sm` | `--epochs 3 --seed 1` (декодер d256, без обучаемой метрики) |
| `L2_dec384_h256` | `--epochs 2 --d 384 --hcap 256 --lr 3e-4 --seed 2 --budget 20000 --prof` |
| `R1_dec256_lm4` | `--epochs 3 --seed 11 --simbias --topk 8 --lmet 4` |
| `P3_dec256_lm2z` | `--epochs 3 --seed 12 --simbias --topk 8 --lmet 2 --simz` |
| `P2_joint256_lm2` | `--arch joint --cl 4 --epochs 3 --seed 13 --simbias --topk 8 --lmet 2` |
| `J2_joint256_lm4z` | `--arch joint --cl 4 --epochs 3 --seed 21 --simbias --topk 8 --lmet 4 --simz --budget 22000` |
| `J3_joint256_lm4cc_e4` | `--arch joint --cl 4 --epochs 4 --seed 23 --simbias --topk 8 --lmet 4 --lm_cc --budget 22000` |
| `J4_joint256_cl6_lm4` | `--arch joint --cl 6 --epochs 3 --seed 24 --simbias --topk 8 --lmet 4 --budget 20000` |
| `P2c_joint_cont` | `--stage ftw --ckpt runs/P2_joint256_lm2/pre.pt --arch joint --cl 4 --simbias --topk 8 --lmet 2 --ftw_w w_ones --ftw_frac 1.0 --ftw_epochs 1 --ftw_lr 2e-4 --seed 31` (ещё одна эпоха по всему train; `w_ones.npy` — единичные веса) |
| `J3c_joint_cont` | то же от `runs/J3_joint256_lm4cc_e4/pre.pt`: `--lmet 4 --lm_cc --budget 22000 --seed 33` |
| `J5_joint256_lm2_fw` | `--arch joint --cl 4 --epochs 3 --seed 25 --simbias --topk 8 --lmet 2 --fw w_shift05` (веса сдвига: `src/shift_weights.py`) |
| `gb3_lm` | kek: `feats2.py {val,test,train 0.85}` с матрицами метрики из R1 → `GB=./tmp/cup2/gb2 LEAVES=127 gbdt.py gb3_lm rank_xendcg 300 60` |

Что делает прогон (`--stage all`): обучение на train → `pre.pt` (веса EMA), `val_zs.npy` / `test_zs.npy` (предсказания без дообучения — они и идут в смесь);
затем контрольное дообучение на одном дне val с проверкой на другом (`val_oof.npy`, `test_ft.npy` — в смесь не идут, прироста нет).

### Вспомогательная задача «порядок прод-ранкера» (13.11, главный прирост дня)

В train у каждого кандидата есть `pos` — позиция, на которой его показал прод (в val/test её нет, ленты перемешаны). Ключ `--posaux W`:
вторая голова на выходе трансформера учится воспроизводить порядок показа (логистическая потеря по всем парам кандидатов ленты,
`aux_rank_loss`), потеря = softmax по кликам + W × вспомогательная. На предсказании вторая голова не используется.
Нужен `train/c_pos.npy` на машине обучения (на gpu2 перенесён `bin/xfer.sh 8 logs/xfer_pos.txt`, md5 `e1fd4905f274549e452e7a2871899031`).

| имя | аргументы (сверх общих `--arch joint --loss softmax --warm 2000 --simbias --topk 8 --lmet 4 --lm_cc`) | весь val |
|---|---|---|
| `M2_joint_lm4cc_e4_aux5` | `--cl 4 --lr 5e-4 --budget 22000 --epochs 4 --seed 23 --posaux 5` | 0,3913 |
| `M3_joint_lm4cc_e4_aux15` | то же, `--posaux 15` | 0,3913 |
| `J3x_aux15_cont2` | `--stage ftw --ckpt runs/J3_joint256_lm4cc_e4/pre.pt --ftw_w w_ones --ftw_frac 1.0 --ftw_epochs 2 --ftw_lr 3e-4 --seed 34 --posaux 15` (дообучение готовой модели — прироста нет) | 0,3865 |
| `K1…`, `K3…` (4 эпохи), `K2…` (6 эпох) | рецепт J3 с сидами 41, 43, 42, без вспомогательной задачи | 0,3844 / 0,3854 / 0,3861 |
| `N1_joint_cl6_aux15_e4` | `--cl 6 --lr 5e-4 --budget 18000 --epochs 4 --seed 52 --posaux 15` (6 слоёв — не лучше 4) | 0,3916 |
| `N2_joint_d384_aux15_e4` | `--cl 4 --d 384 --lr 3e-4 --budget 13000 --epochs 4 --seed 53 --posaux 15` (ширина 384 — не лучше 256) | 0,3912 |
| `N3_joint_lm4cc_aux15_e6_s51` | `--cl 4 --lr 5e-4 --budget 22000 --epochs 6 --seed 51 --posaux 15` (6 эпох: +0,001) | 0,3921 |
| `N4_joint_lm4cc_aux15_e6_s55` | то же, `--seed 55` | 0,3922 |

| `D1_dec256_lm4_aux15_e6` | декодер: `--arch dec --lr 5e-4 --epochs 6 --seed 71 --lmet 4 --posaux 15` (без `--lm_cc`, `--cl` по умолчанию) | 0,3898 |
| `N6_joint_lm4cc_aux30_e6_s58` | как N3, `--posaux 30 --seed 58` | 0,3916 |
| `N7_joint_lm4cc_aux15_e6_s59` | как N3, сид 59 | 0,3925 |
| `D2_dec256_lm4_aux15_e6_s72` | как D1, сид 72 | 0,3902 |
| `D4_dec256_lm4_aux15_e6_s74`, `D5_dec256_lm4_aux15_e6_s75` | как D1, сиды 74, 75 | 0,3900, 0,3906 |
| `D3_dec256_cl4_lm4cc_aux15_e6_s73` | D1 + `--lm_cc --cl 4 --seed 73` | 0,3903 |
| `D6_dec256_lm4_aux15_e6_s76` | как D1, сид 76 (смесь не поднял: 0,3937–0,3939) | 0,3904 |
| `C1_cset_lm4cc_aux15_e6_s81`, `C2_…_s82` | `--arch cset --loss softmax --lr 5e-4 --warm 2000 --epochs 6 --simbias --topk 8 --lmet 4 --lm_cc --cl 4 --eval_every 8000 --ft_lr 5e-5 --ft_epochs 1 --ft_bs 32 --posaux 15.0 --seed 81` (82) — только кандидаты, история через признаки близости (C2 остановлен на 4-й эпохе) | 0,3902 (C1) |
| `N10_joint_lm4cc_aux15_e6_s62`, `N11_joint_lm4cc_aux15_e6_s63`, `N12_joint_lm4cc_aux15_e6_s64` | как N3, сиды 62, 63, 64 (карты 3, 2, 0; старт 14.11 ≈ 14:25, 14:27 и 16:45, ≈ 5,5 ч) | |

**Два типа лент** (13.11, вечер). `src/ftype.py <прогон с --posaux> [val test train]` пишет `{part}/aux_sd.npy` — разброс скора второй головы
внутри ленты; < 0,08 — лента со случайным порядком показа (9,5 % train, 87 % val/test), ≥ 0,15 — выдача прода. Разметка сделана моделью
`t6_posaux15` (быстрый тест, `runs/` на gpu2), копия на шаре `data/extra/ftype/{train,val,test}_aux_sd.npy` (md5 в `MD5.txt` там же).
Ключи `cup.py` для проверок (прироста не дали): `--ftype in|h2|auxA` (признак типа на входе / отдельная голова кликов / вспомогательная задача
только на лентах прода), `--fw w_B3` (вес кликов), `--stage ftw --ftw_w w_isB` (дообучение на лентах второго типа), `--auxw top|nc`, `--auxends W`.
Разборы: `src/auxcheck.py`, `auxabl.py`, `auxtrunc.py`, `auxshift.py`, `explore12.py`–`explore21.py`.

Быстрые тесты (последние 25 % train, 1 эпоха, `--lmet 2 --lr 1e-3 --warm 1000 --no_ft`): вес 0 → 0,3727; 0,5 → 0,3743; 2 → 0,3756; 5 → 0,3767;
15 → 0,3792; 50 → 0,3781. Ключ `--posb` (аддитивное смещение по позиции в потере) — без эффекта.

## 4. Смесь и файл сабмита (kek)

```bash
bin/sync_runs.sh -w <имена прогонов>      # gpu2 → Mac ./runs → kek ./tmp/cup2/runs и шара, сверка md5
cd ./cup2 && ./cup2/venv/bin/python blend.py --runs <имена> --zs --caruana --out ./tmp/cup2/sub/<файл>.parquet [--val_out <val.parquet>]
```
`blend.py`: z-нормировка скоров внутри ленты, веса — жадный отбор с повторениями по NDCG на val (печатает также честную оценку
«веса по одному дню → проверка на другом»), запись в порядке `sample_submission.parquet` (join по feed_id, item_id с проверкой числа строк и пропусков),
рядом `<файл>.parquet.json` со списком прогонов, весами и md5.

Итог на 14.11 09:00 — смесь по группам без подбора весов (`src/blend_groups.py`: внутри группы среднее z-скоров, среднее снова
z-нормируется, группы складываются с заданными весами):
```bash
cd ./cup2 && ./cup2/venv/bin/python blend_groups.py --groups \
  N3_joint_lm4cc_aux15_e6_s51,N4_joint_lm4cc_aux15_e6_s55,N7_joint_lm4cc_aux15_e6_s59,N6_joint_lm4cc_aux30_e6_s58,N1_joint_cl6_aux15_e4,N2_joint_d384_aux15_e4,M3_joint_lm4cc_e4_aux15,M2_joint_lm4cc_e4_aux5 \
  D1_dec256_lm4_aux15_e6,D2_dec256_lm4_aux15_e6_s72 --gw 1 0.5 --out ./tmp/cup2/sub/v2_08_groups.parquet --val_out ./tmp/cup2/sub/v2_08_groups.val.parquet
```
→ `submissions/v2_08_groups.parquet`, md5 `e52e60c421e6a9f231ba07340a72f146`, весь val 0,3940 (val-скоры: md5 `a1fb8c5fa91be0475d62f4a7a25a828a`).

Итог на 14.11 13:10 — постобработка «следующая лента» поверх `v2_08` (`src/xfeed.py`; нужны `c_item`, `h_item`, `user_id`, `ts`, `c_off`, `h_off`
из `./tmp/cup2/data/{val,test}`; кандидаты, чей item_id есть в истории следующей ленты того же пользователя, ставятся наверх ленты):
```bash
cd ./cup2 && ./cup2/venv/bin/python xfeed.py --val_in ./tmp/cup2/sub/v2_08_groups.val.parquet --sub_in ./tmp/cup2/sub/v2_08_groups.parquet --out ./tmp/cup2/sub/v2_09_xf.parquet
```
→ `submissions/v2_09_xf.parquet`, md5 `1514269a71ba6629685803bb9fbccc6c`, весь val 0,3950, изменено 183 строки test (val-скоры: md5 `472eb0e5428435f9b2f8e4c84efe8bd9`).
Разбор: `src/explore23.py` (совпадения с историей более поздних лент, kek), `src/explore24.py` (новые события следующей ленты и близость к ним, gpu2), `src/explore25.py`, `explore25b.py`, `explore25c.py` (то же правило на train по разрыву, дню и типу ленты, gpu2), `src/explore26.py` (порог задержки, kek).
`src/explore27.py` (kek) — вариант «первая лента с обновлённой историей»: те же флаги. `src/explore28.py` (kek) — отдельный вес группы декодеров
для лент типа A и B: честно +0,0002…+0,0004.
Попытки 14.11, не давшие прироста: C1 третьей группой или в группе декодеров (0,3931–0,3938), D3–D5 во вторую группу (0,3935–0,3940 при весах 0,25–1,5), LightGBM третьей группой (−0,0005…−0,0015).

Итог на 13.11 22:40: `bin/final.sh v2_07_aux_blend N3_joint_lm4cc_aux15_e6_s51 N1_joint_cl6_aux15_e4 N2_joint_d384_aux15_e4` + тот же список, что у `v2_06` ниже
→ `submissions/v2_07_aux_blend.parquet`, md5 `27eac86b614ac641ce6147570d9e7a7e`, весь val 0,3938 (val-скоры: md5 `ab7333a5b9b56a895e4a4b7aadbbb120`).

Итог на 13.11 17:10: `bin/final.sh v2_06_aux_blend M3_joint_lm4cc_e4_aux15 M2_joint_lm4cc_e4_aux5 J3x_aux15_cont2 J3_joint256_lm4cc_e4 J3c_joint_cont K1_joint_lm4cc_e4_s41 K2_joint_lm4cc_e6_s42 K3_joint_lm4cc_e4_s43 P2c_joint_cont P2_joint256_lm2 J5_joint256_lm2_fw J2_joint256_lm4z R1_dec256_lm4 P3_dec256_lm2z L1_dec256_sm L2_dec384_h256 gb3_lm gb4_lmJ3`
→ `submissions/v2_06_aux_blend.parquet`, md5 `9b44854ba08dccfe83fb0c154f513198`, весь val 0,3923 (собрано на новом kek, numpy 2.2.6, polars 2.0.0).

Итог: `bin/final.sh v2_05_final_blend J3_joint256_lm4cc_e4 J3c_joint_cont P2c_joint_cont P2_joint256_lm2 J5_joint256_lm2_fw J2_joint256_lm4z R1_dec256_lm4 P3_dec256_lm2z L1_dec256_sm L2_dec384_h256 gb3_lm`
→ `submissions/v2_05_final_blend.parquet`, md5 `6306612fa4bed2104258416fc4b5a68a` (веса в `.json` рядом).

## 5. Раскладка артефактов

- Рабочий каталог: `src/`, `bin/`, `runs/` (предсказания, веса, логи), `submissions/`.
- Хранилище `$SASHA_STORE/avito_cup_v2/`: `data/` (массивы кусками), `runs/<имя>/` (предсказания, `pre.pt`, `MD5.txt`), `src/`, `submissions/`.

## 6. Проверенные и отброшенные ветки (скрипты сохранены)

- `build_covis.py`, `covis_feats.py`, `explore8.py` — совместные встречаемости товаров по историям других пользователей (без утечки: две половины пользователей).
- `shift_weights.py` + `--fw`, `--stage ftw` — поправка на сдвиг train → val/test (классификатор лент, веса важности, дообучение на тестоподобной части train).
- `--stage ft` (дообучение на val), `--stage pl` (самообучение с мягкими метками; не запускалось в итоговом виде).
- 13.11: `explore10.py` (усреднение сидов; CTR товара, частота показов, повторные показы), `explore11.py` (история показов пользователю),
  `gb_pos.py` (дистилляция порядка прода бустингом), ключ `--posb` (смещение по позиции в потере) — без прироста.
- архитектуры `din` (без внимания между кандидатами), `tower`, `deepset`, `cset`; потери `bce`, `pair`, `lambda`.
