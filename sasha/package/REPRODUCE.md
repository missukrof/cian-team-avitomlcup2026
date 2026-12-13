# Руководство по воспроизведению (`./reproduce_solution.sh`)

Весь пайплайн управляется единым исполняемым скриптом `./reproduce_solution.sh` в корне пакета и использует только относительные пути от корня каталога (с возможностью переопределения через переменные окружения).

---

## 1. Окружение и требования

- **Python:** `3.10+` (`polars >= 1.0`, `pyarrow >= 15.0`, `numpy >= 1.26`, `scipy >= 1.11`, `torch >= 2.2`, см. `./requirements.txt`).
  - При необходимости можно явно передать интерпретатор через `PY=./.venv/bin/python ./reproduce_solution.sh ...`.
- **Ресурсы по режимам:**
  - `--mode verify-stack` (проверка MD5 всех 42 чекпоинтов и автономная пересборка всех семейственных ансамблей + финального `#3` сабмита из индивидуальных моделей): **только CPU**, `~8 ГБ` RAM, **`~20–60 секунд`**.
  - `--mode infer-weights` (живой инференс всех `42` `.pt` чекпоинтов через исходные классы моделей с `strict=True` и сверкой предсказаний на `val` и `test`): работает и на **GPU** (`~8 минут` на полные `val` + `test`), и на **CPU** (`--max-feeds 128` за `~5 минут` для полной проверки всех `42` моделей на детерминированных бакетах `val`/`test`).
  - `--mode prep-data`: `16+` ядер CPU, `128 ГБ` RAM, `1× GPU` для `pop_gpu.py` (`~45 минут`).
  - `--mode train-pre-merge` + `--mode train-post-merge`: `1× H100 80GB` (или `A100 80GB`), `~1.5–2.5 часа` на одну `3.15M`-ленточную модель (`3` эпохи в `bf16`/`fp16`).

---

## 2. Быстрая автономная верификация и пересборка финального решения (CPU)

```bash
./reproduce_solution.sh --mode verify-stack
```

Что делает этот режим (`./scripts/verify_and_rebuild_all.py`):
1. **Проверка чекпоинтов:** сверяет наличие и MD5 всех `42` `.pt` файлов в `./weights/{pre_merge,post_merge}/` против `./STACK_MANIFEST.json`.
2. **Пересборка `pre_merge` ансамблей с нуля из 36 индивидуальных моделей** (`./model_submissions/pre_merge/individual_models/`):
   - `F7e (7)` + `V2 (3)` + `V3_top3 (3)` → `sasha_F_CUR_{val,test}.parquet` (`max |diff| < 1e-6`)
   - `V7N3 (7)` → `y_GEMINI_V7N3_test.parquet`
   - `F7L1x3 (3)` → `y_GEMINI_F7L1x3_test.parquet`
   - `PE4 (4)`, `PE6 (6)`, `CUNET3 (3)`, `PARETO2 (2)` → `sasha_ALL9_3FAM`, `sasha_ALL11_3FAM`, `sasha_SOLO_NEURAL_ALL11` (`max |diff| < 1e-6`)
   - `PE5 (2)` → `sasha_PE5_2seed_{val,test}.parquet` (`max |diff| < 1e-6`)
3. **Пересборка `post_merge` кросс-опылённых ансамблей из 9 индивидуальных моделей `KFEAT59`** (`./model_submissions/post_merge/individual_models/`):
   - `s2501..s2505` → `sasha_KFEAT59_5x_{val,test}.parquet`
   - `s2501..s2509` → `sasha_KFEAT59_9x_{val,test}.parquet`
   - `top-6` (`s2501, s2503, s2505, s2506, s2507, s2508`) → `sasha_KFEAT59_top6_{val,test}.parquet`
   - `KP = z(z(kf5 + kf9 + kftop6) + PE4)` → `sasha_KP_block_{val,test}.parquet`
4. **Байт-точная сборка финальных сабмитов команды `cian`** в `./_repro_verified_out/` (с использованием упакованных пост-мержевых блоков команды из `./model_submissions/post_merge/team_external_blocks/`):
   - `SUB2A_m1a_3auth_KP06_Nf045_c51b045_exactleak.parquet` → проверяет `100.0000%` совпадение рангов и MD5 `ff748150fd2c83edc3c89e3e7f15c34c` (`0.40479915` Public LB).
   - `SUB3_NO_XT_LPM15_PE5_exactleak.parquet` → проверяет `100.0000%` совпадение рангов и MD5 `a67603734b7f2d2d12542b256f066ef5` (**`0.40487618` Public / `0.40359042` Private LB — #3 место!**).

---

## 3. Инференс всех 42 моделей напрямую из сохранённых `.pt` весов (`--mode infer-weights`)

Скрипт `./scripts/infer_from_weights.py` создаёт экземпляры всех `42` нейросетей по их `./{pre_merge,post_merge}/configs/*/args.json`, загружает чекпоинты с `load_state_dict(..., strict=True)` (`0` пропущенных/лишних ключей), прогоняет `forward` на `val` и `test` и сверяет корреляцию `z-feed` предсказаний с упакованными паркетами (`r >= 0.9999+`):

```bash
export CUP3_DATA=./data/cup3
export CUP3_POP=./data/pop14
export CUP3_X2=./data/x2_37
export CUP3_CF24=./data/cf24
export HPOP_DIR=./data/hpop
export KFEAT_DIR=./data/kfeat59

# Полная выгрузка всех val + test паркетов (на GPU ~8 мин):
./reproduce_solution.sh --mode infer-weights

# Быстрая проверка всех 42 весов и forward-проходов на CPU:
./reproduce_solution.sh --mode infer-weights --max-feeds 128
```

---

## 4. Полное воспроизведение обучения с нуля на GPU

> **Рекомендация по диску:** при обучении на GPU размещайте каталог `./data` на быстром локальном NVMe-накопителе (или укажите `DATA_ROOT=path/to/local_nvme/data`), так как даталоадер интенсивно использует `mmap`-чтение массивов `cup3`, `X2`, `CF24` и `KFEAT59`.

### Шаг 1. Подготовка признаков `cup3`, `pop6/14`, `X2(37)`, `CF18/24`
Положите исходные parquet-файлы соревнования в `./data/competition` (или передайте `RAW_DIR=...`) и запустите:
```bash
export RAW_DIR=./data/competition
export CUP3_DATA=./data/cup3
export CUP3_POP=./data/pop14
export CUP3_POP6=./data/pop6
./reproduce_solution.sh --mode prep-data
```

### Шаг 2. Обучение всех `pre_merge` моделей (До объединения)
```bash
export CUP3_DATA=./data/cup3
export CUP3_POP=./data/pop6
export CUP3_X2=./data/x2_37
export CUP3_CF24=./data/cf24
export CUP3_CF18=./data/cf18
./reproduce_solution.sh --mode train-pre-merge
```
*(Последовательно запускает `train_f7e_all7.sh`, `train_v2_d1113.sh`, `train_v3_pop6_cf24.sh`, `train_lever1_f7x3.sh`, `train_all11_3fam.sh` и `train_pe5_2seed.sh`. Для 7 моделей `V7N3` отдельный пайплайн `cup7` запускается через `./pre_merge/scripts/train_v7x2_night.sh` и `./pre_merge/src/train_v7/reinfer.py`).*

### Шаг 3. Обучение всех 9 `post_merge` кросс-опылённых моделей `KFEAT59` (После объединения)
Поместите в `./data/kfeat59` сгенерированные в пайплайне Кирилла массивы табличных кросс-признаков (`attach_kfeat` автоматически поддерживает как плоскую раскладку, так и подкаталоги `f5w/`, `covis2/`, `ist2c/`, `zero_p9_v33/`):
- `train_f5wt.npy`, `val_f5w_hmatch.npy`, `test_f5w_4d.npy`
- `train_covis2.npy`, `val_covis2.npy`, `test_covis2_k3.npy`
- `train_ist2c.npy`, `val_ist2c.npy`, `test_ist2c.npy`
- `train_ab_counts.npy`, `val_ab_counts_AB.npy`, `test_ab_counts_AB.npy`

И запустите обучение всех 9 моделей `s2501..s2509`:
```bash
export CUP3_DATA=./data/cup3
export CUP3_POP=./data/pop6
export CUP3_X2=./data/x2_37
export CUP3_CF24=./data/cf24
export KFEAT_DIR=./data/kfeat59
export HPOP_DIR=./data/hpop
./reproduce_solution.sh --mode train-post-merge
```
