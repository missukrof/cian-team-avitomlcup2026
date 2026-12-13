# AvitoTech ML Cup 2026 — Нейросетевой стек ранжирования (`cian`, **#3 Private LB**)

- **Команда:** `cian` (**Александр Красных**, **Кирилл Сергеев**, **Анастасия Кузнецова**)
- **Финальный результат:** **3-е место из 843 команд**
  - **Private LB:** **`0.4035904159`** (`SUB3_NO_XT_LPM15_PE5_exactleak.parquet`, MD5 `a67603734b7f2d2d12542b256f066ef5`)
  - **Public LB:** **`0.4048761768`** (Слот 2: `SUB2A_m1a_3auth_KP06_Nf045_c51b045_exactleak.parquet` — `0.4047991546`, MD5 `ff748150fd2c83edc3c89e3e7f15c34c`)

Этот каталог содержит **персональную часть решения Александра Красных** (код подготовки данных, архитектуры нейросетей, конфиги, индивидуальные `val`/`test` сабмиты всех **45 современных нейросетей** и базовых блоков в `model_submissions/`, все **`42 / 42` (`100%`) сохранённых `.pt` чекпоинтов современных моделей** в `weights/` и единый скрипт воспроизведения `./reproduce_solution.sh`), разделённую на два этапа:

1. **`pre_merge/` (До объединения)** — нейросетевой пайплайн Александра (`0.4034679` Public LB соло: `ALL9_3FAM_w420` и расширение `ALL11_3FAM_w490` + `PE5_2seed`) на признаках `cup3`, `pop6/pop14`, `X2(37)`, `CF18/CF24`.
2. **`post_merge/` (После объединения)** — кросс-опылённое семейство нейросетей **`PairEdge-V4-KFEAT59` (`9` моделей `s2501..s2509`, давших соло до `0.405051` на `val`)**, объединившее архитектуру `PairEdge-V4` с табличными признаками и идеями Кирилла и Насти, а также сборка финального подиумного стека `m1a -> SUB2A -> SUB3_NO_XT`.

---

## 1. Структура пакета

```text
avito_cup2026/
├── README.md                          # Архитектура, разделение До/После объединения, вклад идей Кирилла и Насти
├── WEIGHTS_AND_REPRODUCIBILITY.md     # Полная ревизия сохранённых и утерянных весов + воспроизводимость обучения
├── REPRODUCE.md                       # Пошаговая инструкция запуска ./reproduce_solution.sh
├── EXPERIMENTS.md                     # Хронология экспериментов, абляции и что НЕ сработало
├── STACK_MANIFEST.json                # Машиночитаемый манифест всех 45 моделей, весов, MD5 и формул блендов
├── requirements.txt                   # Зависимости Python
├── reproduce_solution.sh              # Единый скрипт воспроизведения и верификации стека
├── scripts/
│   └── verify_and_rebuild_all.py      # Движок сборки всех ансамблей из индивидуальных сабмитов + байт-точная сверка SUB3_NO_XT
├── pre_merge/                         # ЭТАП 1: ДО ОБЪЕДИНЕНИЯ (стек Александра -> 42% базы m1a + PE5_2seed)
│   ├── src/
│   │   ├── prep/                      # build_cup3.py, pop.py, pop_gpu.py, p72_x2_prep.py, align_cf*_cup3.py
│   │   ├── train/                     # cup3_v6k_cf.py, cup3_v6k_cf_v2.py, cup3_v6x_{pe,pe5,cunet,pareto,mssm*}.py
│   │   ├── train_v7/                  # nn_v7b.py, nnlib.py, mk_prand.py (7 трансформеров V7N3 + детектор random-лент)
│   │   ├── train_legacy_v6/           # Ноябрьский фундамент (cup3_v6*, x2pre/x2ft, settf_h21, lgb_x2train)
│   │   ├── stack/                     # build_x2_file_ext.py, leak_sub.py, leak_link_sub.py
│   │   └── eval/                      # audit_stack_f7e.py, eval_v2.py
│   ├── scripts/                       # train_f7e_all7.sh, train_v2_d1113.sh, train_v3_pop6_cf24.sh, train_lever1_f7x3.sh, train_all11_3fam.sh, train_pe5_2seed.sh
│   └── configs/                       # args.json, metrics.json, log.txt каждой pre-merge модели
├── post_merge/                        # ЭТАП 2: ПОСЛЕ ОБЪЕДИНЕНИЯ (кросс-опыление с Кириллом и Настей -> #3 Private LB)
│   ├── src/
│   │   ├── train/                     # cup3_v7_h100_legend_f5w.py (PairEdge-V4 + BiGRU + KFEAT59 + pbias + hpop + had)
│   │   └── stack/                     # build_podium_submissions.py (m1a -> SUB2A -> SUB3_NO_XT), build_m6_m3a85_nastya15.py
│   ├── scripts/                       # train_kfeat59_9models.sh, launch_h100_*.sh, export_handoff_1206.py
│   └── configs/                       # args.json, metrics.json, log.txt всех 9 моделей KFEAT59 (s2501..s2509)
├── model_submissions/                 # ВСЕ САБМИТЫ / ПРЕДСКАЗАНИЯ КАЖДОЙ МОДЕЛИ СТЕКА (Int32, Int32, Float32)
│   ├── pre_merge/
│   │   ├── individual_models/         # 36 моделей x (val + test) = 72 parquet-файла (F7e, V2, V3, F7L1, V7N3, PE6, CUNET3, PARETO2, PE5)
│   │   ├── legacy_foundation_blocks/  # Базовые блоки ноября (V6 U10/G6/K16/RS2/CB1, v2_08_groups, x2_20nets)
│   │   ├── family_blends/             # F_CUR, PE4, PE6, CUNET3, PARETO2, ALL9_3FAM, ALL11_3FAM, SOLO_NEURAL_ALL11, PE5_2seed
│   │   └── full_solo_submissions/     # sasha_FULL_ALL9_w420 (0.403468 LB) и sasha_FULL_ALL11_w490 (PRELEAK & FINAL)
│   └── post_merge/
│       ├── individual_models/         # 9 моделей KFEAT59 (s2501..s2509) x (val + test) = 18 parquet-файлов
│       ├── family_blends/             # sasha_KFEAT59_{5x,9x,top6} и sasha_KP_block (val + test)
│       ├── team_external_blocks/      # Входные блоки Кирилла и Насти после объединения для автономной пересборки SUB2A / SUB3_NO_XT
│       └── team_podium_submissions/   # m1a, SUB2A (0.404799 Public) и #3 SUB3_NO_XT (0.404876 Public / 0.403590 Private)
└── weights/                           # ВСЕ СОХРАНЁННЫЕ ЧЕКПОИНТЫ (.pt) И ПОЛНАЯ ИНВЕНТАРИЗАЦИЯ (42 / 42 = 100%)
    ├── WEIGHTS_INVENTORY.csv          # Таблица по всем моделям: статус весов, относительный путь, размер, MD5, скрипт и сид
    ├── pre_merge/                     # 33 .pt файла pre_merge моделей (F7e 7/7, V2 3/3, V3 3/3, V7N3 7/7, PE6 6/6, CUNET 3/3, PARETO 2/2, PE5 2/2)
    └── post_merge/                    # 9 .pt файлов post_merge моделей KFEAT59 (s2501..s2509: 9/9)
```

---

## 2. Этап 1: До объединения (`pre_merge/`)

До объединения стек строился как **zero-shot set-to-set ранжирование ленты кандидатов** поверх истории действий пользователя (до `hcap = 256` событий с типами, источниками, временем и `int8`-квантованными `128D` эмбеддингами товаров `emb_all.i8`).

### Признаки `pre_merge`
- **`cup3` бинарный формат (`build_cup3.py`)**: компактные массивы историй и кандидатов всех `3.15M` лент `train`, `16 572` лент `val` (`1 389 971` строк) и `28 595` лент `test` (`2 904 806` строк).
- **Каузальные кросс-ленточные счётчики (`pop14` / `pop6`, `pop_gpu.py`)**: онлайн-счётчики показов, кликов и появлений в историях без заглядывания в будущее (`pop6` исключает `8` колонок co-visitation, подверженных горизонтному сдвигу на позднем `test`).
- **Плотность будущих показов `X2(37)` (`p72_x2_prep.py`)**: 37 признаков распределения показов товара в окне с прореживанием `train` под плотность `test` и дропаутом `--x2_drop 0.35`.
- **Коллаборативная фильтрация + item-stats `CF18 / CF24` (`align_cf_istat_cup3.py`)**: `18` каузальных скоров item-to-history CF + `6` статистик товара (`--cf_drop 0.25`).

### Архитектурные семейства `pre_merge` (36 индивидуальных современных моделей)

| Семейство | Кол-во моделей | Скрипт обучения | Ключевая архитектурная идея | Роль в стеке |
|---|---:|---|---|---|
| **`F7e` + `V2` + `V3_top3` (`F_CUR`)** | `7 + 3 + 3 = 13` | `cup3_v6k_cf.py`, `cup3_v6k_cf_v2.py` | Cross-Decoder Set Transformer (`xdec`) с вниманием кандидатов к истории и друг к другу (`cbias=2`), `LSIM=4` проекций близости, dual listwise prod-order aux loss + masked history InfoNCE SSL | Ядро `F_CUR = z(12*F7e + 3*V2 + 4*V3)` (вес `14.0` в соло-стеке) |
| **`F7L1x3` (Lever-1)** | `3` | `cup3_v6k_cf_v2.py` | Дообучение `0.7` эпохи трёх `d=320` моделей `F7e` (`s213, s215, s216`) с маскированием prod-order aux loss на случайных лентах (`mk_prand.py`) | Добавка `+0.25 * z(F7L1x3)` |
| **`V7N3`** | `7` | `train_v7/nn_v7b.py` | Альтернативный `v8`-трансформер (`cup7`: `nW1, nW1x, nX1, nW4, nB2, nB3, nL11`) на отдельном пайплайне `istat + fxn + CF18` | Добавка `+2.0 * z(V7N3)` |
| **`PairEdge-V4` (`PE4` / `PE6`)** | `6` (`s1601..s1607`) | `cup3_v6x_pe.py` | Explicit pairwise candidate-candidate edge MLP (`[cos_raw, cos_proj, same_cat, diff_f]`) внутри self-attention всех `3.15M` лент (`cbias=3`) | `55%` блока `ALL11_3FAM` + якорь `PE4` в `KP` |
| **`ConvUNet-DCN` (`CUNET3`)** | `3` (`s1901, s1902, s1904`) | `cup3_v6x_cunet.py` | Гетерогенная не-трансформерная архитектура: 1D Multi-Scale Depthwise-Separable Conv U-Net по истории + Cross-Network DCN-v2 + Set-Context Gating | `27%` блока `ALL11_3FAM` |
| **`ParetoFlow` (`PARETO2`)** | `2` (`s2002, s2005`) | `cup3_v6x_pareto.py` | Dominance-aware ранкер: парная антисимметричная матрица доминирования Плиниуса-Брэдли-Терри по признакам и близостям к истории (`O(M^2)`) | `18%` блока `ALL11_3FAM` |
| **`PairEdge-V5` (`PE5_2seed`)** | `2` (`s1701, s1702`) | `cup3_v6x_pe5.py` | Расширение `PairEdge` с `PLR=8` периодическими числовыми эмбеддингами, `cbias=4`, `LSF=4`, `etsim=1` (10 типов событий истории), `ld=5` | Отдельный буст `+0.015 * z(PE5_2seed)` в финальном `#3` сабмите `SUB3_NO_XT` |

**Итоговая формула `pre_merge` соло-стека Александра (`sasha_FULL_ALL11_w490_PRELEAK_test.parquet`, MD5 `e2a1bc305df1f73cbba88a771e62757c`):**
```text
ALL11_3FAM = z(0.55 * z(PE6) + 0.27 * z(CUNET3) + 0.18 * z(PARETO2))
F_CUR      = z(12.0 * z(F7e) + 3.0 * z(V2) + 4.0 * z(V3_top3))

S_pre_merge = Base_CB1_Nov
            + 2.00 * z(V7N3)
            + 14.0 * F_CUR
            + 0.25 * z(F7L1x3)
            + 4.90 * ALL11_3FAM
```
*(Предыдущая версия с `4.20 * ALL9_3FAM` набрала **`0.4034679` Public LB** соло; `sasha_FULL_ALL11_w490_PRELEAK_test.parquet` вошёл с весом **`42%`** в базовый командный стек `m1a` и с весом **`36.7%`** в вероятностную смесь `LogProbMix`).*

---

## 3. Этап 2: После объединения (`post_merge/`) — Кросс-опыление с Кириллом и Настей

После объединения команд главный прорыв в нейросетевой ветке дало **скрещивание архитектуры `PairEdge-V4` Александра с табличными кросс-признаками Кирилла и идеями диверсификации/калибровки Насти**.

### Что именно переняли модели `post_merge` от Кириллa и Насти

| Источник идеи | Что перенято в `post_merge` нейросети (`PairEdge-V4-KFEAT59`, `s2501..s2509`) и финальный стек | Техническая реализация и эффект |
|---|---|---|
| **Кирилл** | **59 табличных кросс-признаков (`KFEAT59`, `--kfeat 59 --kfeat_mode full59`)**: `f5w` (22 скользящие forward-window статистики `f5`), `covis2` (8 направленных признаков ко-визитов), `ist2c` (6 внутрикатегорийных item-статистик), `ab_counts_AB` (23 каузальных счётчика показов/кликов и флагов холодного товара) | Отдельная входная башня `Linear(59, 2d) -> GELU -> Linear(2d, d)` с регуляризацией `--kfeat_drop 0.2` и `--colddrop 0.00..0.15`. Одиночная zero-shot нейросеть выросла с `~0.393–0.403` до **`0.405051` на `val` (`s2505`)**! |
| **Кирилл** | **Горизонтно-выровненная валидация `hmatch` (`val_f5w_hmatch.npy`)** | Использование `val_f5w_hmatch.npy` (выровненного под 4-дневный горизонт `test_f5w_4d.npy`) устранило переобучение `f5corr` на `val` и синхронизировало нейросети с GBDT-блоками `c46a_main` и `zero_p9_v33`. |
| **Кирилл** | **Точное сохранение `117` (`116 fut116 + 1`) leak-лент (`rule_future_feed_test`)** | Жёсткая заморозка рангов известных будущих кликов из `m1a` во всех финальных сабмитах `SUB2A` и `SUB3_NO_XT`. |
| **Обсуждение в команде (Настя + Кирилл + Саша)** | **Апгрейд внимания и представлений `PE-Pro` (`--pbias 1 --hpop 1 --had 1` + `--henc gru` + `sm+lam`)** | Квадратично-гейтированный cross-attention bias `[S_k, S_k^2, cat_eq, S_k*cat_eq] + gate(et,es,recency)*S`, эмбеддинг частоты товара в историях `hpop (0..19)`, Адамаровы произведения `user ⊙ cand`, плюс `BiGRU`-энкодер истории (`s2503, s2507`) и гибридный лосс `Softmax + LambdaRank` (`s2504`). |
| **Настя** | **Независимый стекер `final6` над 18 моделями (`N_final`) + вероятностный консенсус `LogProbMix (T=1.5)`** | Включение `N_final` (`r ≈ 0.970` к `m1a`) и замена чисто линейной суммы z-скоров (работающей как жёсткий `AND`-фильтр) на гибрид `90% Linear + 10% LogProbMix(T=1.5)` (`OR`-консенсус вероятностей `softmax(1.5*z)`), удвоивший прирост на холодных пользователях и обеспечивший выход на **3-е место Private LB (`0.4035904`)**. |

---

## 4. Формула финального подиумного решения `#3` (`SUB3_NO_XT_LPM15_PE5_exactleak.parquet`)

1. **Трёхопорная база `M1A_pre` (`m1a = 0.4045175` Public LB):**
   ```text
   M1A_pre = z( 0.28 * z(Kirill_c46a_main)
              + 0.30 * z(Kirill_zero_p9_v33)
              + 0.42 * z(Sasha_FULL_ALL11_w490_PRELEAK) )
   ```
   *(На `test` приводится к эквивалентной монотонной шкале `M1A_eqm` с сохранением порядка `m1a`).*

2. **Кросс-опылённый нейросетевой блок Александра `KP`:**
   ```text
   KFEAT59_5x   = z( mean_{s2501..s2505} z(model_i) )
   KFEAT59_9x   = z( mean_{s2501..s2509} z(model_i) )
   KFEAT59_top6 = z( mean_{s2501,s2503,s2505,s2506,s2507,s2508} z(model_i) )
   KP           = z( z(KFEAT59_5x + KFEAT59_9x + KFEAT59_top6) + z(Sasha_PE4) )
   ```

3. **Трёхавторский линейный апгрейд `SUB2A` (Слот 2 финала — `0.40479915` Public LB):**
   ```text
   S_SUB2A = M1A_eqm + 0.060 * KP + 0.045 * z(Nastya_final6) + 0.045 * z(Kirill_c51b)
   ```

4. **Финальный чемпионский сабмит команды `SUB3_NO_XT` (Слот 1 финала — `0.40487618` Public / `0.40359042` Private LB, #3 место):**
   ```text
   p_mix = 0.245 * softmax(1.5 * z(Kirill_c46a_main))
         + 0.262 * softmax(1.5 * z(Kirill_zero_p9_v33))
         + 0.367 * softmax(1.5 * z(Sasha_FULL_ALL11_w490_PRELEAK))
         + 0.052 * softmax(1.5 * KP)
         + 0.039 * softmax(1.5 * z(Nastya_final6))
         + 0.035 * softmax(1.5 * z(Kirill_c51b))

   LPM15 = z( log(max(p_mix, 1e-12)) )

   S_SUB3_NO_XT = 0.90 * (S_SUB2A + 0.015 * z(Sasha_PE5_2seed)) + 0.10 * LPM15
   ```
   - Ранги `1..M` конвертируются в `score = M + 1 - rank` (`Float32`), а на всех `117` leak-лентах (`13 255` строк: `116` лент `fut116` / `13 081` строк + `1` лента `m1a`) байт-в-байт сохраняются ранги `m1a`.

---

## 5. Быстрый запуск проверки на CPU

```bash
./reproduce_solution.sh --mode verify-stack
```
Скрипт проверит MD5 всех `42` упакованных `.pt` чекпоинтов (`33 pre_merge` + `9 post_merge`), пересоберёт все `pre_merge` и `post_merge` ансамбли из `45` индивидуальных сабмитов моделей в `./model_submissions/` и байт-в-байт воспроизведёт финальные подиумные сабмиты `SUB2A` и `SUB3_NO_XT`.
