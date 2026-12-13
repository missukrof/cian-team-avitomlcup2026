# Финальные отправки: `c51b_warmC_p9_v33_a45_fut116`, `c46a`, `c36`, `c10` и `c_noG_u49`

Лучший файл решения — **`c51b_warmC_p9_v33_a45_fut116`** (05.12.2026, public **0.4042396924**, md5
`ae0f0a3d5fb80efa3ecf7a139624b22b`, 2 904 806 строк). Он строится по цепочке
`c_noG_u49` (0.3989608974) → `c10_c1h7d0_b04` (0.39966382) → `c36_fk3_f5pure5w85_pp5sync_w1820` (0.40178092) →
`c46a_ensk3_pure_add06` (0.40192137) → **`c51b_warmC_p9_v33_a45_fut116`** (0.4042396924). Все пять файлов собирает
`avito_repro.final` по своему манифесту в `configs/final/`, а полная цепочка от официальных сырых данных описана в
`avito_repro.stages` (`c51b_fut116` — **328 стадий**).

## `c51b_warmC_p9_v33_a45_fut116` и `c46a_ensk3_pure_add06`

Два новых слоя поверх `c36` не изменяют веса `c36`, поправку f5 и правило 116 лент с известным будущим (`13 081` строк):

1. **Слой `c46a_ensk3_pure_add06`** (`configs/final/c46a_ensk3_pure_add06.json`, public **0.40192137**, md5
   `fb7b3102d0baa8c1b3482a2c9fd5b674`):
   - Вне `116` лент с будущим: `c36 + 0.06 · z₁ₑ₋₆(0.5 · z₁ₑ₋₆(tabr_k3) + 0.5 · z₁ₑ₋₆(cadg_k3))`, где каждая модель берётся
     как `P[:, 0] + 0.25 · P[:, 1]`, а `z₁ₑ₋₆(x) = (x − mean) / max(std, 1e-6)` внутри ленты.
   - Внутри `116` лент с будущим: без изменений `0.3 · z(a6_new4d) + 0.7 · z(st)` (правило `c36`).
   - Состав пула `cadg_pool`: две ортогональные сети без `val-FT` (`TabR-Conv V2` и `CADG V1`), обученные с нуля
     дистилляцией от пары учителей `teacher_div16_cal_f16` + `teacher_plight_f5wt_f16` с инференсом на `K = 3` признаках
     (`ist2_k3`, `covis2_k3`, `cf_k3`). Код и генераторы — `vendor/source_snapshot/fresh12/c46a/`, рецепт — `configs/fresh12/c46a.json`.

2. **Слой `WarmC_p9_v33` и финал `c51b_warmC_p9_v33_a45_fut116`** (`configs/final/c51b_warmC_p9_v33_a45_fut116.json`,
   public **0.4042396924**, md5 `ae0f0a3d5fb80efa3ecf7a139624b22b`):
   - **Пул `Zero_p9` (`WarmC_p9_v33`):** равное усреднение 9 полностью независимых моделей без дистилляции (0% старых учителей,
     0% `ist`, 0% `val-FT`), 3 архитектуры × 3 сида:
     - `3× TabR-Conv V3.3` (`zero_tabr_v33_s{3,4,5}_w1c`)
     - `3× UNet-DCN V3` (`zero_unet_v3_s{1,2,3}_w1c`)
     - `3× PairGraph-2D V3.3` (`zero_pairgraph_v33_s{2,3,4}_w1c`, Triton-ядра)
     Каждая модель обучается в 2 фазы: Stage-1 (4 эпохи на `3.05M` `train[:-100k]`, 4-головая Multi-Task супервизия с
     `ab_counts` A/B и `f5w` `old14d`) → Stage-2 warm-start (`days3`, 1.0 эп. на последних 3 днях `train` с `classic41` без
     `ist2c`) → строгий `K = 1` инференс на `test` с `f5w_4d`. Код и генераторы кэшей —
     `vendor/source_snapshot/fresh12/zero_v3/`, рецепты всех 9×2 запусков — `configs/fresh12/c51b_zero_v3.json`.
   - **Финальная формула (`convex_blend`):**
     - Вне `116` лент с будущим: `0.55 · z₁ₑ₋₆(c46a_f32) + 0.45 · z₁ₑ₋₆((1/9) · Σ z₁ₑ₋₆(mᵢ))` → `float32`.
     - Внутри `116` лент с будущим (`13 081` строк): **обязательное восстановление точных оценок `c46a_f32`**
       (`preserve_future = true`; сборщик дополнительно гарантирует `constant_feeds == 0`).

```bash
# Сборка c51b_warmC_p9_v33_a45_fut116 из готовых прогнозов с проверкой md5 и сверкой с эталоном:
POLARS_MAX_THREADS=4 PYTHONPATH=src:work/fresh_1113/pylib work/fresh12_1126/ranker/env/bin/python \
    -m avito_repro.final build \
    --layout configs/final/layout.hub.c51b.example.json \
    --config configs/final/c51b_warmC_p9_v33_a45_fut116.json \
    --reference /path/to/c51b_warmC_p9_v33_a45_fut116.parquet \
    --out out_c51b
```

**Проверка 06.12.2026 на Hub NVIDIA H100 80GB** (изолированный каталог, 0 предсохранённых весов и кэшей `agy/cache`):

| Шаг | Результат |
|---|---|
| `avito_repro.final build` для `c51b_warmC_p9_v33_a45_fut116` (от сырых 55+18+2+9 прогнозов) | `rows = 2 904 806`, ключи 1:1, `Int32/Int32/Float32`, `nulls = 0`, `constant_feeds = 0`, `max_abs_diff = 4.768e-07` (`1 ulp` float32), `fut116_diff = 0.0` (`13 081` строк), 27.6 с |
| `avito_repro.final build` для `c46a_ensk3_pure_add06` | `rows = 2 904 806`, ключи 1:1, `constant_feeds = 0`, `max_abs_diff = 4.768e-07`, `fut116_diff = 0.0`, 26.7 с |
| `avito_repro.final build` для `c36` тем же кодом | `submission_md5` (`4de4868d…`) и `scores_md5` совпали побайтно, `max_abs_diff = 0.0` |
| Генерация кэшей с нуля (`f5w`, `feat_k3`, `ab_counts`, `classic41`, `stat27`, `regime_prandom`, учителя `c46a`) | `val/test ab_counts (A/B)`, `ist2_k3`, `covis2_k3`, `cf_k3`, `val/test stat27`: **`max_diff = 0.0`, `corr = 1.000000`** vs боевые кэши пода; полный `train_classic41_hv` `(246.7M, 41)` за 545.1 с |
| H100 CUDA smoke с нуля (0 весов → `ema.pt` → перезагрузка → полный тест 2.9M) для всех 5 новых архитектур | `TabR-Conv V3.3` (589/783 feeds/s, 23.8 GB), `UNet-DCN V3` (1035/712 feeds/s, 23.6 GB), `PairGraph-2D V3.3 + Triton` (1220 feeds/s, 33.9 GB), `CADG V1` (13.6 GB, `K3` reload), `TabR-Conv V2` (15.8 GB, `K3` reload) — все 5 PASS |
| Сборка финального Parquet из свежеобученных 0-weight прогнозов | `2 904 806` строк, ключи 1:1, `Int32/Int32/Float32`, `0 nulls`, `finite = True`, `constant_feeds = 0`, `fut116_std = 0.8946`, 34.5 с |

От официальных сырых данных до `c51b_warmC_p9_v33_a45_fut116` — **328 стадий** `avito_repro.stages` (`255` GPU, `73` CPU,
0 висящих входов): `298` стадий `c36` + `fresh:multigap` + `7` стадий `c46a` + `22` стадии `WarmC_p9_v33` (`4` кэша +
`9` Stage-1 + `9` Stage-2). Подробнее — [STAGES.md](STAGES.md) и [решение 0009](decisions/0009-final-c51b.md).

## `c36_fk3_f5pure5w85_pp5sync_w1820`

Файл `c36_fk3_f5pure5w85_pp5sync_w1820` (29.11.2026, public **0.40178092**, md5 `4de4868d9e900017a4b15666cb11e02a`,
2 904 806 строк) отличается от c10 тремя заменами вне 116 лент с известным будущим; в этих лентах, как у c10, `0.3·z(a6_new4d) + 0.7·z(st)`.

- **Якорь A** — `a6_new4d_g125` (`configs/mixes/a6_new4d_g125.json`): те же 94 линии и рецепт, что у `a6_new4d`, но обе
  части поправки утечки (модели leak3/4/5 и ext-lift) умножены на γ = 1.25 (ключ `gamma` в `correction`, `mix/corrections.py`).
  Прежний якорь `a6_new4d` остаётся для лент с будущим (`future_anchor_mix` манифеста, `future_anchor` раскладки).
- **Поправка f5** — среднее пяти моделей LightGBM `f5corr_pure_sc10*.txt` (сиды 10, 17, 27, 37, 47) с силой 0.85 вместо
  0.538. Gemini переобучил модель f5: в исходном `f5corr.py` группы LambdaRank шли не в порядке строк, и 85% gain уходило на
  постоянный в ленте `log M`. Новые модели обучены с верными группами и без `log M` и `z(st)`. Признаки — первые 19
  столбцов `build_super_feats` (динамика f5/f4 объявления по времени), f5, f4 и час по Москве. Код признаков и обучения —
  `vendor/source_snapshot/fresh12/agy/` (`train_f5corr_super.py`, `train_f5corr_pure.py`, `train_f5corr_pure5w.py`).
- **Пулы учеников `avito_ranker`** (`pools` манифеста): итог вне лент с будущим `z(смесь c10) + 0.18·z(g13) + 0.20·z(ppool)`.
  - `g13` — готовый пул `fk3_g13f40_test.parquet` (ученики `avito_ranker` на истории, пересчитанной с K = 3 снимками);
  - `ppool` — `z(Σ z(ученик))` по пяти ученикам `popularity_light`: `p_noenc_s951`, `p_noenc_s952`, `p4_noenc_s993`,
    `p4_noenc_s994`, `p5_noenc_s1001`. Их дообучили на val (ветка `n2cpv3s3`) на кэше `fresh_k3c3_sync`, где все
    `it_hist_*` и `seq_cv_*` посчитаны с K = 3. Кэш собирает `build_fresh_k3c3_sync.py`, дообучение — `run_sync_ft_l4.sh`.
    Прогнозы лежат в порядке строк `avito_ranker` и выравниваются по `(feed_id, item_id)`.
- **Сети** — те же три, что у c10, но сложены одной суммой: `β · sd · (z₁ + z₂ + z₃)` (одна запись `networks` с тремя
  головами). В c10 каждая сеть прибавляется отдельно, и последние биты оценок другие.

Исходная команда Gemini (`vendor/source_snapshot/fresh12/agy/build_subs.py`, слои из кэша `agy/cache`):
`POLARS_MAX_THREADS=4 python agy/build_subs.py c36_fk3_f5pure5w85_pp5sync_w1820 --use-int-ranks --g13-mode fk3
--f5corr-mode pure5w --f5-lam 0.85 --ppool-size 5 --ppool-mode sync --w-g13 0.18 --w-ppool 0.20`.

```bash
python -m avito_repro.mix --layout configs/layout.hub.mix.json build --mix configs/mixes/a6_new4d_g125.json --out out_anchor
POLARS_MAX_THREADS=4 PYTHONPATH=src:work/fresh_1113/pylib work/fresh12_1126/ranker/env/bin/python \
    -m avito_repro.final build --layout configs/final/layout.hub.c36.example.json \
    --config configs/final/c36_fk3_f5pure5w85_pp5sync_w1820.json --out out_c36
```

`build_super_feats` скомпилирована numba, поэтому c36 собирается в окружении `avito_ranker` (Python 3.12, numba 0.68.1), а polars
2.0.0 и lightgbm 4.7.0 берутся из `fresh_1113/pylib`. Новые ключи раскладки (`configs/final/layout.hub.c36.example.json`):
`future_anchor`, `f5corr_models` (каталог пяти моделей), `pool_scores` (каталог `fk3_g13f40_test.parquet`), `ranker_flat`
(строки test `avito_ranker`) и `ranker_predictions` (прогнозы учеников). Перед сборкой проверяются md5 всех входов: головы и сети,
оба якоря, пять моделей f5, оба пула, строки `avito_ranker`, файлы `fresh_data`, подмена `f2_eq46` и `sample_submission`.

**Проверка 30.11.2026 на хабе** (`fresh12_1126/repo_c36`):

| Шаг | Результат |
|---|---|
| `avito_repro.mix build` для `a6_new4d_g125` | целые ранги совпали с кэшем Gemini `test_int_ranks_g125` во всех 2 904 806 строках; `val_corr` 0.401386 (у `a6_new4d` 0.40109); md5 `7376c1f7…` |
| поправка f5 (`pure_correction`) | равна кэшу Gemini `test_f5corr_pure_5w.npy` точно |
| `avito_repro.final build` для c36, `POLARS_MAX_THREADS=4` | md5 файла `4de4868d…` = отправленный файл, md5 оценок `3cf0aab0167fabf735b1895e8741b66b`, разница оценок 0.0, ключи совпали, 46 с |

Сборка выше берёт готовые файлы с md5 из манифеста. Вся цепочка от сырых данных до c36 — 298 стадий
`avito_repro.stages` (раздел «От сырых данных → c36»): оба якоря, три сети, 18 учеников `avito_ranker` с учителями, дообучения на
val с K = 3, пулы и пять моделей f5. Она даёт близкий файл, но не тот же: обучение на GPU не повторяется бит в бит.

## `c10_c1h7d0_b04`

Файл складывается из лидера `c6_a6new4d` и трёх независимых сетей:

- **якорь A** — `a6_new4d` (`configs/mixes/a6_new4d.json`, сборка `avito_repro.mix`): 94 линии нейросетей Кирилла с весами
  1–12 (линии `ftval_*`, `hm_fut2full_*` и две линии `dist3`) и тот же рецепт поправок утечки, что у `u49_s42_h49w6`;
- **моя часть и поправка f5** — те же 94 записи голов и та же арифметика, что у `c_noG_u49` (раздел «Арифметика финала»);
  ленты с известным будущим получают `0.3·z(A) + 0.7·z(st)`;
- **три сети** `h811_full/final:ema`, `h702_match2:ema`, `d0_ctrl:ema` (`networks` в `configs/final/c10_c1h7d0_b04.json`)
  вне лент с будущим: `score += β · sd(A + z(st)) · z(z(z(head)))` с β = 0.04, `sd` — стандартное отклонение по ленте;
  у каждой сети своя запись `networks` с одной головой, сети прибавляются по очереди.
  Сеть берётся как голова: `P[:,0] + 0.25·P[:,1]`, z по ленте, затем z ещё дважды.

Исходный скрипт — `fresh11/src/build11.py` (на хабе `fresh11_1124/src/build11.py`), команда:
`POLARS_MAX_THREADS=6 python src/build11.py c10_c1h7d0_b04 h811_full/final:ema=0.04 h702_match2:ema=0.04 d0_ctrl:ema=0.04`.

```bash
python -m avito_repro.mix --layout configs/layout.hub.mix.json build --mix configs/mixes/a6_new4d.json --out out_anchor
POLARS_MAX_THREADS=6 python -m avito_repro.final build --layout configs/final/layout.hub.c10.example.json \
    --config configs/final/c10_c1h7d0_b04.json --out out_final --anchor out_anchor/a6_new4d.parquet
```

`configs/layout.hub.mix.json` — раскладка якоря на хабе (поля как в `configs/layout.hub.example.json`, `packed` указывает на
пересобранный `packed` пода); `configs/final/layout.hub.c10.example.json` — раскладка ветки fresh: каталоги прогонов
`fresh11_1124` … `fresh_1113` в порядке `build11.py`. Перед сборкой проверяются md5 всех файлов голов и трёх сетей, модели f5 и якоря.

**Проверка 26.11.2026 на хабе** (`fresh12_1126/repo_b6`):

| Шаг | Результат |
|---|---|
| `avito_repro.mix build` для `a6_new4d` | `val_base`, `val_corr` и `last_feeds_corr` совпали с эталоном, md5 `7da7d543f633d2ed731d9317df0e996d` = якорь Кирилла |
| `avito_repro.final build` для c10, `POLARS_MAX_THREADS=6` | md5 файла `6a0a92230fd00303a71d9844bcf97833` = отправленный файл, md5 оценок `287a41a2c292afe8eeb7c7ca120a0288`, максимальная разница оценок с отправленным файлом 0.0, ключи совпали |
| `avito_repro.final build` для `c_noG_u49` после правки | md5 оценок прежний `4266619c…`; md5 файла `b3e88419…` при `POLARS_MAX_THREADS=16` |

Расхождение по частям не потребовалось: файл совпал с первой сборки. Байты Parquet зависят от числа потоков polars:
c10 собирается при `POLARS_MAX_THREADS=6`, `c_noG_u49` — при 16 (при 1, 2, 4, 8 и без переменной md5 файла другие, оценки те же;
прежний код дал те же md5, то есть правка модуля ни на что не влияет).

От сырых данных c10 — 242 стадии (197 на карте): стадии якоря `a6_new4d` (с 30.11 есть паспорта линий `m45`, `m50` и
двух `dist3`, стадия `cf_vectors` для входа CF линии m50), ветка fresh `c_noG_u49` и обучение трёх сетей
`fresh:net:<голова>` после `fresh:causal` и `fresh:clean_mask` (раздел «От сырых данных»).

## `c_noG_u49`

Финал соревнования отправлен 19.11.2026: `c_noG_u49.parquet`, public **0.3989608974**, md5 `b3e88419c1ddd3107ee0f9198f4717c9`,
2 904 806 строк. Позже его превзошёл c10 (см. выше). Файл складывается из двух частей:

- **якорь A** — смесь `u49_s42_h49w6` (`configs/mixes/u49_s42_h49w6.json`, сборка `avito_repro.mix`): линии S42 и линия m49 с весом 6;
  отдельно она отправлялась как `sub_u49_s42_h49w6`, public 0.3937193336;
- **ветка fresh** — 52 нейросетевые головы (94 записи в списке, головы `full5_*` повторены 8 раз), подмена на лентах с известным
  будущим и поправка f5 (`configs/final/c_noG_u49.json`).

Повторить можно двумя путями.

| Путь | Что нужно | Результат | Проверено |
|---|---|---|---|
| Сборка из сохранённых прогнозов (`avito_repro.final`) | оценки голов, модель f5, файлы утечки, якорь | тот же файл байт в байт | да, на хабе 19.11 |
| От сырых данных (`avito_repro.stages`, 200 стадий) | данные соревнования, GPU, около недели карты | близкий файл: обучение на GPU не повторяется бит в бит | таблица и реконструкции проверены; полный прогон не запускался |

## Арифметика финала

Все операции идут внутри ленты; строки в порядке `test_v1_K`. `z(x)` = (x − среднее) / (стандартное отклонение по ленте + 1e-12).

1. **Моя часть.** `bt = z(z(Σ_r z(P_r[:,0] + 0.25·P_r[:,1])))` по списку голов в его порядке, повторы считаются.
   `P_r` — `test_pred_<tag>.npy` головы: столбец 0 — клик, столбец 1 — позиция.
2. **Ленты с известным будущим.** Таких строк 13 081 в 116 лентах (`leak/test_X[:,0] > 0`). На них `st = zml + 0.1·bt`,
   где `zml` — z-оценка по ленте прогноза LightGBM-модели утечки. Модель обучается на train-лентах с известным будущим.
   В исходной сборке это записано как `st_old + 0.1·(bt − bt_old)` через файлы старой сборки `f2_eq46`, и `bt_old` в разности
   сокращается. Значит, 30 голов `f2_eq46`, которых нет в финале, для повторения не нужны.
3. **Поправка f5.** `c = LightGBM(world_feats(item, ts, f5) + [f5, f4, log M, z(st), час])`. Модель
   `f5corr_model.txt` обучена на четырёх «мирах» train по оценкам сети `full_c`.
4. **Смесь.** `score = где(лента с будущим, 0.3·z(A) + 0.7·z(st), A + (z(st) + 0.5384615·c))`, где `A = z(якорь)` и
   множитель `WMIX/(1−WMIX) = 1` при `WMIX = 0.5`. Результат записывается в порядке `sample_submission`, float32, zstd.

Исходный скрипт — `vendor/source_snapshot/fresh/fresh5_1118/src/build5.py` (команда:
`ANCHOR=kirill:u49_s42_h49w6 WMIX=0.5 LAM=0.5384615 python src/build5.py c_noG_u49 src/c_t46z10_n6x8_runs.txt`).
`src/avito_repro/final/build.py` повторяет его по шагам, с тем же порядком операций.

## Сборка из сохранённых прогнозов

```bash
python -m avito_repro.mix --layout configs/layout.hub.example.json build --mix configs/mixes/u49_s42_h49w6.json --out out
python -m avito_repro.final build --layout configs/final/layout.hub.example.json \
    --config configs/final/c_noG_u49.json --out out_final --anchor out/u49_s42_h49w6.parquet
```

Пути к входам задают JSON-файлы раскладки (`configs/layout.hub.example.json` для якоря, `configs/final/layout.hub.example.json` для ветки fresh — пути пода). Перед сборкой проверяются md5 всех
52 файлов голов и модели f5 по манифесту. После сборки сравниваются md5 оценок и файла. Для точного md5 файла нужны те же
polars 2.0.0 (запись Parquet, `POLARS_MAX_THREADS=16`), lightgbm 4.7.0 и numpy 1.26.4. На поде они лежат в `fresh_1113/pylib`, на хабе их подключает
ключ `python_path` раскладки.

**Проверка 19.11.2026 на хабе** (`fresh5_1118/repo_check`):

| Шаг | Результат |
|---|---|
| `avito_repro.mix build` для `u49_s42_h49w6` | все сравнения с эталоном true, md5 `3a9e4866c2953d6ae681aa85859ded6f` = файл Кирилла |
| `avito_repro.final build`, подмена `frozen` | md5 файла `b3e88419c1ddd3107ee0f9198f4717c9` = отправленный финал, максимальная разница оценок 0.0, 15 с |
| модель утечки переобучена (`leak_model`), подмена `zml` | `zml` отличается от сохранённой не более чем на 1.8e-8; порядок внутри каждой ленты совпал на всех строках; 777 оценок различаются в float32 (≤ 1.2e-7) |

## От сырых данных

```bash
python -m avito_repro.stages setup --data /path/to/competition --work /path/to/work
pip install --target /path/to/work/fresh/fresh_1113/pylib -r requirements-fresh-pylib.txt
python -m avito_repro.stages list  --mix configs/final/c_noG_u49.json --work /path/to/work
python -m avito_repro.stages run   --mix configs/final/c_noG_u49.json --work /path/to/work --stage fresh:prep
```

`--mix` принимает и финальный манифест. Таблица — это стадии якоря (103, из них 84 на карте), затем 97 стадий ветки fresh
(74 на карте), затем `final:c_noG_u49`. Скрипты fresh копируются в `<work>/fresh/<каталог>/src` с путями рабочей папки и
запускаются из своего каталога (`python src/x.py`), как на поде. Новые обёртки в `src/avito_repro/stages/fresh.py`.

| Стадии | Где | Что делают |
|---|---|---|
| `fresh:prep` | CPU | сырые impressions → плоские массивы по split (`fresh_1113/src/prep.py`) |
| `fresh:hist_items`, `fresh:i2v_prep`, `fresh:itemstats`, `fresh:covis2_*`, `fresh:ist2`, `fresh:cf`, `fresh:cf_train`, `fresh:f5w`, `fresh:prev2*` | CPU | признаки базовых сетей: совместные просмотры, статистики объявлений, коллаборативные признаки, следующие показы f5, прошлые ленты |
| `fresh:ist2c`, `fresh:f5wt`, `fresh:hpop` | CPU | признаки голов fresh2–fresh5: причинные статистики, f5 в 122 тестоподобных мирах, популярность в истории |
| `fresh:feat_{val,test,tr400}`, `fresh:tr400_sel`, `fresh:leak_{train,val,test}` | карта, CPU | 98 признаков строки, выборка 400 000 train-лент, связи с будущими лентами |
| `fresh:train:<сеть>` | карта | 70 сетей по паспортам `configs/fresh/nets.json`: 21 базовая сеть и `full_c` с нуля; 44 дообучения базовых сетей (`cd` — с выключением холодных признаков, `ic` — с причинными статистиками, `ab`); `full_ist2c`, `full5_{a,b,c}` с нуля |
| `fresh:pred_train_full_c`, `fresh:f5corr_model`, `fresh:leak_model` | карта, CPU | оценки `full_c` на 400 000 train-лентах, модель f5, модель утечки и `zml` |
| `final:c_noG_u49` | CPU | `avito_repro.final build --override zml` |

Аргументы сетей взяты из словаря `args`, сохранённого в каждом чекпоинте (только отличия от значений тренера по умолчанию).
Тест сверяет их с 43 сохранёнными строками запуска (`camp_t.txt`, `camp_gcd.sh`, `camp_gic.sh`, `full5.jobs`): после разбора
парсером тренера аргументы совпали все. Для остальных 27 сетей (21 базовая, `full_c`, `full_ist2c`, четыре головы из
`mk_camp4.py`) строки запуска не сохранились, источник — только чекпоинт.

Две стадии запускают часть исходного скрипта (`stages/adapters.py`):
- `leak_model` — из `assemble_f2.py` только модель утечки и её z-оценка на test;
- `f5corr_model` — из `f5corr.py` только обучение и сохранение модели, без применения к старой отправке.

Время по исходным прогонам: 21 базовая сеть — 111 ч между созданием и последним чекпоинтом. Сюда входят паузы: `full_t`
шла 35 ч, `full_x` — 16 ч. Сети с нуля `full_ist2c` и `full5_*` — по 161 000 шагов, примерно столько же, сколько крупные
базовые. 44 дообучения — по 2 000–5 000 шагов. CPU-признаки — несколько часов, из них `cf_train` около 80 мин.

### c36

```bash
python -m avito_repro.stages setup --data /path/to/competition --work /path/to/work
pip install --target /path/to/work/fresh/fresh_1113/pylib -r requirements-fresh-pylib.txt
UV_PROJECT_ENVIRONMENT=/path/to/work/fresh12/ranker/env uv sync --frozen --project /path/to/work/fresh12/ranker/code
python -m avito_repro.stages list --mix configs/final/c36_fk3_f5pure5w85_pp5sync_w1820.json --work /path/to/work
```

Таблица c36 — 298 стадий, 234 на карте: стадии якорей `a6_new4d` (ленты с будущим) и `a6_new4d_g125` — общие прогоны и
две стадии `mix:`, ветка fresh, три сети c10 и 56 стадий `fresh12:*` — ученики `avito_ranker` и модели f5 Gemini. `setup` копирует
`vendor/source_snapshot/fresh12` в `<work>/fresh12` с путями рабочей папки. Стадии fresh12 идут из `<work>/fresh12/<каталог>`
python-ом окружения `avito_ranker` (ключ `python` стадии; окружение создаёт `uv sync` из `uv.lock` пакета), пулы g13 — python-ом
раннера с `fresh_1113/pylib`. Кто чей ученик, с каким рецептом и сидом — `configs/fresh12/c36.json`.

| Стадии | Где | Что делают |
|---|---|---|
| `fresh12:flatten`, `fresh12:features`, `fresh12:extras`, `fresh12:extras_merge` | CPU | данные `avito_ranker`: плоские массивы split, счётчики, совместные просмотры, контекст, показы, exploration (`--refit-proxy`), доп. признаки val/test |
| `fresh12:train:<ученик>` | карта | 18 обучений `04_train_member.py`: 4 учителя `t_noenc`, ученики поколений 1–4 и `p5_noenc_s1001`; путь `native` — через `l4/hv_resume.py` (чекпоинт раз в 10 мин), `host` — через `l4/hv_l4.py` |
| `fresh12:dump:<файл>` | карта | оценки train учеников для учителя (`05_build_teacher.py dump`), 6 файлов |
| `fresh12:teacher:<имя>` | CPU | учитель — среднее дампов (`05_build_teacher.py average`): `mean4`, `smean4`, `s2mean2`, `s3mean2`, `div16` |
| `fresh12:cache_k3`, `fresh12:cache_k3c3`, `fresh12:cache_sync` | CPU | история и совместные просмотры с K = 3 снимками, кэш `fresh_k3c3_sync` |
| `fresh12:ft_k3:<ученик>`, `fresh12:ft_sync:<ученик>` | карта | дообучение на val (ветка `n2cpv3s3`, `07_finetune.py`): 8 учеников пула g13 на кэше K = 3, 5 учеников `popularity_light` пула ppool на `fresh_k3c3_sync` |
| `fresh12:g13:<пул>` | CPU | пулы `spool5`, `s2pool2`, `s3_981` (`l4/hv_scores.py`) и смеси `g12m5f`, `g13f40` (`l4/hv_mix.py`) |
| `fresh12:f5corr_pure`, `fresh12:f5corr_pure5w` | CPU | пять моделей f5 (сиды 7, 17, 27, 37, 47) по оценкам `full_c` на 400 000 train-лентах |
| `final:c36_fk3_f5pure5w85_pp5sync_w1820` | CPU | `avito_repro.final build --override zml --anchor … --future-anchor …`, python `avito_ranker`, `POLARS_MAX_THREADS=4` |

Стадии f5 запускают скрипты Gemini без хвостов (`stages/adapters.py`): `f5corr_pure` — без сверки признаков с файлом
fresh4 и оценки внутри старой смеси, `f5corr_pure5w` — без оценки val и test, которой нужны кэши сборки Gemini.

**Проверка 30.11–1.12.2026 на хабе** — шаги на CPU в чистой папке против файлов пода (только чтение). Обучение на карте не
запускалось: на него нет ставки.

| Шаг | Результат |
|---|---|
| `flatten` (`avito_ranker`) | 57 файлов байт в байт |
| признаки val/test `avito_ranker` (`counts`, `covisitation`, `context`, `exposure`) | 58 файлов байт в байт |
| признаки train `avito_ranker` (те же четыре группы) | 29 файлов байт в байт, 61 мин |
| `exploration` (`avito_ranker`) с сохранённым прокси позиции (`04b_posproxy.txt`) | вероятности показа train байт в байт, 38 мин |
| `exploration --refit-proxy` (`avito_ranker`) (как в стадии `fresh12:features`) | прокси обучен заново (400 деревьев, файл другой), `train_prandom.npz` байт в байт (md5 `58568e43…`), 67 мин |
| `extras` (`avito_ranker`) | 42 из 62 файлов байт в байт, 20 отличаются не более чем на 2.4e-6 (numba `fastmath` на другом процессоре) |
| учителя из сохранённых дампов | 5 файлов байт в байт |
| `hist_refresh` и `covis_refresh` с K = 3 | 10 и 6 файлов байт в байт |
| кэш `fresh_k3c3_sync` | 36 файлов байт в байт |
| пулы g13 из сохранённых прогнозов | `spool5`, `s2pool2`, `s3_981` (val и test) байт в байт; смеси `g12m5f`, `g13f40` — те же значения и порядок строк, отличаются только байты parquet |
| CPU-стадии якоря `a6_new4d_g125` от `pack` до `leak5` (17 стадий, сверка с файлами пода) | `k3_*`, `k3_past_*`, `future_features*`, `f5_buckets` — 16 файлов байт в байт; `cf_vectors` — `item_ids` байт в байт, `item_factors` другие (randomized SVD на другом BLAS, max 0.026); `leak3/4/5` — поправки отличаются в 4–28 строках из 2.9 млн не более чем на 6e-8 (запуск python-ом `avito_ranker`, numpy 2.5: в `/opt/conda` пода после перезапуска нет lightgbm); `pack`, `stats`, `stats_lag` не с чем сравнить — `packed` пода был в `/tmp` и стёрт перезапуском |
| CPU-стадии признаков ветки fresh через раннер, от `fresh:prep` по сырым данным до `fresh:leak_train` (22 стадии, 4 ч 15 мин) | 50 из 56 файлов байт в байт: плоские массивы трёх split, `hist_items`, `itemstats`, `i2v`, `covis2`, `hpop`, `ist2`, `ist2c`, `cf`, `cf_train`, `f5w`, `f5wt`, `tr400_sel`, `leak` всех split. Отличаются только `prev2`: val/test — 0.26% значений float32 до 2.4e-7, train (float16) — 2 700 из 3.45 млрд на 1 ulp, и выведенный из них `prev2t` (train 2 578, val 51, test 79 значений на 1 ulp). `ist2c` запущен вне раннера: `nn.py` импортирует torch, которого в `/opt/conda` пода больше нет |
| `fresh:causal`, `fresh:clean_mask` | скрипт `causal.py` тот же (md5); восстановленная маска равна сохранённой |
| пять моделей f5 переобучены скриптами Gemini (`train_f5corr_pure.py`, `train_f5corr_pure5w.py`) | сид 7: прогнозы val/test равны до 7.7e-10; среднее пяти: max 0.047, корреляция 0.99986 val / 0.99994 test. c36 с новыми моделями: max разница оценок 0.0185, ранг в ленте сменили 1.1% строк; val NDCG main 0.406695 против 0.406655, по лентам +0.000041 ± 0.000046 — шум |
| стадии `fresh12:f5corr_pure`, `fresh12:f5corr_pure5w` через раннер (адаптеры, python `avito_ranker`), затем c36 на этих моделях | 893 с и 3 869 с; файлы моделей свои (300 деревьев, md5 не тот), но c36 на них равен c36 на прямом переобучении выше до 2.4e-7, ни одна строка не сменила ранг |
| стадии `fresh12:teacher:*` и `fresh12:g13:*` через раннер (`avito_repro.stages run`, входы — дампы и прогнозы пода) | 5 учителей байт в байт; 5 пулов test те же значения |
| `avito_repro.final build` с якорями из командной строки (`--anchor`, `--future-anchor`; в раскладке нарочно чужой файл) | md5 файла `4de4868d…` = отправленный c36, оценки и строки совпали, 176 с |

## Что не повторяется точно

- **Обучение на GPU.** Пачки собирают несколько потоков, порядок зависит от времени. `colddrop` и `subsample` берут
  незафиксированный RNG. bf16/TF32 недетерминированы. `full_d`, `full_t`, `full_x` продолжались с `last.pt`, в том числе на
  другой карте. Ожидается та же точность в пределах шума: одна голова ±0.0005 NDCG, ансамбль — порядка 1e-4. Того же файла
  не будет.
- **Три шага без сохранённого кода** восстановлены в `avito_repro.stages.fresh_gaps` и проверены на хабе против файлов пода:
  - `tr400_sel` (сортированный `default_rng(0).choice(3151208, 400000)`) — совпал байт в байт;
  - `hist_items_u/cnt` (уникальные id истории всех split и их частоты) — совпали байт в байт;
  - `prev2t` (`float16(sign(x)·log1p|x|)` от `prev2`) — train совпал байт в байт; на val/test 51 и 100 значений из 60 млн
    отличаются на 1 ulp float16. Ни float64, ни torch-вариант точнее не дают. Признак читают только `full_x` и две её головы.
- **Модель f5** перезаписывалась тремя одинаковыми запусками 17.11 с одинаковыми числами на отложенном мире. Используется
  версия md5 `fa1dca45dbffe869b2b47c975129a0d3`. Её побитное повторение не проверялось.
- **Модель утечки** при переобучении дала `zml` с точностью 1.8e-8 (проверено).
- Точные командные строки CPU-стадий признаков (`covis2`, `cf_train`, `prev2_train`: число процессов, порядок split)
  восстановлены по логам. `covis2` и `cf_train` с ними повторились байт в байт.
- **`prev2`** при пересчёте 1.12 отличается в последних битах (val/test float32 до 2.4e-7, train float16 на 1 ulp), в том
  числе однопроцессный `prev2` на val/test, — дело в арифметике, а не в числе процессов. Признак читают `full_x` и две её
  головы.
- **Ученики `avito_ranker`** обучаются на карте так же недетерминированно. Путь `host` (`hv_l4.py`, для L4) и `native` дают разные
  числа; стадии повторяют путь каждого ученика из `configs/fresh12/c36.json`. Дамп `plight_a` на поде снят через
  `hv_l4.py` на L4, стадия снимает все дампы напрямую.
- **Модели f5 c36** обучаются LightGBM в 4–8 потоков без `deterministic`; способ построения гистограмм LightGBM выбирает
  по замеру времени. Переобучение даёт другие файлы моделей: сид 7 совпал по прогнозам до 7.7e-10, у сидов 17–47 расходятся
  отдельные деревья. На val это шум (+0.00004 ± 0.00005).
- **`extras`** (`avito_ranker`) считает numba с `fastmath`: на другом процессоре 20 из 62 файлов отличаются в последних знаках (≤ 2.4e-6).
- **`cf_vectors` якоря** — `randomized_svd` с `random_state=0`, но результат зависит от BLAS и числа потоков: векторы
  объявлений отличаются до 0.026. Их читают сети якоря на карте; влияние на итог не мерили.
