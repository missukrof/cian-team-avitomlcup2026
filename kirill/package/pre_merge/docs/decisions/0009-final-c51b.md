# 0009 — Лучший файл `c51b_warmC_p9_v33_a45_fut116`: слои `c46a` и `WarmC_p9_v33` от сырых данных

**Статус:** реализовано и проверено на Hub NVIDIA H100 80GB, 6 декабря 2026. Commit и push не выполнялись.

**Проблема.** После `c36_fk3_f5pure5w85_pp5sync_w1820` (public `0.40178092`, 298 стадий) текущим лучшим решением стал
ансамбль **`c51b_warmC_p9_v33_a45_fut116.parquet`** (public **`0.4042396924`**, `+24.6e-4` к `c36`, md5
`ae0f0a3d5fb80efa3ecf7a139624b22b`), построенный в два слоя поверх `c36`:
1. **`c46a_ensk3_pure_add06`** (public `0.40192137`, `+1.40e-4` к `c36`): пул из двух ортогональных дистиллированных
   ранкеров (`TabR-Conv V2` + `CADG V1`, 0% `val-FT`, инференс `K = 3`).
2. **`WarmC_p9_v33` (`Zero_p9`)**: пул из 9 полностью независимых моделей без дистилляции (0% старых учителей, 0% `ist`,
   0% `val-FT`): `3× TabR-Conv V3.3`, `3× UNet-DCN V3`, `3× PairGraph-2D V3.3` (Stage-1 на `3.05M` лент + Stage-2
   `days3` с `classic41`), соединённый с `c46a` выпуклой комбинацией `0.55 · z(c46a) + 0.45 · z(Zero_p9)` вне `116` лент
   с известным будущим и обязательным восстановлением точных оценок `c46a` внутри `116` лент (`13 081` строк).

Требовалось перенести весь конвейер в code-only репозиторий без зависимости от предсохранённых весов и кэшей, с
замкнутым графом стадий от официальных сырых данных и реальной проверкой на H100.

**Решение.**
- **Код и конфиги (`vendor/source_snapshot/fresh12/{c46a,zero_v3}/`, `configs/fresh12/{c46a,c51b_zero_v3}.json`):**
  - В `c46a/` перенесены чистые генераторы признаков и учителей (`build_fresh_k3_feats.py` на `polars`,
    `build_stat27_plight.py`, `build_c46a_teachers.py`), модели и тренеры (`nn7d_base.py`, `distill/`, `variants/`,
    `cadg_train.py`, `tabr_v2_train.py`, `predict_k3.py`).
  - В `zero_v3/` перенесены генераторы кэшей с нуля (`build_ab_counts.py`, `build_f5w_4d.py`, `build_classic41.py`,
    `build_regime_prandom.py`), три архитектуры (`zero_v3_model.py`, `unet_dcn_zero_model.py`, `pairgraph_zero_model.py`),
    Triton-ядра (`triton_zero_kernels.py`), C++ батчер (`fast_batch_ext.cpp`), автономный загрузчик (`zero_v3_data.py`),
    единый тренер Stage-1/Stage-2 (`train_zero_v3.py`) и инференс `K = 1` (`infer_k1_zero_v3.py`).
- **Сборка финала (`avito_repro.final`):**
  - Добавлены поля `cadg_predictions`, `zero_predictions` в `FinalLayout`, шаги `cadg_pool` (`z_clamped` с `eps = 1e-6`)
    и `convex_blend` (`preserve_future = true` + защита `constant_feeds == 0`), а также опциональный допуск `max_abs_tol`
    в `compare()` / CLI (для `c_noG_u49`, `c10`, `c36` сохраняется строгий `0.0` и точный `scores_md5`).
  - Добавлены манифесты `configs/final/c46a_ensk3_pure_add06.json`, `configs/final/c51b_warmC_p9_v33_a45_fut116.json`
    и примеры раскладок `layout.hub.{c46a,c51b}.example.json` с md5 всех входов.
- **Граф стадий (`avito_repro.stages`):**
  - Добавлены `fresh:multigap`, 7 стадий `c46a` (`fresh12:c46a_*`), 22 стадии `WarmC_p9_v33` (`fresh12:zero_*`: 4 кэша +
    9 Stage-1 + 9 Stage-2). Итог: **`c46a` — 306 стадий**, **`c51b_warmC_p9_v33_a45_fut116` — 328 стадий** (255 на GPU,
    73 на CPU), 0 висящих входов.

**Альтернативы.** Собирать `c51b_fut116` поверх готового файла `c46a.parquet` — разорвало бы замкнутую цепочку от
сырых данных и `c36`-компонентов. Ограничиться только сборкой готовых прогнозов без генераторов кэшей — не давало бы
воспроизводимости с нуля.

**Проверка на Hub NVIDIA H100 80GB (6 декабря 2026, изолированный каталог без готовых весов и кэшей):**
- `avito_repro.final build --reference ...` (без `--no-reference`, `POLARS_MAX_THREADS=4`):
  - `c36`: `submission_md5` и `scores_md5` совпали точно (`4de4868d…`, `max_abs_diff = 0.0`).
  - `c46a`: 26.7 с, `rows = 2 904 806`, ключи 1:1, `constant_feeds = 0`, `max_abs_diff = 4.768e-07` (`1 ulp` float32),
    `fut116_diff = 0.0`, `reference_within_tol = true`.
  - `c51b_warmC_p9_v33_a45_fut116`: 27.6 с, `rows = 2 904 806`, ключи 1:1, `constant_feeds = 0`,
    `max_abs_diff = 4.768e-07` (`1 ulp` float32), `fut116_diff = 0.0` (все `13 081` строк `116` лент), `reference_within_tol = true`.
- Генерация кэшей с нуля и сверка с боевыми кэшами пода:
  - `val/test ab_counts (A/B)`, `ist2_k3`, `covis2_k3`, `cf_k3`, `val/test stat27`: **`max_diff = 0.0000e+00`, `corr = 1.000000`**;
  - `build_f5w_4d` (50.9 с), полный `classic41` (`246.7M × 41`, 545.1 с), `regime_prandom` (`mean 0.1753 → 0.1360`, 696.7 с),
    `c46a` учителя (`teacher_plight_f5wt_f16` 345.1 с + 1D `teacher_div16_cal_f16` 8.5 с).
- Реальный H100 CUDA smoke с нуля (0 весов → обучение → `ema.pt` → перезагрузка → полный тест `2 904 806` строк):
  - `TabR-Conv V3.3` (`13.95M`): S1 `589 feeds/s` (23.8 GB VRAM) → S2 `783 feeds/s` (23.0 GB) → `infer_k1_zero_v3.py` reload `0.36327` + test;
  - `UNet-DCN V3` (`7.05M`): S1 `1035 feeds/s` (23.6 GB) → S2 `712 feeds/s` (20.9 GB) + test;
  - `PairGraph-2D V3.3 + Triton` (`13.32M`): S1 `438 feeds/s` (33.9 GB с JIT-прогревом) → S2 `1220 feeds/s` (33.0 GB) + test;
  - `CADG V1`: 10 шагов за 5 с (13.6 GB) → `predict_k3.py` reload + test (`K3_EVAL = 0.27827`);
  - `TabR-Conv V2`: 10 шагов за 7 с (15.8 GB) → `predict_k3.py` reload + test (`K3_EVAL = 0.27175`);
  - Сборка финального Parquet из свежеобученных 0-weight прогнозов: 34.5 с, `2 904 806` строк, `Int32/Int32/Float32`,
    `0 nulls`, `finite = True`, `constant_feeds = 0`, `fut116_std = 0.8946` (ненулевые).
- По фактическим замерам скорости на 1× H100 80GB: полный переобуч 11 новых моделей `c46a + WarmC_p9_v33` и всех их кэшей
  поверх `c36` занимает **~42–45 ч** (~35 мин кэши + ~5–6 ч `c46a` + ~36–39 ч `WarmC_p9_v33`).

**Пределы.** Многодневный полный переобуч всех 328 стадий с нуля в рамках верификации не запускался. Обучение на GPU
недетерминировано, поэтому полный прогон с нуля даст близкий скор на LB в пределах разброса сидов, но не побайтно тот же
Parquet. Сборка `c51b_fut116` и обучение новых слоёв выполняются в окружении Python 3.12 (`torch 2.11+cu126`, `triton 3.6`,
`numba`, `polars`, `lightgbm`).
