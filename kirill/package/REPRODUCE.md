# Воспроизведение решения Кирилла (`./reproduce_solution.sh`)

Все пути внутри пакета — относительные от корня каталога.

---

## 1. Быстрая автономная проверка на CPU (`--mode verify-stack`, ~25–45 сек)

Не требует GPU и внешних маунтов (работает целиком на `./model_submissions/` и `./weights/`):

```bash
./reproduce_solution.sh --mode verify-stack
```

Что проверяется автоматически:
1. **MD5 всех физически сохранённых весов** по `./weights/WEIGHTS_INVENTORY.csv` (`weight_status == PRESENT`).
2. **Пересборка `zero_p9_v33` с нуля** из `9` индивидуальных паркетов (`3× TabR-Conv V3.3 + 3× UNet-DCN V3 + 3× PairGraph-2D V3.3`) и сверка `max |diff| <= 1e-5` с `zero_p9_v33_test.parquet`.
3. **Пересборка `ens_k3` и `c46a_ensk3_pure_add06.parquet`** (`c36_main + 0.06 · z(ens_k3)` + `fut116`) в `./_repro_verified_out/`.
4. **Пересборка финального соло-сабмита `c51b_warmC_p9_v33_a45_fut116.parquet`** (`0.4042396924` LB) и `0% val-FT` страховки `c51b_zs_fut116_test.parquet` в `./_repro_verified_out/` с проверкой:
   - `2 904 806` строк, `Int32/Int32/Float32`, `0` NaN/Inf, `0` константных лент;
   - `max |diff| <= 1e-5` по всему тесту и `fut116_diff <= 1e-6` на всех `13 081` строках `116` лент.
5. **Контрольные суммы `STACK_MANIFEST.json`** (включая пост-мердж блоки `m1a`, `m3a`, `prism_16d`, `cross4`, `cross_zero3`, `w2a_pool4`) и **замкнутый граф `328` стадий** от сырых данных (`255 GPU / 73 CPU`).

---

## 2. Полный граф стадий от официальных сырых данных (`328` стадий)

Просмотр полной таблицы стадий:

```bash
./reproduce_solution.sh --mode list-stages
```

Инициализация рабочей папки и запуск с нуля (подробно — в `docs/STAGES.md` и `docs/FINAL.md`):

```bash
./reproduce_solution.sh --mode prep-data --data /path/to/competition --work /path/to/work
./reproduce_solution.sh --mode train-pre-merge --work /path/to/work
```

Ориентировочное время полного переобучения на 1× NVIDIA H100 80GB:
- кэши и новые слои `c46a + WarmC_p9_v33` поверх `c36`: `~42–45 ч` (`35 мин` кэши + `5–6 ч` `c46a` + `36–39 ч` 9 моделей `Zero_p9`);
- базовые слои `c36` (якорь `a6_new4d_g125` + `fresh` + `avito_ranker` + `f5corr_pure5w`): ~неделя на 1 GPU.

---

## 3. Этап после объединения (`post_merge/`)

Показать точные команды экспорта `c51b` (`hmatch 10.42%`), `ab23`, `PRISM 16D` и сборки `M1A`/`M3A`:

```bash
./reproduce_solution.sh --mode train-post-merge
```

Финальные подиумные сабмиты команды (`SUB2A` и `#3 Private LB` `SUB3_NO_XT_LPM15_PE5_exactleak.parquet`) собираются из блоков Кирилла (`c46a_main`, `zero_p9_v33`, `c51b_fut116`), Саши (`ALL11`, `KP`, `PE5_2seed`) и Насти (`N_final`) автономным скриптом Саши `build_podium_submissions.py` (`../sasha/package/reproduce_solution.sh --mode verify-stack`).

---

## 4. Проверка code-only чистоты

```bash
./reproduce_solution.sh --mode check-code
```
