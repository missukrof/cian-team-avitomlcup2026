# Как читать код

Начните с `configs/ensemble_members.csv` (состав смеси) и `training.pipeline.graph()` (порядок получения её компонентов). Обучение отделено от архивной пересборки готовых прогнозов.

## Основной путь: исходные данные → новые веса → файл

```mermaid
flowchart TD
    RAW[Официальные raw данные] --> PACK[pack / stats / stats_lag]
    PACK --> HIST[17 исторических рецептов]
    HIST --> OLD[16 обычных адаптаций]
    HIST --> FUT[42 future-адаптации]
    PACK --> FEAT[Признаки последующих событий]
    FEAT --> FUT
    RAW --> TREE[Три временные поправки]
    RAW --> V11[V11: новое дерево + новая нейросеть]
    FUT --> RELOAD[Загрузка новых весов и точный повтор инференса]
    OLD --> RELOAD
    V11 --> RELOAD
    RELOAD --> MIX[Фиксированная смесь и integer ranks]
    TREE --> MIX
    MIX --> FILE[Новый Parquet]
```

## Файлы, которые стоит читать

| Файл | Ответственность | Начальная точка |
|---|---|---|
| `src/avito_repro/training/pipeline.py` | Строит граф, проверяет зависимости и запускает этапы | `graph`, `run` |
| `src/avito_repro/training/worker.py` | Проверка хоста и диспетчер одного этапа | `dispatch` |
| `src/avito_repro/training/source_adapters.py` | Проверенные CLI и вмешательства в frozen-код | `arguments`, `configured_source`, `future_adapter` |
| `src/avito_repro/training/inference.py` | Независимая загрузка новых весов | `weight_inference` |
| `src/avito_repro/training/bundle.py` | Неизменный код, рецепты и fingerprint | `freeze`, `verify` |
| `src/avito_repro/training/contracts.py` | Обязательные артефакты и сертификаты этапов | `validate_outputs`, `verify_certificate` |
| `src/avito_repro/training/lifecycle.py` | Блокировки хоста и отдельные попытки | `leases`, `new_attempt` |
| `src/avito_repro/training/precision.py` | Явные численные настройки обучения/inference | `apply`, `current` |
| `src/avito_repro/training/inputs.py` | Sample и формат итогового файла | `validate_sample`, `validate_submission` |
| `src/avito_repro/experiments.py` | Регистрация гипотез, результатов и выравнивание прогнозов | `create`, `record`, `check_alignment` |
| `src/avito_repro/training/runtime.py` | Изоляция путей, seeds, RNG, атомарные чекпоинты | `materialize`, `seed_all`, `install_checkpoint_provenance` |
| `src/avito_repro/training/upstream.py` | Обучает ветку V11 из исходных данных | `v11_tree`, `v11_neural`, `v11_combine` |
| `src/avito_repro/training/data_copy.py` | Восстанавливает отдельную копию данных с SHA256 и повторным чтением | `restore`, `copy_verified` |
| `src/avito_repro/training/resources.py` | Проверяет ограничения контейнера и запас CPU/ОЗУ без обучения | `inspect_budget` |
| `src/avito_repro/training/readiness.py` | Проверяет данные, среду, GPU и место без запуска этапов | `inspect` |
| `src/avito_repro/training/smoke.py` | Малый диагностический fit; отдельная явная команда | `train`, `infer`, `verify` |
| `src/avito_repro/stages/table.py` | Таблица стадий смеси от raw до файла, исходные команды | `build`, `check` |
| `src/avito_repro/stages/workdir.py` | Рабочая папка стадий: копия исходников, подстановка путей, рецепты V11 | `setup` |
| `src/avito_repro/stages/fresh.py` | Стадии ветки fresh финала: признаки, 70 сетей по паспортам, модели f5 и утечки | `build`, `net_stages` |
| `src/avito_repro/stages/fresh_gaps.py` | Четыре шага fresh без сохранённого кода, восстановлены и сверены | `hist_items`, `prev2t`, `tr400_sel`, `clean_mask` |
| `src/avito_repro/stages/fresh12.py` | Стадии `c36` (`avito_ranker`, пулы, f5), `c46a` (`stat27`, учителя, `feat_k3`, `CADG V1`, `TabR-Conv V2`) и `WarmC_p9_v33` (4 кэша + 9×2 Stage-1/Stage-2) | `build`, `c46a_stages`, `zero_v3_stages` |
| `configs/fresh12/c36.json` | Цепочка учеников c36: рецепт, сид, путь обучения, учитель; дампы, дообучения, пулы | `members`, `teachers`, `g13` |
| `configs/fresh12/c46a.json`, `configs/fresh12/c51b_zero_v3.json` | Точные гиперпараметры `CADG V1`, `TabR-Conv V2` и всех 9×2 запусков `WarmC_p9_v33` (`TabR-Conv V3.3`, `UNet-DCN V3`, `PairGraph-2D V3.3`) | `models`, `stage1`, `stage2` |
| `vendor/source_snapshot/fresh12/ranker/` | Пакет `avito_ranker` (публичное решение участника hivaze, https://github.com/hivaze/avito-personal-ranking-2026, коммит aeb69b7 от 20.11.2026, лицензия MIT; побайтно, см. `ranker/NOTICE.md`; `code/`, с `uv.lock`) и обёртки пода `l4/` (рецепты, `hv_resume.py`, `hv_l4.py`, `hv_scores.py`, `hv_mix.py`) | `04_train_member.py`, `07_finetune.py` |
| `vendor/source_snapshot/fresh12/c46a/` | Чистый код слоя `c46a`: генераторы `build_fresh_k3_feats.py`, `build_stat27_plight.py`, `build_c46a_teachers.py`, база `nn7d_base.py`, тренеры `cadg_train.py`, `tabr_v2_train.py` и `K = 3` инференс `predict_k3.py` | `cadg_train.py`, `tabr_v2_train.py` |
| `vendor/source_snapshot/fresh12/zero_v3/` | Чистый код слоя `WarmC_p9_v33`: генераторы `build_ab_counts.py`, `build_f5w_4d.py`, `build_classic41.py`, `build_regime_prandom.py`, 3 архитектуры (`zero_v3_model.py`, `unet_dcn_zero_model.py`, `pairgraph_zero_model.py`), `triton_zero_kernels.py`, `fast_batch_ext.cpp`, `train_zero_v3.py`, `infer_k1_zero_v3.py` | `train_zero_v3.py`, `infer_k1_zero_v3.py` |
| `src/avito_repro/final/build.py` | Сборка финалов `c_noG_u49`, `c10`, `c36`, `c46a` и `c51b_warmC_p9_v33_a45_fut116` (`cadg_pool`, `convex_blend` с сохранением `fut116`, проверка `constant_feeds == 0` и `max_abs_tol`) | `build`, `blend`, `apply_top_layers`, `check_inputs` |
| `src/avito_repro/final/layout.py` | Пути входов финала из JSON раскладки (включая `cadg_predictions`, `zero_predictions`) | `FinalLayout` |
| `vendor/source_snapshot/fresh12/agy/` | Скрипты c36: признаки и обучение f5 (`train_f5corr_*`), синхронный кэш K = 3, дообучение учеников, исходная сборка `build_subs.py` | `build_super_feats` |
| `src/avito_repro/mix/build.py` | Сборка смеси по манифесту, val и последние ленты, файл отправки | `build` |
| `src/avito_repro/mix/blend.py` | Ранги, z, флаги будущего внутри ленты | `weighted_rank_and_z` |
| `src/avito_repro/core.py` | Арифметика архивной сборки | ранги, z-score, поправки |
| `configs/historical_training.json` | Фиксированные параметры исторических предков | `runs` |
| `configs/final/`, `configs/fresh/nets.json` | Манифест финала и паспорта 70 сетей ветки fresh | `heads`, `nets` |
| `configs/mixes/`, `configs/lines/` | Манифесты смесей и паспорта исходных прогонов | один файл на смесь / прогон |
| `configs/ensemble_members.csv` | Снимок родителя, seed и параметры каждой адаптации | одна строка на компонент |

`pipeline plan` только печатает план. `pipeline init` копирует исходники и создаёт план. Только `pipeline run` запускает этапы, в том числе оптимизаторы. `readiness` ничего не обучает.

## Почему есть vendor

`vendor/source_snapshot/avito_claude/` — зафиксированные исходники конкурсных моделей и обработки данных. `vendor/original/` — исходная арифметика сборки и код ветки V11. `vendor/source_snapshot/fresh/` — исходники ветки fresh
финала из пяти каталогов пода, байт в байт, и `records.json` со списками запусков. Их не форматируем и не исправляем на месте: это проверяемое происхождение решения. Исполнитель копирует нужные Python-файлы в новый рабочий каталог, подставляет пути и добавляет сохранение весов, seeds и проверки. Малые функции-адаптеры в `source_adapters.py` поясняют каждое вмешательство.

Не нужно читать все исследовательские файлы подряд. Для нейросети начните с `train_nn_v10.py`, затем с `research_claude/ft_fut2.py`; для признаков — с `pack.py`, `stats.py`, `stats_lag.py`, `research_claude/fut_X.py`. Конкретные исторические тренеры перечислены в рецептах.

## Обозначения

- **feed / лента** — группа кандидатов, внутри которой вычисляются ранги.
- **historical** — большая историческая train-выборка.
- **randomized val** — данные для адаптации; после фиксации рецепта весь val используется для обучения финальных весов.
- **future** — входные признаки последующих событий из предоставленного целиком набора. Метки test не читаются. Это конкурсный пакетный режим, не онлайн-сервис.
- **OOF** — отдельные адаптации на ранней и поздней частях; они сохраняются наряду с итоговой адаптацией на всём val.
- **V11** — вспомогательная смесь отдельной нейросети и дерева с поправкой; её компоненты также обучаются заново.

## Что намеренно зафиксировано

Порядок смешивания, Float64-промежуточные вычисления, стабильные ранги при ничьих, порядок кандидатов и конечный Float32 нельзя менять «для красоты»: это может поменять файл. В обновлении читаемости существующих модулей обучения проверено равенство исполняемого AST до/после; изменены оформление и пояснения. Архивные исходники и рецепты не изменены.

Полное обучение пока не выполнено. Малая CPU-проверка подтверждает механизм сохранения/восстановления; она не сертифицирует большие модели, CUDA и весь ансамбль.
