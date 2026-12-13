# Avito ML Cup 2026 — решение Кирилла (до и после объединения)

Код фиксированного ансамбля: новые веса из официальных исходных данных → независимая загрузка весов → итоговый Parquet. **В репозитории нет датасетов, обученных весов, прогнозов и сабмитов (100% code-only).** Все стандартизованные скоры индивидуальных моделей, сабмиты, сохранённые веса и автономный `./reproduce_solution.sh` выложены в единый каталог на общей шаре Hub: `../kirill/package/` (в едином командном формате с `avito_cup2026/`).

Полный многодневный переобуч всех 328 стадий с нуля не запускался. На **Hub NVIDIA H100 80GB** проверены: точная сборка финального соло-сабмита `c51b_warmC_p9_v33_a45_fut116` (`max_abs_diff = 4.77e-7`, `fut116_diff = 0.0`), генерация новых кэшей с нуля (`max_diff = 0.0` vs боевые кэши) и сквозной CUDA smoke-прогон обучения с нуля (0 весов → `ema.pt` → перезагрузка → тест `2 904 806` строк → финальный Parquet) для всех 5 новых архитектур.

## Структура решения (вклад в командное #3 Private LB)

1. **`pre_merge` (до объединения, соло-решение Кирилла до 06.12):** корень репозитория (`src/avito_repro/`, `configs/`, `vendor/source_snapshot/`). Включает публичный пакет `avito_ranker` (публичное решение участника hivaze, https://github.com/hivaze/avito-personal-ranking-2026, коммит aeb69b7 от 20.11.2026, лицензия MIT), см. `pre_merge/vendor/source_snapshot/fresh12/ranker/NOTICE.md`.
   - Лучший соло-файл: **`c51b_warmC_p9_v33_a45_fut116`** (Public LB **`0.4042396924`**, md5 `ae0f0a3d5fb80efa3ecf7a139624b22b`, 328 стадий от сырых данных: `c46a` + `WarmC_p9_v33` + правило `fut116`).
   - В финальном командном стеке **#3 Private LB** (`SUB3_NO_XT_LPM15_PE5_exactleak.parquet`, `0.4048762` Public / `0.4035904` Private) напрямую участвуют `c46a_main` (`28%` в `m1a`, `24.5%` в `LPM15`), `zero_p9_v33` (`30%` в `m1a`, `26.2%` в `LPM15`) и `c51b_fut116` (`+0.0375..0.045` в `SUB2A`/`SUB3_NO_XT`, `3.5%` в `LPM15`).
2. **`post_merge/` (после объединения, 06.12–08.12):** папка **[post_merge/](post_merge/README.md)**.
   - Экспорт `hmatch 10.42%` скоров `c51b`/`c46a`/`zero_p9_v33`, `59` кросс-фич (`avito_feats_1206` → 9 пост-мердж моделей Саши `PairEdge-V4-KFEAT59` / блок `KP` в `SUB2A` и `SUB3_NO_XT`), `ab23` (`avito_cross_feats_1206`) и `PRISM 16D` (`avito_prism_1207`).
   - Сборка базового 3-столпового командного стека **`m1a_3pil_c46_zp9_sA11`** (Public LB **`0.40451754`** — фундамент `SUB2A` и `SUB3_NO_XT`) и **`m3a_3pil_sA11_j2w06`** (`0.40443139`).
   - Код завершённых `3.15M` кросс-моделей (`Cross4`, `CrossZero3`, `W2A_POOL4`) и манифест [POST_MERGE_MANIFEST.json](post_merge/configs/POST_MERGE_MANIFEST.json).

## Навигация по документам

- **[EXPERIMENTS.md](EXPERIMENTS.md)** (и [pre_merge/docs/JOURNEY.md](pre_merge/docs/JOURNEY.md)) — хронология ключевых приростов от `c_noG_u49` (`0.39896`) до `c51b_fut116` (`0.40424`) и командного `#3` (`0.40488` / `0.40359`), главные рычаги и список закрытых тупиков.
- **[REPRODUCE.md](REPRODUCE.md)** — пошаговая инструкция запуска всех режимов `./reproduce_solution.sh` (`--mode verify-stack`, `list-stages`, `prep-data`, `train-pre-merge`, `train-post-merge`).
- **[WEIGHTS_AND_REPRODUCIBILITY.md](WEIGHTS_AND_REPRODUCIBILITY.md)** — полная ревизия весов по слоям решения (детальная CSV-таблица `weights/WEIGHTS_INVENTORY.csv` на шаре) и пределы воспроизводимости.
- **[post_merge/README.md](post_merge/README.md)** — вклад в командный стек, экспорт фич/PRISM, сборка `M1A`/`M3A`, кросс-модели.
- **[pre_merge/docs/FINAL.md](pre_merge/docs/FINAL.md)** и **[pre_merge/docs/STAGES.md](pre_merge/docs/STAGES.md)** — детальная арифметика и замкнутый граф `328` стадий от официальных сырых данных.
- **[pre_merge/docs/STATUS.md](pre_merge/docs/STATUS.md)**, **[pre_merge/docs/CODE_MAP.md](pre_merge/docs/CODE_MAP.md)**, **[pre_merge/docs/TRAINING.md](pre_merge/docs/TRAINING.md)**, **[pre_merge/docs/decisions/0010-post-merge-packaging.md](pre_merge/docs/decisions/0010-post-merge-packaging.md)**.

## Установка и проверки

Python 3.10. Для полного обучения нужен отдельный свободный Linux GPU-хост; среда проверки не заменяет CUDA-среду.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.lock
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m avito_repro.harness
```

В базовой среде без Torch часть тестов пропускается. Чтобы выполнить все тесты на CPU, в отдельной Linux-среде установите `requirements-smoke-cpu.txt` и `requirements-dev.lock`. Тесты не обучают модели. Малый реальный fit — отдельная явная диагностика.

Для обучения зависимости находятся в `requirements-training.txt`; чистая установка Linux уже проверена для прежней версии; CUDA и полный новый конвейер остаются отдельной проверкой. Не ставьте их поверх чужого рабочего окружения.

## Исходные данные

Самостоятельно получите официальный набор конкурса. Ожидаемая структура:

```text
competition/
  sample_submission.parquet  # обязателен; ключи сверяются с test
  train/             # 512 parquet-shard файлов
    impressions/*.parquet
    item_embeddings/data.meta
    item_embeddings/data.memmap
  val/               # 64 shard файла, аналогичная структура
  test/              # 64 shard файла, аналогичная структура
```

Расположение данных задаётся аргументом, в Git они не копируются. Размер каждого memmap проверяется по dtype × shape. При восстановлении из нумерованных частей `training.data_copy` создаёт отдельную папку и сверяет SHA256 источника и назначения; shared-файлы не исправляет.

## Подготовка без обучения

```bash
python -m avito_repro.training.pipeline plan
python -m avito_repro.training.readiness \
  --data /data/competition --work-parent /work
python -m avito_repro.training.pipeline init \
  --data /data/competition --work /work/avito_fresh
```

Эти команды не запускают оптимизаторы. Полный запуск — отдельная явная команда `pipeline run`, описанная в [TRAINING.md](pre_merge/docs/TRAINING.md). Он создаёт свои веса и прогнозы, не читает архивные модельные артефакты. Запускающий код отказывает при занятости GPU или обнаружении чужого тренера/очереди.

## Что воспроизводится

Основной план: 17 исторических рецептов с общими предками, 16 обычных и 42 future-адаптации, ветка V11, временные поправки, фиксированная сборка. Optional m43 сохранён отдельно как линия с худшим историческим public.

42 финальных адаптированных веса старого запуска не сохранялись. Поэтому пользователь согласовал **полное новое обучение с фиксированием случайности**, допускающее другой результат. Историческая побайтная пересборка из старых прогнозов проверена в отдельном локальном архиве; архив в этот Git не входит. Код архивной арифметики оставлен для тестов паритета и исследования, но её runtime-входы нужно предоставлять отдельно.

Признаки последующих событий используют входы предоставленного целиком конкурсного набора; метки test не читаются. Это пакетное конкурсное решение, а не обещание онлайн-инференса.

## Журнал и публикация

Harness и исполнитель обучения пишут локальный лог `.local/actions.jsonl`; важные итоги и решения — в `pre_merge/docs/`. `scripts/check_code_only.py` проверяет индекс и всю достижимую Git-историю на данные и бинарные артефакты. Полные логи, данные и веса исключены из Git.

Для новых опытов: [реестр и контракты экспериментов](pre_merge/docs/EXPERIMENTS.md). Для строгих проверок используйте `python -m avito_repro.harness --strict`. Новый формат плана v2 требует новой рабочей папки; старые отчёты не переписываются.

После установки `avito-train` — основной интерфейс нового обучения (начните с `avito-train plan`). `avito-experiments` — реестр исследований без запуска моделей. `avito-repro` оставлен для архивной пересборки и требует внешних архивных артефактов.
