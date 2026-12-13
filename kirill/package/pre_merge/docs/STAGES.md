# Стадии: от исходных данных до файла отправки

Здесь описан путь, которым смесь получается из данных соревнования и кода этого репозитория. Сохранённые веса моделей и оценки
не нужны: всё создаётся заново в рабочей папке. Стадии запускают исходные скрипты решения с теми же аргументами, с которыми линии
обучались; копии скриптов лежат в `vendor/source_snapshot/avito_claude` без правок.

Основная смесь - `u49_t43_h49w6` (кандидат в финал на 12.11.2026, public 0.3933448586, val 0.401283, по последним лентам
пользователей 0.399846). Манифесты остальных смесей - в `configs/mixes/`.

Финалы строятся той же системой стадий, `--mix` принимает манифест из `configs/final/`:

| Файл | Стадий | На карте | Состав |
|---|---|---|---|
| `c_noG_u49` | 200 | 158 | 103 стадии якоря `u49_s42_h49w6`, 96 стадий ветки fresh, сборка |
| `c10_c1h7d0_b04` | 242 | 197 | якорь `a6_new4d`, ветка fresh, три независимые сети, сборка |
| `c36_fk3_f5pure5w85_pp5sync_w1820` | 298 | 234 | как c10, плюс якорь `a6_new4d_g125`, 56 стадий `fresh12:*` (ученики `avito_ranker`, пулы, модели f5) |
| `c46a_ensk3_pure_add06` | 306 | 237 | как c36, плюс `fresh:multigap` и 7 стадий `fresh12:c46a_*` (`stat27`, учителя, `feat_k3`, `CADG V1`, `TabR-Conv V2`, `K = 3` инференс) |
| **`c51b_warmC_p9_v33_a45_fut116`** | **328** | **255** | как c46a, плюс 22 стадии `fresh12:zero_*` (4 кэша `ab_counts`/`f5w`/`classic41`/`regime_prandom` + 9 Stage-1 + 9 Stage-2 моделей `WarmC_p9_v33`), сборка с восстановлением `fut116` |

### Запуск полного пайплайна `c51b_warmC_p9_v33_a45_fut116` на H100 (1-клик)

```bash
# 1. Развернуть изолированный рабочий каталог из официальных сырых данных (0 предсохранённых весов/кэшей):
python -m avito_repro.stages setup --data /path/to/competition --work /path/to/work_c51b

# 2. Проверить полный граф из 328 стадий:
python -m avito_repro.stages list \
  --mix configs/final/c51b_warmC_p9_v33_a45_fut116.json --work /path/to/work_c51b

# 3. Запустить все незавершённые стадии по порядку (от сырых данных до финального Parquet):
for st in $(python -m avito_repro.stages list \
  --mix configs/final/c51b_warmC_p9_v33_a45_fut116.json --work /path/to/work_c51b \
  | awk '$1 == "·" || $1 == "pending" {print $NF}'); do
  python -m avito_repro.stages run \
    --mix configs/final/c51b_warmC_p9_v33_a45_fut116.json --work /path/to/work_c51b --stage "$st"
done
```

**Честная оценка времени на 1× NVIDIA H100 80GB** (по фактическому замеру скорости шага в CUDA smoke 06.12.2026):
- Новые кэши `c46a + WarmC_p9_v33` (`f5w`, `feat_k3`, `ab_counts`, `classic41`, `stat27`, `regime_prandom`, учителя `c46a`): **~35 мин**.
- Слой `c46a` (`CADG V1` + `TabR-Conv V2`, по 1 эпохе `3.15M` + `K = 3` инференс): **~5–6 ч**.
- Слой `WarmC_p9_v33` (9 моделей: 4 эп. `3.05M` Stage-1 + 1 эп. `0.66M` Stage-2):
  - `3× TabR-Conv V3.3` (~589–783 feeds/s): **~16–18 ч**;
  - `3× UNet-DCN V3` (~1035/712 feeds/s): **~11 ч**;
  - `3× PairGraph-2D V3.3 + Triton` (~1100–1220 feeds/s): **~9–10 ч**.
- **Итого новые слои `c46a + WarmC_p9_v33` поверх `c36`:** **~42–45 ч** на 1× H100 80GB (весь граф 328 стадий с нуля вместе с базовым `c36` — ~10–12 дней на 1× H100).

Описание веток fresh, fresh12 (`c36`/`c46a`/`c51b_fut116`), проверки и ограничения — [FINAL.md](FINAL.md).

## Что проверено и что нет

| Что | Состояние на 12.11.2026 |
|---|---|
| Сборка смеси из готовых оценок линий (`avito_repro.mix`) | Проверено на семи смесях: val до шестого знака, md5 файла отправки и массивы оценок val совпали с исходной сборкой |
| Оценки val под горизонты test (`hmatch`) | Проверено: два прогона совпали побитно с исходными |
| Таблица стадий: связность, наличие скриптов, подстановка путей | Проверено тестами `tests/test_stages.py` |
| Стадии на CPU с нуля в чистой рабочей папке | Запущены на хабе 12.11, результат сверки - в `docs/JOURNAL.md` |
| Обучение и дообучение линий на карте через стадии | Не запускалось: команды собраны из `config.json` и `result.json` исходных прогонов |
| Ветка V11 (`ext/codex_v11.parquet`) | Не запускалась; код - `avito_repro.training.upstream` |

Повторное обучение не даёт те же веса бит в бит: случайность обучения на карте не зафиксирована. Ожидается та же оценка val
в пределах разброса зёрен, а не тот же файл.

## Быстрый старт

```bash
python -m avito_repro.stages setup --data /path/to/competition --work /path/to/work
python -m avito_repro.stages list --mix configs/mixes/u49_t43_h49w6.json --work /path/to/work
python -m avito_repro.stages show --mix configs/mixes/u49_t43_h49w6.json --stage train:seed149_d512L10_preM60L64_cmlm2_k3past
python -m avito_repro.stages run  --mix configs/mixes/u49_t43_h49w6.json --work /path/to/work --stage pack
```

`setup` копирует исходники в `<work>/project` и подставляет пути рабочей папки. `list` печатает стадии по порядку и отмечает
выполненные. `show` печатает точную команду стадии, что она читает и что создаёт. `run` запускает одну стадию: проверяет входы,
пишет лог в `<work>/logs/<стадия>.log`, по окончании проверяет выходы. Сама по себе ни одна стадия не стартует. Для моделей
поправок нужен пакет `lightgbm`, для обучения - `torch` с CUDA (`requirements-training.txt`).

## Карта стадий

Для кандидата таблица содержит 110 стадий: 19 на CPU и 91 на карте (19 обучений исходных прогонов, 70 дообучений, 2 стадии ветки V11).

| Стадия | Где | Скрипт | Что создаёт |
|---|---|---|---|
| `pack` | CPU | `pack.py train,val,test 12` | `packed/<split>/*.npy` - плоские массивы по лентам, кандидатам и событиям истории |
| `stats` | CPU | `stats.py` | `packed/<split>/c_stats.npy` - 17 статистик объявления на строку кандидата |
| `stats_lag` | CPU | `stats_lag.py` | `packed/train/c_stats_lag.npy` - статистики train с задержкой 2-10 дней |
| `leak3`, `leak4`, `leak5` | CPU | `research_fable/leak_train{3,4,5}.py` до блока проверки на val | `research_fable/leak*_{adj_val,adj_test,X_val,hasfut_test}.npy` - модели поправок будущего |
| `f5_buckets` | CPU | часть `research_fable/f5_ext.py` | `research_fable/f5_bucket_ext_{val,test}.npy` - корзины по следующему показу объявления |
| `future_features`, `future_features_by_horizon` | CPU | `research_claude/fut_X.py`, `fut_X_h.py` | `research_claude/futX_*.npy` - признаки будущего для дообучения |
| `k3_items`, `k3_all`, `k3_s`, `k3_merge` | CPU | часть `research_fable2/p17_cover.py`, `k3_build.py` | `research_fable2/k3/<split>_c_k3.npy` - вход K3 |
| `k3_past_all`, `k3_past_s`, `k3_past_merge` | CPU | `research_fable2/k3_build_time.py <режим> 0 0 pastb` | `research_fable2/k3/train_c_k3_pastb.npy` - вход K3 для train только по прошлым лентам |
| `train:<прогон>` | карта | тренер из паспорта линии | `runs/<прогон>/snapshots/c<k>/model.pt` |
| `finetune:<прогон>` | карта | `finetune_t4.py`, `finetune_t4v10.py`, `research_claude/ft_fut2.py`, `research_fable2/k3_ft_fut2_c0.py` | `runs/<прогон>/{val,test}_scores.npy`, для линий с признаками будущего - `val_scores_h<часы>.npy` |
| `horizon_match` | CPU | `python -m avito_repro.mix hmatch --from-test` | `runs/hm_<прогон>/` - оценки val под распределение горизонтов test |
| `v11_tree`, `v11_neural`, `v11_combine` | карта, CPU | `avito_repro.stages.v11` | `ext/codex_v11.parquet` - внешняя ветка, подмешивается только на test |
| `mix:<имя>` | CPU | `python -m avito_repro.mix build` | `research_claude/subs/<имя>.parquet` и отчёт `.json` |

Четыре стадии запускают не весь исходный скрипт, а его часть (`src/avito_repro/stages/adapters.py`): у скриптов моделей поправок,
корзин и признаков будущего отрезана диагностика, которая сравнивает результат с оценками уже обученных линий. Без этого стадии
данных зависели бы от стадий обучения.

Обучение линий K3 (147, 149) идёт в две фазы, как в исходном запуске: предобучение пачками 64 x 2, после события `pretrain_done`
в `train.jsonl` тренер останавливается и продолжает ранжирование пачками 128 x 1. Обе команды печатает `show`.

## Линии кандидата

Паспорт каждого исходного прогона - `configs/lines/<прогон>.json`: тренер, переменные окружения, полный `config.json`, от чего стартует,
val по циклам и по замерам, все дообучения его снимков с аргументами и результатами. Числа ниже - из паспортов; val после дообучения -
среднее по зёрнам оценки вне выборки.

| Линия смеси | Вес | Зёрен | Исходный прогон (снимок) | Рецепт | val снимка | val после дообучения | Скрипт дообучения |
|---|---|---|---|---|---|---|---|
| `ftval_lagc2` | 1 | 2 | `night_lag` (c2) | d 384, слоёв 6, предобучение 0; старт от night_dcn_mlm | 0.38392 | 0.38611 | `finetune_t4.py` |
| `ftval_t4c4` | 1 | 2 | `main_t4c4` (c1) | d 384, слоёв 6, предобучение 0; старт от night_dcn_mlm | 0.38141 | 0.38636 | `finetune_t4.py` |
| `ftval_n3ac2_lo` | 1 | 2 | `seed108_ssl_nce3` (c2) | d 384, слоёв 6, предобучение 0 | 0.38715 | 0.38828 | `finetune_t4v10.py` |
| `ftval_sslc3_lo` | 1 | 2 | `seed103_ssl` (c3) | d 384, слоёв 6, предобучение 0 | 0.38740 | 0.38855 | `finetune_t4v10.py` |
| `ftval_s103c4_lo` | 1 | 2 | `seed103_ssl` (c4) | d 384, слоёв 6, предобучение 0 | 0.38815 | 0.38942 | `finetune_t4v10.py` |
| `ftval_m17c3_lo` | 2 | 2 | `seed117_pre1_nce3` (c3) | d 384, слоёв 6, предобучение 0; старт от pre1_mask | 0.38926 | 0.38997 | `finetune_t4v10.py` |
| `ftval_m24c2_lo` | 2 | 2 | `seed124_preM15k` (c2) | d 384, слоёв 6, предобучение 15000 | 0.38877 | 0.38996 | `finetune_t4v10.py` |
| `ftval_m28c3_lo` | 1 | 2 | `seed128_pre1_nce3` (c3) | d 384, слоёв 6, предобучение 0; старт от pre1_mask | 0.38898 | 0.39003 | `finetune_t4v10.py` |
| `hm_fut2full_m30c3` | 1 | 6 | `seed130_preM30k` (c3) | d 384, слоёв 6, предобучение 30000 | 0.38982 | 0.39187 | `research_claude/ft_fut2.py` |
| `hm_fut2full_m33c3` | 1 | 6 | `seed133_preM60k` (c3) | d 384, слоёв 6, предобучение 60000 | 0.38979 | 0.39151 | `research_claude/ft_fut2.py` |
| `hm_fut2full_m37c3` | 6 | 6 | `seed137_d512L8_preM60L64` (c3) | d 512, слоёв 8, предобучение 60000; SSL только у историй от 64 событий | 0.39270 | 0.39449 | `research_claude/ft_fut2.py` |
| `hm_fut2full_m39c3` | 6 | 6 | `seed139_d512L8_preM60L64` (c3) | d 512, слоёв 8, предобучение 60000; SSL только у историй от 64 событий | 0.39243 | 0.39330 | `research_claude/ft_fut2.py` |
| `hm_fut2full_m41c3` | 6 | 6 | `seed141_d512L10_preM60L64` (c3) | d 512, слоёв 10, предобучение 60000; SSL только у историй от 64 событий | 0.39360 | 0.39488 | `research_claude/ft_fut2.py` |
| `hm_fut2full_m40c3` | 6 | 6 | `seed140_d640L8_preM60L64` (c3) | d 640, слоёв 8, предобучение 60000; SSL только у историй от 64 событий | 0.39268 | 0.39479 | `research_claude/ft_fut2.py` |
| `hm_fut2full_m42c3` | 6 | 6 | `seed142_d640L10_preM60L64` (c3) | d 640, слоёв 10, предобучение 60000; SSL только у историй от 64 событий | 0.39262 | 0.39417 | `research_claude/ft_fut2.py` |
| `hm_fut2full_m43c3` | 6 | 6 | `seed143_d640L10_preM60L64_cmlm` (c3) | d 640, слоёв 10, предобучение 60000; SSL только у историй от 64 событий; set-MLM по кандидатам | 0.39416 | 0.39570 | `research_claude/ft_fut2.py` |
| `hm_fut2full_m49c3` | 6 | 6 | `seed149_d512L10_preM60L64_cmlm2_k3past` (c3) | d 512, слоёв 10, предобучение 60000; SSL только у историй от 64 событий; set-MLM по кандидатам; вход K3 | 0.39470 | 0.39578 | `research_fable2/k3_ft_fut2_c0.py` |

На test к линиям добавляется `ext/codex_v11.parquet` с весом 1.5556. Оценка смеси: средний ранг внутри ленты + 0.6 x средний z внутри
ленты + поправки будущего (модели `leak4`, `leak3`, `leak5` усредняются, множитель 0.3, плюс корзины f5); объявления из истории более
поздних лент того же пользователя поднимаются наверх.

## Раскладка

Рабочая папка после `setup`:

| Путь | Что |
|---|---|
| `<work>/project/` | копия исходников; сюда же пишутся `runs/`, `research_fable/`, `research_claude/`, `research_fable2/k3/`, `ext/` |
| `<work>/packed/` | упакованные массивы |
| `<work>/logs/`, `<work>/stages/` | логи стадий и отметки о выполнении |
| `<work>/layout.json` | раскладка для `avito_repro.mix` |
| `<work>/fresh/<каталог>/` | скрипты и данные ветки fresh (`fresh_1113` … `fresh11_1124`), библиотеки `fresh_1113/pylib` |
| `<work>/fresh12/` | пакет `avito_ranker` (`ranker/code`, `ranker/l4`, `ranker/artifacts`, окружение `ranker/env`), скрипты Gemini `agy/`, пулы `hv_scores/` |

Рабочая копия на хабе, из которой сняты паспорта и эталонные числа (`configs/layout.hub.example.json`): код и прогоны -
`~/avito_claude` (`runs/`, `logs/`, `research_claude/`, `research_fable/`, `research_fable2/`), упакованные массивы -
`work/tmp/avito_claude/packed`, данные соревнования - `~/avito_jupyter_bundle/work/data/competition`, поправки для сборки -
`~/avito_claude/research_claude/adj`.

## Сборка и проверка смеси из готовых оценок

```bash
python -m avito_repro.mix --layout configs/layout.hub.example.json --workers 8 build --mix configs/mixes/u49_t43_h49w6.json --out /path/to/new_dir
python -m avito_repro.mix --layout configs/layout.hub.example.json evaluate --mix configs/mixes/u49_t43_h49w6.json
python -m avito_repro.mix.components --layout configs/layout.hub.example.json --mix configs/mixes/u49_t43_h49w6.json --out report.json
```

`build` сравнивает val и md5 файла с эталоном из манифеста и завершается с кодом 2 при расхождении; существующие файлы не
перезаписывает. `components` считает вклад каждой линии, проверку весов на половинах val, z-член и силу поправок.

## Служебные скрипты

| Скрипт | Назначение |
|---|---|
| `scripts/collect_line_passports.py` | собрать паспорта линий из папки прогонов |
| `scripts/make_mix_manifest.py` | манифест смеси из отчёта исходной сборки |
| `scripts/compare_with_working_copy.py` | сверить результат стадии в новой рабочей папке с рабочей копией |
