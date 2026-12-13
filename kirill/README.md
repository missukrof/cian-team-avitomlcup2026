# Кирилл (Кирилл Сергеев) — часть решения

## Что входит в финальные сабмиты

| Блок | Вес | Состав |
|---|---|---|
| `c46a_main_test` | 28 % в `M1A_pre`, 24.5 % в `LPM15` | `c36_main + 0.06·z(ens_k3)`; `ens_k3` = 0.5·TabR-Conv V2 + 0.5·CADG V1 |
| `zero_p9_v33_test` | 30 % в `M1A_pre`, 26.2 % в `LPM15` | среднее z 9 сетей: TabR-Conv V3.3 ×3, UNet-DCN V3 ×3, PairGraph-2D V3.3 ×3 |
| `c51b_warmC_p9_v33_a45_fut116` | 0.045 в SUB2A / SUB3_NO_XT, 3.5 % в `LPM15` | соло-финал (Public 0.4042396924): вне fut116 `0.55·z(c46a) + 0.45·z(zero_p9)`, на 116 лентах — `c46a` |
| `rule_future_feed_test` (fut116) | маска лент-утечек | 116 лент test с известными будущими кликами (13 081 строк); их ранги в сабмитах берутся из m1a |
| сборка m1a | база обоих сабмитов | `post_merge/src/stack/build_m1_m2_3pillar.py` → `team_stack/m1a/` |
| 59 кросс-признаков (`avito_feats_1206`) | входы 9 сетей KFEAT59 Саши (блок `KP`) | `f5w`, `covis2`, `ist2c`, `ab_counts`; генераторы — в коде `package/pre_merge` (`vendor/source_snapshot/fresh12`) |

## Использованный публичный код

Публичный код другого участника: пакет `avito_ranker` — публичное решение участника hivaze, https://github.com/hivaze/avito-personal-ranking-2026, коммит aeb69b7 от 20.11.2026, лицензия MIT. Подробно — `package/pre_merge/vendor/source_snapshot/fresh12/ranker/NOTICE.md`.
Из него получены пулы учеников `g13` и `ppool` в `c36`, учителя `c46a`, метка `p_random` и плоский формат данных; блок
`TabrSinkRetrieval` (`c46a`, 6 из 9 сетей `zero_p9_v33`) — адаптация его `HistoryRetrieval`.

## Папки

- `package/` — основной пакет решения (`pre_merge/`, `post_merge/`, `scripts/`).
  Описание — `package/README.md`, `REPRODUCE.md`, `WEIGHTS_AND_REPRODUCIBILITY.md`, `pre_merge/docs/` (FINAL, STAGES, CODE_MAP, TRAINING):
  - `pre_merge/` — код соло-решения (`src/avito_repro`, `configs/`, `vendor/source_snapshot/` — исходники всех линий), граф 328 стадий
    от сырых данных до `c51b_fut116`;
  - `post_merge/` — код после объединения: экспорт поставок, сборка m1a / m3a, кросс-модели (в финал не вошли);
  - `model_submissions/` — предсказания индивидуальных моделей, семейные блоки, соло-сабмиты, командные стеки (m1a, m2a, m3a, m3b);
  - `weights/` — сохранённые веса (`WEIGHTS_INVENTORY.csv`: что сохранено, что удалено при чистке диска).
- `exports_1206/` — описания поставок Кирилла команде 06.12: `avito_latest_1206/` (README, md5, `apply_rule_future_feed.py`;
  parquet-файлы этой поставки побайтно равны копиям в `package/model_submissions`) и `avito_feats_1206/` (README, manifest;
  сами массивы признаков, 47 ГБ, не копировались — см. README в корне, раздел 6).

## Пересборка

```bash
bash ../reproduce.sh kirill     # zero_p9_v33 из 9 моделей, ens_k3 → c46a, c51b_fut116, md5 весов, граф 328 стадий (проверка Кирилла)
bash ../reproduce.sh m1a        # m1a из c46a_main, zero_p9_v33, ALL11_PRELEAK + правила утечек по сырым val/test
```

Полное обучение — `package/REPRODUCE.md`, `package/pre_merge/docs/TRAINING.md` (`c46a + zero_p9` ≈ 42–45 ч на H100,
слои `c36` ≈ неделя на 1 GPU). Часть весов `c36` (якорь `a6_new4d_g125`, `avito_ranker`) удалена при чистке диска — остались
их предсказания и код (`package/WEIGHTS_AND_REPRODUCIBILITY.md`).
