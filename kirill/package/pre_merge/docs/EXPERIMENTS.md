# Эксперименты после воспроизведения

Фиксированный рецепт находится в `configs/`; менять его для очередного опыта не нужно. Спецификации новых опытов храните отдельно, например в `experiments/`, а результаты — в `.local/experiments/` или на выделенном сервере вне Git.

Реестр `avito_repro.experiments` ничего не обучает и не отправляет. Он проверяет регистрацию гипотезы, согласованность объявленных изменений с фактическими параметрами и формат отчёта. Он не доказывает правильность пользовательских метрик: для них нужны проверяемые отчёты и хэши свидетельств.

Пример спецификации (значение data_sha256 заменить реальным fingerprint данных):

```json
{
  "experiment_id": "history_structure_01",
  "hypothesis": "Одна заранее выбранная структурная гипотеза",
  "baseline_id": "fixed_baseline",
  "baseline_config": {"model": {"context": false}},
  "variant_config": {"model": {"context": true}},
  "changed_parameters": ["model.context"],
  "data_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "split_id": "reused_tune_v1",
  "evaluation_role": "reused_tune",
  "label_policy": "Зафиксировать разрешённые метки, границу времени и transductive inputs",
  "seed_policy": "Одинаковый 42 у контроля и варианта",
  "budget": {"max_seconds": 600, "max_trials": 1},
  "promotion_rule": "Зафиксировать критерий прироста итоговой смеси до измерения"
}
```

```bash
python -m avito_repro.experiments create \
  --root .local/experiments --spec /path/to/spec.json
python -m avito_repro.experiments record \
  --run .local/experiments/history_structure_01 --result /path/to/result.json
python -m avito_repro.experiments list --root .local/experiments
```

`record` принимает поля `status`, `reason`, `metrics`, `evidence`. Статусы — MEASURED, NOT_EVALUATED, FAILED. Для двух последних metrics обязательно null. Для MEASURED требуются конечные baseline_ndcg, variant_ndcg, ensemble_delta, early_delta, late_delta, ci_low, ci_high и хотя бы один существующий файл evidence с совпавшим SHA256. Повторная запись результата запрещена; исправление оформляется отдельным опытом с объяснением, старый результат сохраняется.

Бюджет здесь — декларация протокола, не таймер, останавливающий чужой или собственный процесс. Автоматического запуска, сетки поиска и продвижения модели нет.

## Прогнозы и оценка

`prediction_manifest` фиксирует хэши модели/данных/файла, split_id, dtype, число строк и ordered keys. `check_alignment` перечитывает их и отвергает изменённые, переставленные либо относящиеся к другому split прогнозы. Применять до арифметики смеси; простого совпадения длины недостаточно.

Дельту компонента и дельту итогового ансамбля измерять отдельно. Хранить per-feed результаты, раннюю/позднюю части и метод bootstrap. Reused validation и интервалы после адаптивного поиска явно помечаются; доверительный интервал одного выбранного варианта не учитывает поиск. Реестр не выбирает победителя по сумме несопоставимых метрик.

Существующий двухсторонний временной OOF исключает собственные метки, но ранняя половина оценивается моделью, обученной на поздней. Это не forward-only validation. Future inputs — пакетный конкурсный режим. В описании опыта должны быть реальные ограничения доступности данных, а не только название OOF.

Режим воспроизведения намеренно не оценивает старый holdout. В legacy JSON остаются помеченные нулевые заглушки ради совместимости; нормализованный сертификат этапа содержит `quality.status=NOT_EVALUATED` и `ndcg=null`. Нельзя использовать legacy-ноль как качество модели.
