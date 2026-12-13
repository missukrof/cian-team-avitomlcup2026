# Сборка итогового блока

`src/stack/n_final/` обучает стекер `final6` на пяти фолдах и записывает `final_val.parquet` и `final_test.parquet`. Для пользователя с `user_id > 0` фолд определяется по `user_id`, иначе по `feed_id`. На test усредняются пять фолд-моделей.

Скор `N_final` входит в итоговый файл с весом 0.045 в линейной части и 0.039 в `LogProbMix`. Public NDCG итогового файла: 0.4048762; Private NDCG: 0.4035904.

```bash
cd nastya/package
ARTIFACTS_ROOT=../../.. ./reproduce_solution.sh --mode n-final
```

Для запуска нужны сохранённые скоры входных моделей и данные конкурса в `ARTIFACTS_ROOT`.
