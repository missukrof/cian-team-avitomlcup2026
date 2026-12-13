# Воспроизведение

`ARTIFACTS_ROOT` указывает на отдельно сохранённые веса, скоры и parquet. Данные конкурса передаются через `AVITO_RAW`. Код ожидает ту же структуру файлов, которую перечисляют `STACK_MANIFEST.json` и `weights/WEIGHTS_INVENTORY.csv`.

## Команды

```bash
cd nastya/package
export ARTIFACTS_ROOT=../../..
./reproduce_solution.sh --mode verify-stack
./reproduce_solution.sh --mode b96
./reproduce_solution.sh --mode final6
./reproduce_solution.sh --mode n-final
./reproduce_solution.sh --mode check-code
```

`verify-stack` проверяет md5 весов и отправленных файлов, пересчитывает компоненты `b96` из сохранённых скоров, затем собирает `N_final` и итоговые файлы. `final6` собирает стек и применяет правило `anonlink`. Конфигурации обучения перечислены в `pre_merge/best-solution/docs/MODELS.md`; варианты библиотек собираются по `pre_merge/variants/README.md`.

## Пределы

- Сборка из сохранённых скоров детерминирована на исходной платформе. При Linux/torch 2.6 числа могут отличаться, но порядок кандидатов совпал во всех 28 595 лентах test.
- Обучение GPU не побитово. Для него нужны данные конкурса и сторы признаков вне репозитория.
- Веса есть у 15 из 18 входов стекера. У `e11j82`, `r1_xdec_s82` и `f5t2` сохранены скоры, но не все веса; проверка итоговой сборки начинается с этих скоров.
