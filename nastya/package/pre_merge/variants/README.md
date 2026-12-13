# Варианты моделей

Патчи в этой папке восстанавливают конфигурации `avito_ranker_v8`, слоя FM, `ln` и `recipes_0400` из базового кода в `pre_merge/src/`. Команды выполняются из `nastya/package/pre_merge`.

| Модель | Патч | База |
|---|---|---|
| E8 | `variants/e8/avito_ranker_v8_e8.patch` | `src/avito_ranker_v8` |
| E10 | `variants/e10/avito_ranker_v8_e10.patch` | `src/avito_ranker_v8` |
| FM | `variants/fm_57ce2e4/avito_ranker_57ce2e4.patch` | `src/avito_ranker/avito_ranker` |
| LN | `variants/best_solution/ln_best_solution.patch` | `src/ln` |
| Стекер | `variants/best_solution/recipes_0400_best_solution.patch` | `src/recipes_0400` |

Для каждого Colab-кита `variants/kits/<kit>/` содержит список входных файлов `KIT_<lib>_files.txt`, патч `KIT_<lib>_vs_base.diff` и скрипт запуска. Патчи применяются к `pre_merge/src/` командой `patch -p1 -d src < variants/kits/<kit>/KIT_<lib>_vs_base.diff`; их применимость проверяется `patch --batch --dry-run -p1 -d src`.
