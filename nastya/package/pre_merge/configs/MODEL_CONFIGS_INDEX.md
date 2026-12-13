# Модели и результаты

| Подход | Код | Результат |
|---|---|---:|
| `b96`: ансамбль трансформеров и слой поздних показов | `pre_merge/src/export_b96/`, `pre_merge/main_branch/` | Public NDCG 0.3969356 |
| `final6_anonlink`: базовая смесь, `ResidualGateNet`, правило связанных лент | `pre_merge/best-solution/` | Public NDCG 0.3992418 |
| `N_final`: пять фолдов стекера в итоговом скоре | `post_merge/src/stack/n_final/` | Public NDCG итогового файла 0.4048762; Private NDCG 0.4035904 |

Веса и скоры находятся в `ARTIFACTS_ROOT`; их пути и контрольные суммы перечислены в `STACK_MANIFEST.json` и `weights/WEIGHTS_INVENTORY.csv`.
