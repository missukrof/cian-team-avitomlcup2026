# Карта фич Кирилла на общей шаре (без дублирования 58 ГБ)

| Набор фич | Путь на шаре Hub | Размер | Где использован в командном `#3` |
| --- | --- | ---: | --- |
| `59` кросс-признаков Кирилла (`f5w`, `ist2c`, `covis2`, `cf`, `hpop`, `zero_p9_v33/ab_counts`, `classic41`, `train_prandom_fixed`) | `$SHARED/kirill/avito_feats_1206/` | ~47 ГБ | `9` моделей Саши `PairEdge-V4-KFEAT59` (`KP` в `SUB2A` и `#3 SUB3_NO_XT`), `test_ab_counts_AB.npy` напрямую в стеке |
| `ab23` в порядке `fresh_1113 == cup3` | `$SHARED/kirill/avito_cross_feats_1206/` | ~11 ГБ | `Cross4`, поколение `V8` |
| Матрица проекции `PRISM 16D` (`P_reg`, `U_reg_128x16`) | `../prism_16d/` (и `$SHARED/kirill/avito_prism_1207/`) | ~122 КБ | Поколение `V8` (`M1..M4`) |
