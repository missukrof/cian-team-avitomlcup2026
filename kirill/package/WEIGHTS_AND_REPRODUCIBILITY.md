# Ревизия весов и воспроизводимость решения Кирилла

Детальная построчная таблица по всем моделям (схема идентична командной: `phase, family, model_name, seed, trainer_script, weight_status, weight_path, weight_size_mb, weight_md5, val_sub_parquet, test_sub_parquet`) лежит на шаре в `./weights/WEIGHTS_INVENTORY.csv`.

---

## 1. Сводка по сохранённым весам (`./weights/`)

| Этап | Семейство / слой | Веса в `./weights/` | Готовые прогнозы в `./model_submissions/` | Статус воспроизведения с нуля |
| --- | --- | --- | --- | --- |
| `pre_merge` | **`f5corr_pure5w`** (5 LightGBM, `c36`/`c46a`/`c51b`) | **5 / 5 (`PRESENT`)** | `family_blends/f5corr_{val,hmatch_val,test}.parquet` | Переобучены и сверены на Hub (`corr = 0.99994`) |
| `pre_merge` | **`c10_nets`** (`h811_full`, `h702_match2`, `d0_ctrl`) | **3 / 3 (`PRESENT`)** | `family_blends/nets_{val,test}.parquet` | Полный код и стадии `fresh:net:*` |
| `pre_merge` | **`zero_p9_v33`** (9 моделей: `3× TabR V3.3 + 3× UNet V3 + 3× PairGraph V3.3`) | **3 / 9 (`PRESENT` на Hub: по 1 на архитектуру)**; остальные 6 — бэкап `gdrive_new:avito/sync/zero_v3_runs/` | **9 / 9 индивидуальных паркетов** (`individual_models/zero_p9_v33__*`) + 3 семейства + пул | Полный H100 CUDA smoke с 0 весов для всех 3 архитектур — **PASS** (`configs/fresh12/c51b_zero_v3.json`) |
| `pre_merge` | **`c46a`** (`TabR-Conv V2`, `CADG V1`) | Бэкап `gdrive_new:avito/sync/from_colab/{cadg_v1,tabr_conv_v2}/` | **2 / 2 индивидуальных паркета** (`individual_models/c46a__*`) + `ens_k3` | Полный H100 CUDA smoke с 0 весов для обеих архитектур — **PASS** (`configs/fresh12/c46a.json`) |
| `pre_merge` | **`fresh_mine`** (48 уникальных сетей / 94 записи голов `c_noG_u49`/`c36`, вкл. `full5_{a,b,c}`) | **48 / 48 (`100%`, `PRESENT`, `1.98 ГБ`)** в `./weights/pre_merge/fresh_mine/` | `family_blends/mine_{val,test}.parquet` | Паспорта всех 70 сетей в `configs/fresh/nets.json` |
| `pre_merge` | Якорь **`a6_new4d_g125`** (94 линии) и **`avito_ranker`** (18 учеников `g13` + `ppool5`) | Удалены при чистке диска (остались прогнозы) | `family_blends/{anchor,g13,ppool}*` | Полный граф стадий (`avito_repro.stages`, 328 стадий), CPU-признаки сверены байт в байт |
| `post_merge` | **`cross4_ab23`** (`2× Cross-Joint-V2 + 2× Cross-PairEdge-V5`) | **4 / 4 `pre.pt` (`PRESENT`)** | **4 / 4** + `cross4_eq` | Код в `post_merge/cross_models/cross4_ab23/` |
| `post_merge` | **`w2a_pool4`** (`4× 5090` `f5cfpop + CIR`) | **4 / 4 `ema.pt` (`PRESENT`)** | **4 / 4** + `W2A_POOL4` | Код в `post_merge/cross_models/w2a_pool4/` |
| `post_merge` | **`cross_zero3`** (`3× Zero V3.3 + CF18+pop6`) | Бэкап `gdrive_new:avito/sync/cross_zero_5090_0712/` | **3 / 3** + `crosszero3_eq` | Код в `post_merge/cross_models/cross_zero3/` |

---

## 2. Пределы воспроизводимости

1. **Сборка из индивидуальных прогнозов и блоков (`./reproduce_solution.sh --mode verify-stack`):**
   - Полностью детерминирована на CPU (~25–45 сек, без GPU и внешних маунтов).
   - Воспроизводит финальный соло-файл **`c51b_warmC_p9_v33_a45_fut116.parquet`** (`0.4042396924` LB) с точностью `max |diff| <= 4.77e-7` (`1 ulp` float32), `fut116_diff = 0.0` на всех `13 081` строках и `100%` совпадением рангов.
2. **Инференс из `.pt` чекпоинтов:**
   - Детерминирован (`eval()`, `EMA`-веса без dropout).
3. **Полное переобучение с нуля от официальных сырых данных (`328` стадий):**
   - Все CPU-генераторы кэшей `c46a` и `Zero_p9` (`ab_counts`, `ist2_k3/covis2_k3/cf_k3`, `stat27`, `f5w`, `classic41`) проверены с нуля на H100 (`max_diff = 0.0` vs боевые кэши).
   - Обучение нейросетей на GPU (`bf16`/TF32 + многопоточные загрузчики) недетерминировано на уровне последних битов; ожидаемый разброс ансамбля при полном переобучении — в пределах `~1e-4` NDCG (`< 0.5 bp` на уровне финального командного стека `#3`).
