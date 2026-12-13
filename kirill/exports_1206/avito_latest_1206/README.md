# Актуальная поставка соло-скоров Кирилла (`c51b_fut116`, 06.12.2026)

## Что нового после `avito_c51a_1204` (`0.404040`)
1. **Новый подтверждённый соло-бест на Public LB: `c51b_fut116_test.parquet` = `0.4042396924`** (`+2.00e-4` к `c51a = 0.4040403583`!):
   - `c51b_warmC_p9_v33_a45` (`0.55 * z(c46a) + 0.45 * z(zero_p9_v33)` вместо `0.50/0.50` в `c51a`) дал **`0.4041963692`** (`+1.56e-4` к `c51a`).
   - Исправление бага в 116 лентах `rule_future_feed` (в `c51a`/`c51b` они были обнулены в `0.0`, в `c51b_fut116` возвращён `parts/rule_c36_future_override_test.parquet` = `0.3*z(a6_new4d) + 0.7*z(st)`) добавило ещё **`+0.433e-4`** на Public LB (одна оцениваемая лента `1483874` в паблике, плюс 2–6 таких лент на Private!) -> **`0.4042396924`** (`md5=ae0f0a3d5fb80efa3ecf7a139624b22b`).
   - Проверенные после 05.12 новые соло-эксперименты (`Zero V4`, `Zero V4b`, `WidePretrainUNet d=512`, `ItemF13Dyn`, `E1 NN5-SimBias-V2`, `L2 stacking c52_*`) не побили `c51b_fut116`, поэтому `c51b_fut116` остаётся лучшим соло-решением Кирилла.
2. **Точное правило `rule_future_feed` на `test`:**
   - Готовый скрипт: **`apply_rule_future_feed.py`** (проверен на `c51b_test.parquet` vs `c51b_fut116_test.parquet`: `fut116_max_diff = 0.0`, `nonfut_max_diff = 4.77e-7`).
   - Входы: `parts/rule_future_feed_test.parquet` (маска `1.0` на 116 лентах / 13 081 строках) и `parts/rule_c36_future_override_test.parquet` (скоры `c36`/`c46a` в этих 116 лентах).
   - **Формула:** `np.where(rule_future_feed_test > 0.5, rule_c36_future_override_test, base_score)`.
   - **ВНИМАНИЕ для совместного стека:** `c51b_test.parquet` и `c51b_zs_test.parquet` лежат **ДО правила** (без обнуления и без override — чистый `0.55*z(c46a) + 0.45*z(zero_p9_v33)` на всех 2 904 806 строках!). Для блендинга с Сашиными скорами берите `c51b_test.parquet` / `c51b_zs_test.parquet` (или отдельные `parts/c46a_*` + `parts/zero_p9_v33_*`), а `rule_future_feed` / `leak_sub + leak_link_sub` применяйте **поверх** финального бленда.
   - Готовые файлы с уже применённым `fut116`: `c51b_fut116_test.parquet` (побитовый сабмит `0.4042396924`) и `c51b_zs_fut116_test.parquet` (0% `val-FT`).

---

# Поставка скоров Кирилла для общего стека (`c51b`, 05.12.2026)

1. **Решение:** `c51b_warmC_p9_v33_a45.parquet` (Кирилл Сергеев; решение Насти отдельно),
   лучший Public LB **`0.4041963692`** (05.12.2026 00:06 МСК; ранее `c51a = 0.4040403583`,
   `c50b = 0.4040093752`, `c46a = 0.40192137`, `c36 = 0.40178092`).
2. **Состав, веса и нормировка** (`z(x)` — внутриленточный `(x - mean) / max(std, 1e-6)`):
   - Финал до правил: `c51b = 0.55 * z(c46a_main) + 0.45 * z(zero_p9_v33)`
     (`c51b_hmatch_val.parquet`, `c51b_val.parquet`, `c51b_test.parquet`).
   - Правая часть (`0.45`, 0% дистилляции, 0% кликов `val`):
     `zero_p9_v33 = z((zero_tabr_v33 + zero_unet_v3 + zero_pairgraph_v33) / 3)`
     (3 семейства × 3 сида `w1c`, 1/9 на сеть: `TabR V3.3 s3/s4/s5`, `UNet V3 s1/s2/s3`,
     `PairGraph V3.3 s2/s3/s4`; каждая группа — среднее 3 z-скоров без повторного z).
     Справочно приложена `zero_tabr_v32` (`s1/s2`, база `c50b`/`c51c`).
   - Левая часть (`0.55`): `c46a_main = c36_main + 0.06 * ens_k3`,
     `ens_k3 = z(0.50 * z(tabr_k3) + 0.50 * z(cadg_k3))` (`trainonly` EMA),
     `c36_main = c10core + 0.18 * g13 + 0.20 * ppool`,
     `c10core = z(anchor + mine + 0.85 * f5corr + 0.04 * sigma(anchor + mine) * nets)`.
     Вариант `zs` (`c51b_zs_hmatch_val`, `c51b_zs_test`, `c46a_zs`, `c36_zs`, `c10core_zs`,
     `anchor_zs`, `g13_zs`, `ppool_zs`) — без дообучения `g13`/`ppool` на `val` и без `ext-lift`.
   - Правило постобработки: `parts/rule_future_feed_{val,hmatch_val,test}.parquet`
     (`1.0` для 116 поздних лент `test`, 25 лент `val`, 18 лент `val` при `hmatch`). На `test`
     применено `where(rule_future_feed_test == 1, 0.0, c51b_test)` (разница с сабмитом `<= 1e-5`).
3. **Клики `val` и фолды (п. 2):**
   - `zero_p9_v33` (вес `0.45`), `ens_k3`, `mine`, `f5corr`, `nets`, `g13_zs`, `ppool_zs`
     клики `val` не видели нигде (фиксированное `cosine -> 0` на `EMA`).
   - В `c36_main` клики `val` видели `g13`, `ppool` (5 фолдов `user_id` × 3 сида OOF),
     `ext-lift` в `anchor` (5 фолдов `user_id`, `seed=1125` OOF) и 16 линий `ftval_*` (~4% `anchor`).
     Под новую формулу фолдов `(|user_id * 2654435761| mod 1000003) mod 5` не переобучали;
     чистая граница без `val-FT` и `ext-lift` — `c51b_zs_hmatch_val`.
     По всему `val` выбирались `alpha=0.45`, состав пулов, `k=3` и веса `c36` (оптимизм).
4. **Горизонт будущего (п. 3):**
   - Единый вектор горизонтов `parts/val_hmatch_horizon_sec.parquet`: каждой из 14 423 лент `val`
     назначен случайный `h_i` (`seed=20261204`) из `min(T_end_test - t_test, 4 сут)` по строкам `test`
     (`mean_h` по строкам: `val=43.47ч`, `test=44.09ч`);
     события `val U test` обрезаны по `ts <= t_i + h_i`.
     Доля строк с будущим показом на `val`: `26.61%` -> **`10.42%`**.
   - `zero_p9_v33` (+ 3 семейства): `hmatch_val` (точный горизонт `10.42%`, `classic K=1`),
     `val` (`4D_K1`: 2д `val` + 2д `test`, `20.8%`, `K=1`), `old_val` (только `val`, `10.81%`).
     На `test`: 4д `test` (`18.0%`, `classic K=3`).
   - `f5corr`: `hmatch_val` (5 LightGBM на горизонте `10.42%`) и `val` (`val U test`, `26.61%`).
     На `test`: 4д `test` (`18.0%`).
   - `anchor`: `hmatch_val` (слои `adjustment` `26.31% -> 10.12%`, `ext-lift` `18.74% -> 10.36%`
     и `flags` `25 -> 18` лент замаскированы по `ts_next <= t_i + h_i`), `val` (`val U test`),
     `anchor_noleak` (0% будущего). На `test`: 4д `test` (`adj 17.58%`, `lift 17.99%`, `399` флагов).
   - `mine`: 80/94 голов используют `val_f5w` (только 2д `val`, `10.81%`; на `test`: 4д `test`, `18.0%`).
   - `g13`, `ppool`, `ens_k3`: используют трансдуктивные счётчики `k=3` по снимкам историй `val U test`
     (без обрезки по времени); `ens_k3` дополнительно использует `val_f5w` (`10.81%` val / `18.0%` test).
   - `nets` и `anchor_noleak`: 0% будущего на `val` и `test`.
5. **NDCG на `val` (14 423 ленты, полный NDCG по `metric.py`, pessimistic ties):**
   - `c51b_hmatch_val` (главный честный, до / с правилом): `0.407614` / `0.407256`
   - `c51b_zs_hmatch_val` (без `val-FT`/`ext-lift`, `hmatch`, до правила): `0.407488`
   - `c51b_val` (как есть, до / с правилом): `0.409306` / `0.408891`
   - `c46a_main` (`val` / `hmatch`): `0.406858` / `0.405326`; `c46a_zs_hmatch=0.404870`
   - `zero_p9_v33` (`4D_K1` / `hmatch` / `old`): `0.407373` / `0.405795` / `0.405735`
   - Семейства `hmatch`: `tabr_v33=0.404178`, `unet_v3=0.403660`, `pairgraph=0.404114`
   - `c36_main` (`val` / `hmatch`): `0.406655` / `0.405001`; `ens_k3=0.403447`
   - `anchor` (`val` / `hmatch` / `noleak`): `0.401436` / `0.399791` / `0.398222`
6. **Контрольные суммы:** см. `md5.json` (`69` файлов).
