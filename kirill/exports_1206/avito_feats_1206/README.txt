# Прекомпьют-фичи Кирилла (fresh_1113 + zero_p9_v33 / c51b) — 06.12.2026

## 1. Единый порядок строк и проверка выравнивания
ВСЕ массивы в этой папке (включая `zero_p9_v33/*ab_counts*.npy`, которые исходно считались в порядке `ranker/hv` и переиндексированы через точную биекцию `fr_to_hv` с верификацией 2000/2000 точек) приведены к **единому порядку строк `fresh_1113`**:
- `train`: `3 151 208` лент, `246 745 836` кандидат-строк (`sum(M)`), `583 586 378` событий истории (`sum(H)`).
- `val`:   `14 423` лент, `1 389 971` кандидат-строк (`sum(M)`), `2 499 547` событий истории (`sum(H)`).
- `test`:  `28 595` лент, `2 904 806` кандидат-строк (`sum(M)`), `4 973 106` событий истории (`sum(H)`).

Ключи порядка строк лежат в `keys/{train,val,test}/`:
- `feed_id.npy` (`int32[N_feeds]`)
- `M.npy` (`int32[N_feeds]`) — число кандидатов в каждой ленте
- `H.npy` (`int32[N_feeds]`) — число событий истории в каждой ленте
- `ts.npy` (`int32[N_feeds]`) — timestamp ленты
- `c_item_id.npy` (`int32[N_cand]`) — `item_id` кандидатов (ленты идут подряд блоками длины `M[i]`, то есть `feed_id_per_row = np.repeat(feed_id, M)`).

**ВАЖНО:** `hpop/{train,val,test}_hpop.npy` индексируется по **событиям истории** (`sum(H)`), а НЕ по кандидатам (`sum(M)`). Все остальные `.npy` — по кандидатам (`sum(M)`), кроме `f5w/train_f5wt_world.npy` и `zero_p9_v33/train_prandom_fixed.npy` (по лентам `N_feeds = 3 151 208`).

## 2. Описание семейств и колонок

### `f5w/` — динамика `c_f5` в «мирах» (`22` колонки, `float16`)
Код: `vendor/source_snapshot/fresh12/zero_v3/build_f5w_4d.py` (`world_feats`).
- `train_f5wt.npy` `(246745836, 22) float16` + `train_f5wt_world.npy` `(3151208,) int32` — 4-мировой `train` (`fresh4_1118`, используется в `c36`/`c46a`/`zero_p9_v33`).
- `val_f5w.npy` `(1389971, 22) float16` — 2д `val` только (`10.81%` строк с будущим показом).
- `val_f5w_hmatch.npy` `(1389971, 22) float16` — точный горизонт `hmatch` (`10.42%`, `seed=20261204`, согласован с `avito_c51a_1204` и `avito_latest_1206`).
- `val_f5w_4d.npy` `(1389971, 22) float16` — 2д `val` + 2д `test` (0 кликов `test`), `span_after` (col 10) и `run_left` (col 17) обрезаны к max `train_f5wt`.
- `test_f5w.npy` `(2904806, 22) float16` — исходный 4д `test` (`fresh_1113`).
- `test_f5w_4d.npy` `(2904806, 22) float16` — то же с клиппингом `col 10` и `col 17` к max `train_f5wt` (используется в `zero_p9_v33`).

Колонки `f5w` (0..18: `sign(x)*log1p(|x|)` после масштаба `×20` для `d_*`/`rel_*` и `/3600` для `dt_*`/`span_*`/`run_*`; 19..21: бинарные флаги):
0: `d_next`, 1: `dt_next`, 2: `d_prev`, 3: `dt_prev`, 4: `d_next2`, 5: `d_fmax`, 6: `d_fmin`, 7: `n_after`, 8: `n_before`, 9: `n_same_ts`, 10: `span_after`, 11: `d_nextrun`, 12: `dt_nextrun`, 13: `d_nextrun2`, 14: `dt_nextrun2`, 15: `d_prevrun`, 16: `run_age`, 17: `run_left`, 18: `rel_nextrun`, 19: `has_next`, 20: `has_prev`, 21: `has_nextrun`.

### `ist2c/` — каузальные статистики товара (`6` колонок, `float16`)
Код: `fresh2_1117/src/ist2c.py`.
- `train_ist2c.npy`, `val_ist2c.npy`, `test_ist2c.npy` (`(N, 6) float16`).
- `val_ist2_k3.npy`, `test_ist2_k3.npy` (`(N, 6) float16`, `K=3` версия для `ens_k3`).
Колонки: 0: `log1p(n_impr)`, 1: `log1p(n_clicks)`, 2: `(clicks+1)/(exp_clicks+1)`, 3: `20*(clicks+0.5)/(n_impr+25)`, 4..5: историческая популярность/частота из `ist2`.
*Примечание:* в ветке `zero_p9_v33` `ist2c` намеренно НЕ используется (заменён на `ab_counts` `ab_all23`).

### `covis2/` — оконная ко-визитация `+-3` по корпусу историй (`8` колонок, `float16`)
Код: `fresh_1113/src/covis2.py`.
- `train_covis2.npy`, `val_covis2.npy`, `test_covis2.npy` (`(N, 8) float16`).
- `val_covis2_k3.npy`, `test_covis2_k3.npy` (`(N, 8) float16`, `K=3` для `ens_k3` и `zero_p9_v33` Stage-2).
Колонки: 0..3 (`d=0`, сосед старше `h`): `[sum_cnt, n_hits, sum(log1p(cnt)*0.9^pos), sum_cnt_top5]`; 4..7 (`d=1`, сосед новее `h`): те же 4 агрегата.

### `hpop/` — бакет популярности событий истории (`uint8`, длина = `sum(H)`)
Код: `fresh5_1118/src/mk_hpop.py`.
- `train_hpop.npy` `(583586378,) uint8`, `val_hpop.npy` `(2499547,) uint8`, `test_hpop.npy` `(4973106,) uint8`.
Значения `0..19`: `0` = нет токена, иначе `min(floor(log2(1 + count_in_history_corpus)), 18) + 1`.

### `cf/` — item-to-history collaborative filtering (`16` колонок `train`, `17` `val/test`)
- `train_cf.npy` `(246745836, 16) float16`
- `val_cf.npy` `(1389971, 17) float32`, `test_cf.npy` `(2904806, 17) float32`
- `val_cf_k3.npy`, `test_cf_k3.npy` (`(N, 17) float32`, `K=3`)
- **ВАЖНО:** в `val`/`test` 17-я колонка (`col 16`) = `cf_own`; для совпадения с `train_cf.npy` брать **`[:, :16]`**!
Колонки (`cf_names.json`): `["cf_sumP", "cf_maxP", "cf_nnz", "cf_sumcos", "cf_maxcos", "cf_top3cos", "cf_sumcond", "cf_maxcond", "cf_wcos", "cf_cos_l10", "cf_cos_rec", "cf_cos_search", "cf_cos_contact", "cf_lognX", "cf_argmax", "cf_meancos", "cf_own"]`.

### `zero_p9_v33/` — новые фичи ветки `zero_p9_v33` / `c51b` (`0.404240` LB)
1. **`ab_counts` (главная фича `zero_p9_v33`, 24 колонки `float16`, приведены к порядку `fresh_1113`!):**
   - `train_ab_counts.npy` `(246745836, 24) float16` (строго каузальный A/B user-split: половина A читает таблицу B, половина B читает таблицу A; 0% утечки по пользователю и по времени).
   - `val_ab_counts_AB.npy` `(1389971, 24) float16`, `test_ab_counts_AB.npy` `(2904806, 24) float16` (объединённая half-scaled таблица A+B).
   - **ВАЖНО:** в `zero_p9_v33` используются **`23` колонки (`ab_all23`)** = все кроме `col 22` (`h_to_cand_ratio`), т.е. `cols = [0..21, 23]`!
   - Колонки 0..23 (`build_ab_counts.py`):
     `0: has_cand, 1: log_imp_12d, 2: log_clk_12d, 3: ctr_s20_dev, 4: ctr_s100_dev, 5: pos_adj_ctr_dev, 6: mean_log_pos_dev, 7: top10_rate_dev, 8: cand_recency, 9: cand_recent3d_share, 10: cand_days_frac, 11: cand_f5_delta, 12: cand_imp_velocity, 13: has_hist, 14: log_h_feeds_12d, 15: log_h_events_12d, 16: log_h_et1_12d, 17: log_h_et2_12d, 18: log_h_et3_12d, 19: log_h_deep_12d, 20: h_touches_per_user, 21: h_deep_ratio, 22: h_to_cand_ratio [DROP in ab_all23], 23: h_recent3d_share`.
2. **`prev2t` (`14` колонок `float16`):** `train_prev2t.npy`, `val_prev2t.npy`, `test_prev2t.npy` (`prev2_names.json`).
3. **`multigap` (`3` колонки `float16`):** `train_multigap.npy`, `val_multigap.npy`, `test_multigap.npy`.
4. **`classic41` (`41` колонка `float16`, `0% ist2c`):** `concat([cf[:, :16], covis2[:, :8], prev2t[:, :14], multigap[:, :3]])` с `nan_to_num` и `clip(-50, 50)`:
   - Готовые матрицы для eval: `val_classic41_k1.npy` (честный `K=1`), `val_classic41_k3.npy`, `test_classic41_k3.npy`. Для `train` склеивается из `cf/train_cf.npy + covis2/train_covis2.npy + zero_p9_v33/train_prev2t.npy + zero_p9_v33/train_multigap.npy`.
5. **`train_prandom_fixed.npy`** (`(3151208,)`): исправленная метка режима показа `p_random` (устранён дефект на коротких лентах `M < 50`).

## 3. Права и контрольный манифест
Полный список всех файлов с `shape`, `dtype` и размером в байтах — в `manifest.json`. Права выставлены `chmod -R a+rX`.
