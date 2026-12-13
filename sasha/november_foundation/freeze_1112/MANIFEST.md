# FREEZE_1112 — заморозка наработок Avito ML Cup 2026 (12.11.2026)

База и финал — **B5** = `final_B4_CV05_f5_leak_link20.parquet`, md5 `b7a0be8fe51dcaf47c0f173749a07c86`, public **0,3889050748**.
Всё ниже — на шаре `$SASHA_STORE/avito_cup/` (дальше — `SH/`). Каталоги, помеченные «только чтение», закрыты `chmod -R a-w`.

## 1. Как собрать B5 (проверено 12.11 на kek: побайтно b7a0be8f)

```bash
bash SH/FREEZE_1112/repro_b5.sh ./tmp/akr_repro      # ≈ 2 мин; печатает md5 итога — ожидание b7a0be8fe51dcaf47c0f173749a07c86
```

Сценарий распаковывает код из `FREEZE_1112/code/kek_code.tar.gz` (avito_cup/cup, build_x2_file e50ba184) в отдельное дерево,
связывает входы из `FREEZE_1112/b5_inputs/` и `SH/data/competition` и запускает:

```
build_x2_file.py --name B5REPRO --g 0.0800:lgb --g 0.1600:aF@x2trt2 --g 0.5600:sF@x2trt2 --g 0.20:B_U1__x2trt2n0+U1_e6s0__x2trt2n0 \
  --m1k 0.1 --f5-k 0 --cold-hist 0.3 --covis-lift 0.5 --covis-test FREEZE_1112/b5_inputs/covis/covis_test_w10_h256.parquet
```

Состав: 0,08 · LGB (lgb_big_bi K25) + 0,16 · среднее z пяти aF@x2trt2 + 0,56 · среднее z 18 sF@x2trt2 + 0,20 · пара U
[B_U1 n0 (x2pre 96 000 × 2, H100) + U1_e6s0 (x2pre 32 000 × 6, gpu2)]; затем 0,1 · поправка M1 (out/m1/corr_test), сдвиг 0,3 для объявлений
«нет в train, есть в историях», 0,5 · covis_lift (ко-визиты), правило утечки (leak_sub.py) и развязка (leak_link_sub.py --w 0).
Промежуточные: `B4_CV05_f5.parquet` 2aa1f82f…, `B4_CV05_f5_leak.parquet` bf1c79e6….
Окружение: python 3.10, polars 1.14.0, numpy 2.2.6 (kek: ./avito_cup/.venv и ./venv114).

## 2. Как оценить B5 на val (проверено 12.11: числа совпали)

В том же дереве (`HOME=./tmp/akr_repro`, `cd ./tmp/akr_repro/avito_cup`):

```
PYTHONPATH=cup python cup/recipe_eval.py --rec "B5=x2trt2,x2trt2,0,0,,,,0.20:B_U1@x2trt2n0+U1_e6s0@x2trt2n0,0.2,,0.5" \
  --rec "XF5=x2trt2,x2trt2,0,0,,,,,0.2,,0.5" --cmp B5-XF5 --out out_eval_b5.json
```

Ожидание (nDCG): всё nat 0,399796 / th 0,399589; fwd50 nat 0,401566 / th 0,400117; fwd70 nat 0,402092. B5 − XF5 на fwd50 nat +0,00259 (P 0,999).
Прибор: fwd50 nat (обучение на ранних 50 % лент val, оценка поздних). Срезы «всё nat» и fwd70 за 12.11 трижды разошлись с public по знаку.

## 3. Содержимое FREEZE_1112

| путь | что | сумма |
|---|---|---|
| `repro_b5.sh` | сборка B5 из заморозки | md5 f09e4057… |
| `b5_inputs/` | всё для сборки и оценки B5 в тех же относительных путях, что kek ./avito_cup: `runs/<член>{__x2trt2,__x2trt2th}/ft5` (5 aF + 18 sF), `runs/{B_U1,U1_e6s0}__x2trt2n0{,th}/ft5`, базовые `runs/<член>/ft5` (23), плечи `out/akr_a2/tw/runs/…/tw`, `out/akr_a2/{settf,tw/tw,lgb_fwd*.npy}`, `out/{valfinal,f5fut,m1,leakbase}`, `out/train_items.parquet`, `lgb_oof/`, `covis/covis_{val,test}_w10_h256.parquet`, `submissions/` (B5 и промежуточные, база сравнения final_dC_wide_x2m3_f5_m1k01_leak_link20 5ffb6d74) | `b5_inputs/MD5.txt` — 673 файла, 4,4 ГБ, сверены с kek |
| `code/` | архивы кода: `kek_code.tar.gz` (kek ./avito_cup/cup, ./rebuild_1111, сценарии заморозки), `kek_covis_1111_code.tar.gz` (код и логи ./covis_1111), `gpu2_cupw_code.tar.gz` (gpu2 ./cupw/cup + сценарии и логи ./cupw/b), `mac_code.tar.gz` (Mac: cup, report/ops_1109, fix, notify), `mac_scratch_scripts.tar.gz` (сценарии сессии 12.11) | `code/MD5.txt` |
| `kek_mirror/` | зеркало kek — всё, чего нет на шаре: ./avito_cup/{runs,out,submissions,logs,lgb_oof,calib_arms}, ./covis_1111 (кроме up/emb/train_fix.memmap — она в data/competition/train/item_embeddings_fixed), ./rebuild_1111, ./tmp/akr_cup/{covis,t6}; ссылки сохранены как ссылки | `kek_mirror/MD5.txt` — 6013 файлов, 44 ГБ, каждый сверен с kek (расхождений 0) |

Ключевые суммы входов: LGB test `out/valfinal/test_lgb_big_bi__rf0.7_lr0.02_l31_K25.parquet` 3028015d; LGB OOF d0525c45; M1 corr_test 3e2ef785,
corr_val 2773d850, corr_val_th 437d3167; f5 test_term 415e838a; train_items 6f37be6e; covis test 48b457cd, val 82c92523;
B_U1 n0 score_test b6af5327; U1_e6s0 score_test d34d7208; leakbase b5 1b82dd17, keys 430e851a.

## 4. Остальная шара

| путь | что | доступ |
|---|---|---|
| `data/` | сырые данные организаторов + исправная таблица эмбеддингов train частями; `data/README_RAW.md`, `data/CHECKSUMS_1112.tsv` | только чтение |
| `KEEP_B_U1n0_B5/` | единственный экземпляр члена B_U1 n0: веса x2pre d8824edc, ft5 / ft5th (с score_test), плечи tw / twth | только чтение |
| `subs/` | файлы сабмитов: `avito_subs/` и `avito_subs/cand_1110/` (кандидаты и диагностики с NOTE_*, MD5.txt) | только чтение |
| `runs_ssl_1109/night/` | ночь 1 на H100: сети B_U0 / B_U1 / … (model.pt, args.json; B_U1 b47139b9), веса x2pre (`pre/B_U1_x2trt2.pt` d8824edc), выходы x2ft, логи | только чтение |
| `runs_ssl_1109/night2/` | ночь 2 и линии 10–12.11: сети s90–s92, линии B / F / H / T (в т. ч. `lineB/U1_e6s0/x2pre_e6s0.pt` 5b0e23a2 — веса второго члена пары U), `status_kek.txt` (журнал kek до 12.11 17:00) | только чтение |
| `x2/` | входы x2pre: `x2train_d11_13_f40` (settf train + train_X2 thin; MD5.txt), прочие наборы X2 | только чтение |
| `lgb/` | LGB lgb_big_bi: модель, OOF, test (MD5.txt) | только чтение |
| `code/` | снимки кода: cup_20261109.tar, pod_1109 (сценарии и код H100), ops_1109, t4_1111, kek_rebuild_1111 | только чтение |
| `gpu2_inputs_1109/` | модели 23 сетей, X2 x2m1 / x2m1e, x2tr (MD5.txt) | только чтение |
| `xfer/` | массивы сетей settf9 / settf9L, признаки feats_v1 / feats_v1s (`xfer/big`), embfix | только чтение |
| `settf9_fixed_1112/` | **исправленный train_X settf9** (версия 06.11 с домашнего тома H100): 47 частей по 1 ГиБ, целый файл 50 336 150 672 Б, md5 `357137994945596cbd955f49efbc4875`, сборка `cat train_X.npy.part.* > train_X.npy`; в `xfer/settf9/train_X.npy.part.*` — версия ДО исправления (md5 6da27f1d…, отличаются 50 столбцов из 204: hsim_*, cos, feed_cent и их ранги) — её не использовать. Остальные массивы settf9 (meta, cat, y, off, feed, история) — `xfer/settf9/`, побайтно совпадают с томом H100; история 256 для сетей — `xfer/settf9L/`. `x2/` — X2 полного train (train_X2 3 части, целый md5 77b0ca64…), val_X2 c51b0398, test_X2 244f29cf, meta.json. MD5.txt и README.md в каталоге | только чтение |
| `native_fixed_v1/`, `runs/`, `eval_tree_1109`, `eval_tree_1109b`, `eval_tree_1111`, `gapval_1109`, `research_r3`, `audit_1102`, `codex_native_1104`, `codex_night_1106`, `home_backup_1102` | прежние входы, деревья оценки и архивы | только чтение |
| `FREEZE_1112/` | эта заморозка | только чтение (после завершения kek_mirror) |

**Дополнительные каталоги хранилища:** `out/`, `runs_ssl_1109/night3/`, `REPRO_best_solution.md`.
| B5_DA6 (слот n0 = шесть версий D512) | 8e1852ed | 0,3880408934 | −0,00086 |

Замены членов пары U закрыты. Журнал решений — `SH/NIGHT_1110_log.md`, воспроизведение и история — `SH/REPRO_best_solution.md`.

## 6. Код после заморозки (в архивах FREEZE — состояние B5)

12.11 вечером в x2pre возвращён stochastic depth явной ручкой и добавлена точная эмуляция пакетов: x2pre `--sdepth-args` (S.SDEPTH из args.json,
как x2pre 99fa49e9 до 10.11 ≈ 19:00 UTC), `--split-budget N` (пакеты строятся по --budget тем же rng, каждый режется на части ≤ N токенов,
градиенты частей с весом по лентам с кликом, один шаг на пакет, пропуски слоёв SD общие на пакет), `--pred-budget`. Без ручек путь прежний.
Версии: x2pre a3d861f8 (было 2a08fadc), settf_h21 3fd385d5 (было 33686906) — Mac `cup/`, gpu2 `./cupw/cup` (старые сохранены как *_<md5>.py).
Регрессия: x2pre с 4ec8bf4d (10.11 ≈ 19:00 UTC) обучал без SD; B_U1 n0 и U1_e6s0 из B5 — со SD.
