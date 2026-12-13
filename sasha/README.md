# Саша (Александр Красных) — часть решения

## Что входит в финальные сабмиты

| Блок | Вес | Состав |
|---|---|---|
| `sasha_FULL_ALL11_w490_PRELEAK_test` | 42 % в `M1A_pre` (база m1a), 36.7 % в `LPM15` | соло-стек Саши до правил утечек (Public его версии с правилами `ALL9_w420` — 0.4034679) |
| `KP` = z(z(z(KFEAT59_5x) + z(KFEAT59_9x) + z(KFEAT59_top6)) + z(PE4)) | 0.060 в SUB2A / SUB3_NO_XT, 5.2 % в `LPM15` | 9 сетей PairEdge-V4-KFEAT59 (s2501–s2509, признаки Кирилла) + PE4 |
| `PE5_2seed` | 0.015 (×0.90) в SUB3_NO_XT | PairEdge-V5, сиды s1701, s1702 |
| правила утечек `leak_sub.py` + `leak_link_sub.py --w 0` | в m1a | fp_uid / fn_uid / link_c20 по сырым val+test; в `team_stack/m1a` повторены построчно и сверены с `ALL11/ALL9_FINAL` (0 отличий) |
| сборщики финальных сабмитов | — | `team_stack/build_final_submissions.py`, `package/post_merge/src/stack/build_podium_submissions.py` |

`ALL11_PRELEAK` (из `package/pre_merge/scripts/build_all11_pe6_w490_sub.sh`, шаг 2, `build_x2_file_ext.py`):

```
0.56·mean z(18 сетей sF@x2trt2) + 0.20·mean z(B_U1__x2trt2n0, U1_e6s0__x2trt2n0)        ноябрьские X2-сети (score_test.npy)
+ 0.67·M1 (поправка corr_test) + 1.005·[товар только в историях] + 1.675·covis_lift + 1e-7·шум(seed 0)
+ 0.30·z(v2_08_groups) + 0.80·z(V6U10) + 0.25·z(V6G6) + 1.75·z(V6K16) + 0.50·z(V6RS2) + 0.30·z(V6CB1)   ноябрьские блоки
+ 2.00·z(V7N3) + 14.0·z(F7V2V3top3x4) + 0.25·z(F7L1x3) + 4.90·z(ALL11_3FAM)                         декабрьские блоки
F7V2V3top3x4 = z(12·z F7e + 3·z V2 + 4·z V3top3) (= F_CUR); ALL11_3FAM = z(0.55·PE6 + 0.27·CUNET3 + 0.18·PARETO2)
```

## Папки

- `package/` — основной пакет решения (`pre_merge/`, `post_merge/`, `scripts/`).
  Описание — `package/README.md`, `REPRODUCE.md`, `WEIGHTS_AND_REPRODUCIBILITY.md`, `STACK_MANIFEST.json`:
  - код подготовки данных (`pre_merge/src/prep`: cup3, pop6/pop14, X2(37), CF18/24), обучения (`pre_merge/src/train*`,
    `post_merge/src/train`), стека (`pre_merge/src/stack`), скрипты запуска и конфиги всех моделей;
  - предсказания val/test 45 моделей и семейные блоки (`model_submissions/`), 42 чекпойнта `.pt` (`weights/`);
  - `model_submissions/post_merge/team_external_blocks/` — копии блоков Кирилла и Насти (md5 равны оригиналам).
- `november_foundation/` — **добавлено при объединении**, чтобы `ALL11_PRELEAK` пересобирался побайтно:
  - `runs/<сеть>/ft5/score_test.npy` — 20 ноябрьских X2-сетей (из `sasha/avito_cup/FREEZE_1112/b5_inputs/runs`);
  - `december_stack_float64/` — исходные float64-файлы декабрьских блоков из `sasha/avito_cup_gemini/stack`
    (семейные блоки в `package/` — их float32-копии: |Δ| ≤ 5e-7, порядок в 2–3 лентах из 28 595 иной);
  - `freeze_1112/` — манифест ноябрьской заморозки, `repro_b5.sh`, архивы кода ноябрьских сетей (`code/*.tar.gz`, md5 в `code/MD5.txt`),
    базовый файл сравнения `final_dC_wide_x2m3_f5_m1k01_leak_link20.parquet`;
  - `rebuild_preleak.sh` — пересборка: неизменённые `build_x2_file_ext.py`, `leak_sub.py`, `leak_link_sub.py` в дереве ссылок.

## Пересборка

```bash
bash ../reproduce.sh sasha      # семейные блоки из 45 моделей + md5 42 .pt + SUB2A / SUB3_NO_XT (проверка Саши)
bash ../reproduce.sh preleak    # ALL11_PRELEAK и ALL11_FINAL из ноябрьской основы и декабрьских блоков
```

Обучение и инференс из весов — `package/REPRODUCE.md` (H100, ~1.5–2.5 ч на модель). Без `.pt` остались только 24 ранние
ноябрьские сети V6 (есть их `val_zs`/`test_zs`, вес < 3.5 %), см. `package/WEIGHTS_AND_REPRODUCIBILITY.md`.
