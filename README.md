# cian-team-avitomlcup2026 — решение команды `cian`, Avito ML Cup 2026 (ранжирование лент, NDCG)

Команда: **Александр Красных (Саша)**, **Кирилл Сергеев (Кирилл)**, **Анастасия Кузнецова (Настя)**. Итог — **3-е место Private LB**.

| Финальный файл | Public LB |  md5 |
|---|---|---|
| `SUB3_NO_XT_LPM15_PE5_exactleak.parquet` | **0.4048761768** | `a67603734b7f2d2d12542b256f066ef5` |
| `SUB2A_m1a_3auth_KP06_Nf045_c51b045_exactleak.parquet` | 0.4047991546 | `ff748150fd2c83edc3c89e3e7f15c34c` |
| `m1a_3pil_c46_zp9_sA11.parquet` (база обоих) | 0.4045175437 | `9f738f030ae1bc590a0555d7e9300620` |

Этот репозиторий — **код**: подготовка данных, обучение всех моделей, сборка блоков и двух финальных файлов, скрипты проверки,
раздельно по участникам (`sasha/`, `kirill/`, `nastya/`) и общий слой сборки (`team_stack/`).
**Артефакты** (предсказания моделей, веса, отправленные файлы, кэши признаков; ≈ 21 ГБ) в git не входят — они лежат в
хранилище артефактов (раздел 3), на которое указывает переменная `ARTIFACTS_ROOT`. Все скрипты этого репозитория читают
артефакты оттуда и пишут результаты в `_repro_out/`.

---

## 1. Из чего состоят сабмиты

`z(x)` — z-оценка внутри ленты (std по совокупности, `sd < 1e-9 → 1`); `sm(x)` — softmax внутри ленты от `1.5·x`.

```
M1A_pre = z(0.28·z(c46a_main)  + 0.30·z(zero_p9_v33)  + 0.42·z(ALL11_PRELEAK))
            └─ Кирилл              └─ Кирилл              └─ Саша
m1a     = M1A_pre + правила утечек Саши (fp_uid / fn_uid / link_c20 по сырым val+test) → ранги            [team_stack/m1a]
M1A_eqm = значения M1A_pre, переставленные в порядок m1a

KP      = z( z(z(KFEAT59_5x) + z(KFEAT59_9x) + z(KFEAT59_top6)) + z(PE4) )                     — Саша (+ признаки Кирилла)
SUB2A   = M1A_eqm + 0.060·KP + 0.045·z(N_final) + 0.045·z(c51b_fut116)                         — Настя / Кирилл

p_mix   = 0.245·sm(z c46a_main) + 0.262·sm(z zero_p9_v33) + 0.367·sm(z ALL11_PRELEAK)
        + 0.052·sm(KP) + 0.039·sm(z N_final) + 0.035·sm(z c51b_fut116)
LPM15   = z(log max(p_mix, 1e-12))
SUB3_NO_XT = 0.90·(SUB2A + 0.015·z(PE5_2seed)) + 0.10·LPM15

Обе формулы → ранг внутри ленты (ничьи — по m1a); на 117 лентах-утечках (116 лент fut116 Кирилла + 1 лента, где ранги m1a
отличаются от рангов M1A_pre на ≥ 2 места) ранги m1a сохраняются как есть (13 255 строк); score = M + 1 − rank (float32),
порядок строк — как в файле m1a.
```

| Блок | Автор | Что это | Код | Артефакт (относительно `ARTIFACTS_ROOT`) |
|---|---|---|---|---|
| `c46a_main` | Кирилл | `c36_main + 0.06·z(ens_k3)`; `c36_main = c10core + 0.18·z(g13) + 0.20·z(ppool)`, `c10core = z(anchor + mine + 0.85·f5corr + 0.04·σ·nets)` — якорь `a6_new4d_g125`, сети `fresh`, ученики `avito_ranker`, LightGBM `f5corr_pure5w`; `ens_k3` = TabR-Conv V2 + CADG V1 (дистилляция, K3-признаки) | `kirill/package/pre_merge/` (`avito_repro`, 328 стадий от сырых данных) | `kirill/package/model_submissions/pre_merge/family_blends/c46a_main_test.parquet` |
| `zero_p9_v33` | Кирилл | среднее 9 независимых сетей: 3× TabR-Conv V3.3, 3× UNet-DCN V3, 3× PairGraph-2D V3.3 | `kirill/package/pre_merge/src/` | `.../family_blends/zero_p9_v33_test.parquet`; 9 индивидуальных — `.../individual_models/` |
| `c51b_fut116` | Кирилл | соло-финал Кирилла (Public 0.4042397): `0.55·z(c46a) + 0.45·z(zero_p9)`, на 116 лентах fut116 — `c46a` | `kirill/package/post_merge/src/export/share_c51b.py` | `.../full_solo_submissions/c51b_warmC_p9_v33_a45_fut116.parquet` |
| `rule_future_feed` (fut116) | Кирилл | 116 лент test с известными будущими кликами (13 081 строк) | `kirill/package/pre_merge/src/` | `.../family_blends/rule_future_feed_test.parquet` |
| `ALL11_PRELEAK` | Саша | соло-стек Саши до правил утечек: ноябрьская основа (20 X2-сетей + M1 + covis + cold-hist + 5 V6-блоков + v2_08) + `2·z(V7N3) + 14·z(F_CUR) + 0.25·z(F7L1x3) + 4.9·z(ALL11_3FAM)` | `sasha/package/pre_merge/src/stack/`, `sasha/november_foundation/rebuild_preleak.sh` | `sasha/package/model_submissions/pre_merge/full_solo_submissions/sasha_FULL_ALL11_w490_PRELEAK_test.parquet` |
| `KFEAT59_{5x,9x,top6}` | Саша (+ признаки Кирилла) | 9 сетей PairEdge-V4 с 59 кросс-признаками Кирилла (`f5w`, `covis2`, `ist2c`, `ab_counts`) | `sasha/package/post_merge/src/train/` | `sasha/package/model_submissions/post_merge/family_blends/` |
| `PE4`, `PE5_2seed` | Саша | PairEdge-V4 (4 сида), PairEdge-V5 (2 сида) | `sasha/package/pre_merge/src/train/cup3_v6x_pe*.py` | `sasha/package/model_submissions/pre_merge/family_blends/` |
| `N_final` | Настя | стекер final6 (остаточная линейная модель `ResidualGateNet`, ListNet top-64, 5 фолдов) над 18 моделями: ансамбль №96 (b96), f5t2, E10/E11, LN, E8-ns, сети рецептов r1/r2/r3/v2, HSTU; обучен на командных фолдах | `nastya/package/post_merge/src/stack/n_final/`, `nastya/package/pre_merge/best-solution/` | `nastya/package/model_submissions/post_merge/team_delivery/final_test.parquet` |

Вне формулы: `x_t` / `x_mu` (prodassess) в эти два файла **не входят** (`NO_XT`).

---

## 2. Структура репозитория

```
README.md                     этот файл
PATHS.md                      соглашения о путях и переменных окружения
.gitignore                    веса, предсказания, данные, логи, архивы, чекпойнты — не коммитятся
reproduce.sh                  все проверки одной командой (раздел 4)
requirements.txt              версии пакетов проверок
team_stack/                   общий слой сборки
  build_final_submissions.py    SUB2A и SUB3_NO_XT из блоков (строки исходных сборщиков 08.12)
  compare_submission.py         сверка пересобранного файла с отправленным (md5, порядок строк, скоры)
  m1a/                          сборка m1a скриптом Кирилла (изменены только пути: PATCH_vs_original.diff)
sasha/
  package/                    пакет Саши: pre_merge/ (подготовка данных, обучение сетей V6/V7/X2/PE, стек ALL11), post_merge/
                              (KFEAT59, PE5, сборка командных файлов), scripts/verify_and_rebuild_all.py, README/REPRODUCE
  november_foundation/        точная пересборка ALL11_PRELEAK; код ноябрьских блоков (avito_cup_v2 / v6 / v7)
kirill/
  package/                    пакет Кирилла: pre_merge/ (avito_repro — 328 стадий от сырых данных до c46a / zero_p9, конфиги),
                              post_merge/ (экспорт c51b, командные стеки), scripts/verify_stack.py, README/REPRODUCE
  exports_1206/               описания и манифесты поставок команде (avito_latest_1206, avito_feats_1206), журналы декабрьского прогона
nastya/
  package/                    пакет Насти: pre_merge/ (best-solution — стекер final6 и код обучения 18 моделей; main_branch — члены
                              №96, форма №89, слой FM, экспорт b96; src/{recipes_0400,alt_research,avito_ranker*,export_b96,ln}),
                              post_merge/ (сборка N_final), research/ (PRISM, монетизация), scripts/, README/EXPERIMENTS/REPRODUCE
```

Подробности по каждому участнику: `sasha/package/README.md`, `kirill/package/README.md`, `nastya/package/README.md`
(идея → реализация → результат; пути — относительные от корня репозитория, артефакты — через `$ARTIFACTS_ROOT`, см. `PATHS.md`).

---

## 3. Артефакты и окружение

**Хранилище артефактов** — та же структура папок, что и репозиторий, плюс бинарные файлы:
`$ARTIFACTS_ROOT/submissions/` (три отправленных файла + `MD5.txt`), `*/package/model_submissions/` (предсказания всех моделей
на val/test), `*/package/weights/` (`.pt`, LightGBM), `sasha/november_foundation/{runs,december_stack_float64,freeze_1112}`,
`nastya/package/pre_merge/best-solution/inputs/` (скоры 18 моделей, store), `nastya/package/pre_merge/main_branch/hack/artifacts*`.
Эталон — архивный репозиторий команды (родительская папка этого репозитория; md5 всех его файлов — `../MANIFEST.md5`).
Чтобы воспроизвести на другой машине: скопировать хранилище целиком (≈ 21 ГБ) и задать `ARTIFACTS_ROOT=<его корень>`.

| Переменная | Что это | По умолчанию |
|---|---|---|
| `ARTIFACTS_ROOT` | корень хранилища артефактов | `..` |
| `AVITO_RAW` | данные соревнования (датасет организаторов): `train/`, `val/`, `test/`, `sample_submission.parquet`; в хранилище не входят — положить или подлинковать | `data/competition` |
| `PY` | основной интерпретатор (единый venv из `requirements.txt`: `numpy==1.26.4`, `polars==1.14.0`, `click`, `scipy==1.17.1`, `torch==2.6.0`, `pandas`, `pyarrow`); с `polars==1.14.0` parquet побайтно совпадает с отправленными файлами | `python3` |
| `PY_TORCH` | интерпретатор для `N_final` и `b96` (по умолчанию тот же единый venv) | `python3` |
| `PY_ARROW` | интерпретатор для сборки `m1a` и проверки Кирилла (по умолчанию тот же единый venv; также протестировано на альтернативном окружении `numpy 2.4 / pandas 3.1 / pyarrow 26 / polars 2.2`) | `python3` |

Python 3.11, Linux x86_64, CPU (проверено на JupyterHub команды). Полный список — `requirements.txt`; остальные соглашения о путях — `PATHS.md`.
Обучение моделей — GPU (H100 / A100 / Colab); команды, конфиги и требования — в пакетах участников.

---

## 4. Как воспроизвести

```bash
export ARTIFACTS_ROOT=..                 # хранилище артефактов (по умолчанию — родительская папка репозитория)
export AVITO_RAW=data/competition        # данные соревнования
export PY=python3 PY_TORCH=python3 PY_ARROW=python3   # интерпретаторы с пакетами из раздела 3
bash reproduce.sh final      # SUB2A и SUB3_NO_XT из блоков авторов → сверка md5 с отправленными (≈ 1 мин)
bash reproduce.sh all        # + пересборка блоков: Саша, Кирилл, ALL11_PRELEAK, m1a, N_final, b96 и цепочка из пересобранных блоков (≈ 15 мин)
```

Уровни воспроизведения:

1. **Сабмиты из блоков** — `team_stack/build_final_submissions.py` (`reproduce.sh final`): md5 равны отправленным.
2. **Блоки из предсказаний моделей** — m1a (`team_stack/m1a`), ALL11_PRELEAK (`sasha/november_foundation`), N_final
   (`nastya/package/post_merge/src/stack/n_final`), семейные блоки Саши из 45 индивидуальных моделей
   (`sasha/package/scripts/verify_and_rebuild_all.py`), `zero_p9_v33` / `c46a` / `c51b_fut116` Кирилла из индивидуальных моделей
   (`kirill/package/scripts/verify_stack.py`), `b96` из скоров членов №96 (`nastya/package/pre_merge/main_branch/run_export_b96.sh`).
3. **Модели из весов / обучение с нуля** — `sasha/package/REPRODUCE.md` (42 `.pt`: инференс и обучение),
   `kirill/package/REPRODUCE.md` (328 стадий от сырых данных), `nastya/package/REPRODUCE.md` (`reproduce_solution.sh`).
   Обучение нейросетей на GPU побитово не повторяется (bf16 / TF32, многопоточные загрузчики); воспроизводимость сабмитов
   опирается на сохранённые предсказания моделей.

---

## 5. Что проверено (на хранилище-эталоне, JupyterHub, CPU)

| # | Что | Как | Результат |
|---|---|---|---|
| 1 | SUB2A и SUB3_NO_XT из блоков | `reproduce.sh final` | **md5 равны отправленным** (`ff748150…`, `a6760373…`) |
| 2 | Семейные блоки Саши из 45 индивидуальных моделей | `reproduce.sh sasha` | \|Δ\| ≤ 7.2e-7; md5 42 `.pt`; SUB2A / SUB3_NO_XT — md5 равны |
| 3 | Блоки Кирилла из индивидуальных моделей | `reproduce.sh kirill` | md5 67/67 весов; `zero_p9_v33` (\|Δ\| 4.1e-7), `ens_k3` (2.7e-6) → `c46a` → `c51b_fut116` (4.8e-7); граф 328 стадий без висящих входов |
| 4 | `ALL11_PRELEAK` / `ALL11_FINAL` Саши | `reproduce.sh preleak` | **md5 равны** (`e2a1bc30…`, `b9849660…`) |
| 5 | m1a | `reproduce.sh m1a` | все 2 904 806 скоров равны, порядок строк тот же; md5 файла иной только из-за версии писателя parquet |
| 6 | N_final Насти | `reproduce.sh n_final` | NDCG val равны журналу 06.12 (0.403535 / 0.402963 / 0.402915); порядок кандидатов совпал во всех 28 595 лентах test; скоры отличаются ≤ 0.019 (torch / платформа) |
| 7 | `b96` (вход стекера) из скоров членов №96 | `reproduce.sh b96` | `s`, `zform`, `zm5`, `zm6`, `rank89` побайтно равны; `fm`, `mean` ≤ 2.7e-15 (LightGBM) |
| 8 | Сабмиты из пересобранных блоков (4, 5, 6) | `reproduce.sh chain` | **md5 SUB2A и SUB3_NO_XT равны отправленным** |
| 9 | Сабмиты от индивидуальных моделей Саши | `ALL11_3FAM`, `F7V2V3top3x4` из float32-предсказаний (\|Δ\| ≤ 9.3e-8) → PRELEAK → m1a → сабмиты | порядок тот же во всех лентах на каждом шаге, **md5 равны** |

---

## 6. Ограничения

1. **Сырые данные соревнования** и **хранилище артефактов** в git не входят (размер, лицензия датасета).
2. **Признаки Кирилла `avito_feats_1206`** (47 ГБ) в хранилище не копировались: они генерируются кодом `kirill/package/pre_merge`
   (генераторы сверены с боевыми кэшами, `max_diff = 0.0`); описание и манифест — `kirill/exports_1206/avito_feats_1206/`.
3. **Исходный скрипт SUB3_NO_XT** (08.12 20:41) не сохранился; формула взята из `sasha/package/README.md` и
   `sasha/package/post_merge/src/stack/build_podium_submissions.py`, подтверждена побайтной пересборкой (проверки 1, 8, 9).
4. **Глубина точного воспроизведения:** Саша — блоки из предсказаний 45 моделей и 20 ноябрьских сетей, модели из 42 `.pt`;
   Кирилл — блоки от `c46a = c36_main + 0.06·z(ens_k3)` (`c36_main` — готовым блоком; часть весов `c36` утрачена, 6 из 9 весов
   `zero_p9` — на Google Drive); Настя — N_final из скоров 18 моделей и `b96` из скоров членов №96; веса 15 из 18 входов стекера
   (утеряны `e11j82`, `r1_xdec_s82`, бустеры `f5t2`). Подробно — `*/package/WEIGHTS_AND_REPRODUCIBILITY.md`.
5. **В эти два сабмита не входят:** `x_t` / `x_mu` (prodassess), правило anonlink, варианты SUB1 / SUB2 / SUB3 / SUB4 / SUB5,
   кросс-модели Кирилла, библиотека моделей `avito_models_nastya`.
6. В документации описаны архитектура, подходы, воспроизводимость и экспериментальные результаты; внешние ссылки относятся
   к научной литературе и явно указанным открытым зависимостям.
