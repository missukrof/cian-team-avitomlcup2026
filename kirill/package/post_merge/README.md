# После объединения команд (`post_merge/`, 06.12–08.12.2026)

Папка содержит **code-only** код этапа после объединения команд (Кирилл Сергеев, Александр Красных, Анастасия Кузнецова).
Соло-решение Кирилла **до объединения** (`c51b_warmC_p9_v33_a45_fut116`, Public LB **`0.4042396924`**, 328 стадий) лежит в корне репозитория (`src/avito_repro/`, `configs/`, `vendor/source_snapshot/`).

Все бинарные артефакты (скоры, сабмиты, фичи, `PRISM 16D`, сохранившиеся веса) выложены в хранилище артефактов (`$ARTIFACTS_ROOT/kirill/package/`). Контрольные суммы — в [configs/POST_MERGE_MANIFEST.json](configs/POST_MERGE_MANIFEST.json).

---

## 1. Вклад Кирилла в финальный командный стек (`SUB2A = 0.404799` → `SUB3` / `SUB4B` / `SUB5`)

1. **База всех финальных отправок команды (`M1A = 0.40451754` LB):**
   - 3-столповый pre-leak z-бленд:
     `M1A_pre = 0.28 · z(c46a_main) + 0.30 · z(zero_p9_v33) + 0.42 · z(sasha_FULL_ALL11_w490_PRELEAK)`
     + побитово сверенный post-leak `leak_sub + leak_link_sub` (`0 / 2 904 806` отличий).
   - Скрипты: `src/stack/audit_rules_parity.py`, `src/stack/eval_3pillar_val.py`, `src/stack/build_m1_m2_3pillar.py` (также `src/stack/build_m3_joint2.py` для `m3a = 0.40443139` LB).
2. **Соло-компоненты Кирилла напрямую в финальной формуле (`SUB2A..SUB5`):**
   - `c46a_main` и `zero_p9_v33` — в `M1A` и вероятностной смеси `LogProbMix(T=1.5)`.
   - `c51b_fut116` (`K_c51b`) — отдельный слагаемый вес `+0.0375..0.045 · z(K_c51b)` и `0.035` в `LPM15`.
   - Скрипты экспорта поставки `avito_latest_1206`: `src/export/share_c51b.py`, `src/export/apply_rule_future_feed.py`.
3. **Фичи Кирилла в моделях Саши (`KFEAT59` → `KP` и `V8` → `SUB5`):**
   - Поставка `avito_feats_1206` (`47 GB`: `f5w`, `ist2c`, `covis2`, `cf`, `hpop`, `zero_p9_v33/ab_counts`, `classic41`, `train_prandom_fixed`) — `test_ab_counts_AB.npy` напрямую используется в финальном стеке `SUB2A..SUB5`, а `f5w`/`ab_counts`/`ist2c`/`covis2`/`cf` вошли в Сашины `sasha_KFEAT59_*` (`KP`, вес `+0.06` в `SUB2A..SUB5`) и `V8 M3/M4`.
   - Поставка `avito_cross_feats_1206` (`11 GB`: `ab23` в порядке `fresh_1113 == cup3`): скрипт `src/export/build_ab23_cross_cache.py`.
4. **Матрица `PRISM 16D` (`avito_prism_1207`) в моделях `V8` (`SUB5B/SUB5D`):**
   - 16-мерная ортогональная проекция `P_reg` / `U_reg_128x16` из сырых `128D` эмбеддингов `train` (0% кликов `val/test`, дрейф `z_diff < 0.0086`), вошедшая во все 4 модели `v8` финального стека.
   - Скрипт: `src/export/build_and_audit_prism.py`.

---

## 2. Состав папки `post_merge/`

```text
post_merge/
├── README.md
├── configs/
│   ├── POST_MERGE_MANIFEST.json          # MD5 всех скоров, фич, PRISM и кросс-моделей на шаре
│   ├── FEATURES_MAP.md                   # Карта кросс-признаков
│   └── avito_feats_1206_manifest.json    # Манифест 59 кросс-фич
└── src/
    ├── export/
    │   ├── share_c51b.py                 # Сборка поставки c51b (hmatch 10.42%, 69 файлов, zs-варианты)
    │   ├── apply_rule_future_feed.py     # Побитовое применение правила fut116 (116 лент)
    │   ├── build_ab23_cross_cache.py     # Экспорт ab23 в порядок fresh_1113/cup3 (avito_cross_feats_1206)
    │   └── build_and_audit_prism.py      # Построение 16D проекции PRISM (avito_prism_1207)
    ├── stack/
    │   ├── audit_rules_parity.py         # Сверка leak_sub + leak_link_sub vs fut116
    │   ├── eval_3pillar_val.py           # Честная hmatch 10.42% оценка 3 столпов (5-fold user OOF)
    │   ├── build_m1_m2_3pillar.py        # Сборка m1a (0.404518 LB) и m2a_zs (0% val-FT) + PUB30 аудит
    │   └── build_m3_joint2.py            # Сборка m3a (0.404431 LB) и m3b_zs (+6% JOINT2_s1801)
    └── cross_models/                     # Завершённые 3.15M кросс-модели Кирилла (в финал не вошли; сохранены для полноты)
        ├── cross4_ab23/                  # 2× Cross-Joint-V2 + 2× Cross-PairEdge-V5 с ab23_v2 (Cross4)
        ├── cross_zero3/                  # 3× Zero V3.3 (TabR/PairGraph/UNet) + CF18+pop6 (CrossZero3)
        └── w2a_pool4/                    # 4× 5090 (PE5/Joint2/PairGraph) с f5w_4d+CF18+pop6+CIR (W2A_POOL4)
```

---

## 3. Команды воспроизведения ключевых шагов

```bash
# 1. Экспорт поставки c51b (hmatch 10.42% + 69 частей) и применение fut116:
python post_merge/src/export/share_c51b.py
python post_merge/src/export/apply_rule_future_feed.py \
    --in-parquet $SHARED/kirill/avito_latest_1206/c51b_test.parquet \
    --out-parquet work/tmp/c51b_fut116_check.parquet \
    --parts-dir $SHARED/kirill/avito_latest_1206/parts

# 2. Генерация PRISM 16D (0% кликов val/test):
python post_merge/src/export/build_and_audit_prism.py

# 3. Сборка базового командного стека M1A (0.404518 LB) и M3A (0.404431 LB):
python post_merge/src/stack/build_m1_m2_3pillar.py
python post_merge/src/stack/build_m3_joint2.py
```

*(В скриптах пути к общим данным задаются через переменную окружения `SHARED_ROOT`; при запуске на другой машине укажите нужный путь через `SHARED_ROOT`.)*
