# Экспорт ансамбля b96

`run_export_b96.sh` формирует `b96parts` из сохранённых скоров членов ансамбля, формы №89 и слоя FM:

```text
b96 = 0.25 · zform + 0.75 · z((1 + w0) · zm5 + fm)
```

`zm5` — среднее пяти нормированных выходов моделей; `zform` — нормированный ранг формы №89; `fm` — слой более поздних показов товара. Public NDCG ансамбля: 0.3969356.

```bash
AVITO_RAW=data/competition PY=python3 \
  bash nastya/package/pre_merge/main_branch/run_export_b96.sh <out_dir>
```

Контрольные суммы экспорта проверяются для `s`, `zform`, `zm5`, `zm6` и `rank89`.
