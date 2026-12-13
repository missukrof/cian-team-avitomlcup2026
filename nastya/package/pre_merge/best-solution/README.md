# `final6_anonlink`

| Подход | Результат |
|---|---:|
| `final6`: базовая смесь 18 скоров и обучаемый остаток `ResidualGateNet` по 27 признакам, пять фолдов по пользователю | Public NDCG 0.39924181 |
| `anonlink`: перестановка кандидатов в связанных поздних лентах | Public NDCG 0.39924181 |

База: `alt10 = z(b96) + 0.3 max(f5t2, 0) + 0.05 z(e10j80) + 0.2 [M > 120] z(e11j82)`; `final4 = alt10 + w z(r1_joint_s82)`, где `w` равен 0 при `M ≤ 40`, 0.12 при `40 < M ≤ 120`, 0.06 при `M > 120` и 0.22 для холодных лент. Итоговый скор: `z(final4) + 0.35 [лента не холодная] Δ`, где `Δ` — среднее пяти фолд-моделей. Сохранены порядок строк и разбиение ничьих `float32`.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
PY=.venv/bin/python bash run_all.sh
```

Входы: `inputs/scores/`, `inputs/store/`, `inputs/raw/`, `inputs/sample_submission.parquet` (в `ARTIFACTS_ROOT`). Код: `src/stacker/`, `src/anonlink/`, `pipeline/`. Проверка: `pipeline/verify.py`. Для обучения исходных моделей нужны данные и сохранённые признаки вне каталога.
