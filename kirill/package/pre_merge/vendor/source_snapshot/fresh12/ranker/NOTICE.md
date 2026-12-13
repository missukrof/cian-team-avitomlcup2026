# Происхождение `ranker/code`

`code/` — пакет `avito_ranker` из публичного решения участника **hivaze**:
https://github.com/hivaze/avito-personal-ranking-2026 (коммит `aeb69b7`, 20.11.2026, лицензия MIT, текст — `code/LICENSE`).
Файлы `code/` совпадают с этим коммитом побайтно, без изменений.

Как пакет использован в решении Кирилла (все использования — после публикации, с 26.11):
- ученики и учителя пакета, обученные его скриптами `04_train_member.py`, `05_build_teacher.py`, `07_finetune.py`
  по его рецептам (`l4/recipes`, производные от `code/configs/recipes`), — пулы `g13` и `ppool` в `c36`;
- учителя `c46a` (`teacher_div16`, `plight_a`) — дампы моделей пакета;
- артефакты пакета: плоский формат данных `data/flat`, метка `exploration/train_prandom.npz` (`p_random`),
  входы `ctx_*` и `it_hist_*_luo` из `feature_cache`;
- блок `TabrSinkRetrieval` в `c46a/tabr_v2_train.py`, `zero_v3/zero_v3_model.py` и `post_merge/.../cross_zero3/zero_v3_model.py`
  — адаптация `HistoryRetrieval` (`code/avito_ranker/model/blocks.py`);
- `src/covis_refresh.py` — ядро `avito_ranker.features.covisitation` с весом K.

Обёртки `l4/hv_*.py`, `hv_lib.sh` и рецепты в `l4/`, `../agy/` написаны Кириллом поверх этого пакета.
