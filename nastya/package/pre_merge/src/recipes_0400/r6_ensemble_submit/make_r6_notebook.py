from __future__ import annotations

import sys
from pathlib import Path

from recipes_0400.common.colab_utils import write_colab_notebook


def main(out_dir: str):
    write_colab_notebook(
        Path(out_dir) / 'r6_ensemble_submit.ipynb',
        title='Рецепт 6 — Финальная сборка, Судья 6 половин J(w) и Private-Shield',
        description_md=(
            'Сборка всех 5 семейств в два финальных сабмита для двух слотов ODS:\n'
            '- Равное z-среднее внутри каждого семейства (0 свободных параметров)\n'
            '- Честный подбор симплекс-весов по 6 пользовательским половинам по $J(w) = 0.25\\cdot\\text{pub}_{k4} + 0.55\\cdot\\text{priv}_{k7} + 0.20\\cdot\\text{x2off}_{k7}$\n'
            '- Проверка `Tail-Sensitive Softmax Opinion Pool`, правило пересечения историй для анонимов (`user_id==0`) и 5-fold user-OOF `val` калибратор (включается только при честном OOF-приросте)\n'
            '- **Финал №1 (`final1_balanced_leader.parquet`)** + **Финал №2 (`final2_private_shield.parquet`)** с жёсткой проверкой `float32`, `isfinite`, **0 ничьих** и ключей `sample_submission.parquet`.'
        ),
        kit_name='r6_kit',
        driver_script='colab_r6.sh',
        env_exports='export R6_ANON_LEAK=1 R6_VAL_OOF_CAL=1',
        run_tag='r6_final',
        channel='r6',
        gpu_type='T4',
    )


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'recipes_0400/r6_ensemble_submit/build')
