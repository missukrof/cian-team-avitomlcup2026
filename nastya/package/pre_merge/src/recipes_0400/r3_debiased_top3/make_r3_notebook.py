from __future__ import annotations

import sys
from pathlib import Path

from recipes_0400.common.colab_utils import write_colab_notebook

ARMS = [
    ('r3_ctrl_s82', 'control', 82, 'r3c'),
    ('r3_debiased_s82', 'debiased', 82, 'r3a'),
    ('r3_dbn_s83', 'dbn_debiased', 83, 'r3b'),
    ('r3_debiased_s84', 'debiased', 84, 'r3d'),
]


def main(out_dir: str):
    out = Path(out_dir)
    for tag, mode, seed, ch in ARMS:
        write_colab_notebook(
            out / f'{tag}.ipynb',
            title=f'Рецепт 3 — Counterfactual Debiased Ranker ({tag}, mode={mode}, seed={seed})',
            description_md=(
                f'Контрфактическое вычитание Position & Freshness Bias прода (`mode={mode}`):\n'
                '- Усиленный ансамблевый детектор случайного порядка `p_rand` (Spearman + дыры `pos` + перекос `f4`)\n'
                '- Расширенный nuisance $b_\\psi(\\text{{pos}}, \\text{{rank}}/M, M-\\text{{rank}}, \\log(1+M), f_4)\\cdot(1-p_{{\\text{{rand}}}})$ (нулевая инициализация, 0 доступа к юзеру/товару, 100% отключение на `val/test`)\n'
                '- Опциональная мультипликативная голова осмотра **DBN Examination × Attractiveness** (`dbn_debiased`)\n'
                '- Веса `rd05` $(0.02 + p_{{\\text{{rand}}}})^{{0.5}}$ (Kish ESS ≈ 0.65) + полные списки кандидатов на случайных лентах + аудит калибровки свежести `f4`.'
            ),
            kit_name='r3_kit',
            driver_script='colab_r3.sh',
            env_exports=f'export R3_ARM={tag}:{mode}:{seed}',
            run_tag=tag,
            channel=ch,
        )


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'recipes_0400/r3_debiased_top3/build')
