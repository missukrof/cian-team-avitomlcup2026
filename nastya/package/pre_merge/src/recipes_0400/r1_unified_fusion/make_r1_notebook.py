from __future__ import annotations

import sys
from pathlib import Path

from recipes_0400.common.colab_utils import write_colab_notebook

DEFAULT_ARMS = [
    ('r1_xdec_s82', 'xdec', 82, 320, 'r1a'),
    ('r1_xdec_s83', 'xdec', 83, 320, 'r1b'),
    ('r1_xdec_s84_d384', 'xdec', 84, 384, 'r1c'),
    ('r1_joint_s91', 'joint', 91, 256, 'r1d'),
    ('r1_joint_s92', 'joint', 92, 320, 'r1e'),
]


def main(out_dir: str):
    out = Path(out_dir)
    for tag, arch, seed, dim, ch in DEFAULT_ARMS:
        write_colab_notebook(
            out / f'{tag}.ipynb',
            title=f'Рецепт 1 — Unified Fusion ({tag}, arch={arch}, d={dim}, seed={seed})',
            description_md=(
                f'Единый трансформер **{arch}** (`d={dim}`) с нуля:\n'
                '- Полноразмерные входные башни `d` для `X2+hist_fut (47)` и строго каузального `User-CF (18)`\n'
                '- Возрастная популярность `agepop` до 12 дней + `seen_in_hist_only`\n'
                '- Восстановление 21.6–26.3% закрытых эмбеддингов истории `eidx == -1` из `train`\n'
                '- Private-Shield block dropout (`pop=0.60, x2=0.35 [50% full-blank], cf=0.25, h_emb=0.15`)\n'
                '- `SSL_vt` на историях `val+test` каждые 8 шагов + `aux_cat=5` + cooldown на рандомизированных лентах + строгий **FP32** экспорт без ничьих.'
            ),
            kit_name='r1_kit',
            driver_script='colab_r1.sh',
            env_exports=f'export R1_ARM={tag}:{arch}:{seed}:{dim}',
            run_tag=tag,
            channel=ch,
        )


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'recipes_0400/r1_unified_fusion/build')
