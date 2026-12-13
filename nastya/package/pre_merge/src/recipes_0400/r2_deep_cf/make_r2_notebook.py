from __future__ import annotations

import sys
from pathlib import Path

from recipes_0400.common.colab_utils import write_colab_notebook

ARMS = [
    ('r2_cf_full_s82', 'cf_full', 82, 320, 32, 'r2a'),
    ('r2_cf_full_s83_d48', 'cf_full', 83, 320, 48, 'r2b'),
    ('r2_cf_primary_s91', 'cf_primary', 91, 320, 32, 'r2c'),
    ('r2_cf_primary_s92', 'cf_primary', 92, 320, 48, 'r2d'),
]


def main(out_dir: str):
    out = Path(out_dir)
    for tag, mode, seed, dim, cfdim, ch in ARMS:
        write_colab_notebook(
            out / f'{tag}.ipynb',
            title=f'Рецепт 2 — Deep Behavioral CF-Ranker ({tag}, mode={mode}, d={dim}, cf_dim={cfdim})',
            description_md=(
                f'Поведенческий граф и плотные `dir/sym` эмбеддинги (`d={cfdim}`) внутри большой сети (`d={dim}`, 4 слоя декодера):\n'
                '- 4 каузальных корпуса (ортогональный Прокруст) + 4-fold user-LOO без утечки пользователя\n'
                '- Точная ко-визитация $w/\\sqrt{{n_a n_b}}$ + SimHash cold-twins ($\\cos\\ge 0.97$) + профиль аудитории + срез периода\n'
                '- **Ветка `cf_primary` не использует `X2` вообще** — главный щит для конца Private (29.09, где `X2` падает до 4%).'
            ),
            kit_name='r2_kit',
            driver_script='colab_r2.sh',
            env_exports=f'export R2_ARM={tag}:{mode}:{seed}:{dim}:{cfdim}',
            run_tag=tag,
            channel=ch,
        )


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'recipes_0400/r2_deep_cf/build')
