from __future__ import annotations

import sys
from pathlib import Path

from recipes_0400.common.colab_utils import write_colab_notebook


def main(out_dir: str):
    write_colab_notebook(
        Path(out_dir) / 'r5_cascade_kd.ipynb',
        title='Рецепт 5 — Top-40 Cascade Re-ranker + Strict Diverse OOF-KD',
        description_md=(
            'Дожим головы выдачи (49% потерь NDCG в топ-3 и длинных лентах $M>120$) + дистилляция без инфляции учителя:\n'
            '- **Часть A (`Top-40 Cascade`, `d=384`, 4 слоя):** совместный кросс-энкодер `[user | history(256) | top-40]` с полными $40\\times 40$ антисимметричными попарными рёбрами, `LambdaLoss + 0.5*ListNet`, `s_stage1 + delta` (нулевая инициализация) и безопасной склейкой выше хвоста `[41..M]`.\n'
            '- **Часть B (`Strict OOF-KD`):** разнородный user-OOF учитель (0.0000 инфляции на `train`!), `0.5*clicks + 0.5*T² KL` ($T=1.2$) + `aux_cat=5` + `SSL_vt=0.5` + `pop/x2/cf` дропаут + 2–5% неразмеченных `test`-батчей в cooldown.'
        ),
        kit_name='r5_kit',
        driver_script='colab_r5.sh',
        env_exports='export R5_TAG=r5_cascade_kd_s82 R5_MODE=both',
        run_tag='r5_cascade_kd_s82',
        channel='r5',
    )


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'recipes_0400/r5_cascade_kd/build')
