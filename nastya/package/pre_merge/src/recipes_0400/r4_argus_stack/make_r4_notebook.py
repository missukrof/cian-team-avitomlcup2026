from __future__ import annotations

import sys
from pathlib import Path

from recipes_0400.common.colab_utils import write_colab_notebook


def main(out_dir: str):
    write_colab_notebook(
        Path(out_dir) / 'r4_argus_stack.ipynb',
        title='Рецепт 4 — ARGUS-Stack on Train (CatBoost QSM + LightGBM rank_xendcg + TabM PLE)',
        description_md=(
            'Настоящее табличное семейство на **~600k лент `train`** (все ~290k рандомизированных с весом `1.0` + ~310k продовых с весом `0.35` и контрфактическим `pos_offset` baseline, обнуляемым на `val/test`):\n'
            '- Честные user-OOF скоры и **спреды** 3 семейств Stage 1 (`Fusion`, `CF-Primary`, `Pop-Light`)\n'
            '- Группы близких объявлений по эмбеддингам и близости `f4`, PCA-подпространство и внутрикатегорийный остаточный косинус $\\cos_\\perp$\n'
            '- Преобразование `f4` в шкалу возраста (секунды), `X2` (`k4/k7`), `CF`, user-OOF CTR по валидационной выборке\n'
            '- Три модели: **CatBoost QuerySoftMax**, **LightGBM rank_xendcg**, **TabM (BatchEnsemble k=16 + PLE + IDCG-BCE)** + автоматический аудит дрейфа `train → val_k7`.'
        ),
        kit_name='r4_kit',
        driver_script='colab_r4.sh',
        env_exports='export R4_TAG=r4_argus_s42',
        run_tag='r4_argus_s42',
        channel='r4',
    )


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'recipes_0400/r4_argus_stack/build')
