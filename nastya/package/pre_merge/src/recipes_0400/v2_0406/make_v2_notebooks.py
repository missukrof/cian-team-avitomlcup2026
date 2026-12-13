from __future__ import annotations

import json
import sys
from pathlib import Path

DRIVE_DIR = '${DRIVE_ROOT:-drive}/avito_s10_v2'

ARMS = [
    (
        'joint_v2_s82',
        'joint_v2',
        82,
        384,
        4,
        'v2_joint82',
        'v2_0406 Приоритет #1 — FusionJoint-v2 (`joint_v2_s82`, d=384, 4 эпохи)',
        (
            'Прямой апгрейд проверенного `r1_joint_s82` (который в одиночку дал `+0.00054` на Public LB):\n'
            '- **Модуль A (30D признаки входом в Layer-0):** `LOO-f123`, неклиппированный `12h-lag Δf5` + штраф `df5==0`, `near-dup kNN`, микро-ранги\n'
            '- **GPU `uemb_perp_H` (5D на 100% строк):** батчевая проекция Вудбери скрытого интента `user_embedding` вне истории\n'
            '- **Private-Shield block-dropout** (`pop=0.60, x2=0.35, cf=0.25, h_emb=0.15, modA_fut=0.40`), Within-Category Softmax (`0.60`), NDCG Lambda (`0.35`), `SSL_vt`, cooldown на рандомизированных лентах\n'
            '- Автоматически подхватывает готовый `store_modA_v2` с Drive (или собирает локально), сохраняет чекпоинты и строгие **FP32** сабмиты сразу на Drive.'
        ),
    ),
    (
        'hstu_rf_s82',
        'hstu_rf',
        82,
        384,
        4,
        'v2_hstu82',
        'v2_0406 Приоритет #2 — HSTU-RankFormer + ActionPiece (`hstu_rf_s82`, d=384, 4 эпохи)',
        (
            'Новое ортогональное семейство архитектур (**HSTU** + **ActionPiece** + **RankFormer**):\n'
            '- **ActionPiece** контекстная токенизация истории + 2 слоя **HSTU** с pointwise SiLU-гейтированием без softmax-размывания\n'
            '- 4 слоя реляционного SetRank/RankFormer декодера кандидатов с listwide-контекстом\n'
            '- Полный **Модуль A (30D)** + **GPU `uemb_perp_H` (5D)** + `X2 (47D)` + `User-CF (18D)` + `agepop 12д (10D)`\n'
            '- Автоматически подхватывает готовый `store_modA_v2` с Drive (или собирает локально), резюмируемые чекпоинты и строгий **FP32** экспорт прямо на Drive.'
        ),
    ),
    (
        'hstu_rf_s83',
        'hstu_rf',
        83,
        384,
        4,
        'v2_hstu83',
        'v2_0406 — HSTU-RankFormer + ActionPiece, 2-й сид (`hstu_rf_s83`, d=384, 4 эпохи)',
        (
            'Второй независимый сид (`seed=83`) нового семейства **HSTU-RankFormer + ActionPiece** для снижения дисперсии в ансамбле:\n'
            '- Полный **Модуль A (30D)** + **GPU `uemb_perp_H` (5D)** + Within-Category Softmax + Private-Shield block-dropout\n'
            '- Резюмируемые чекпоинты и строгий **FP32** экспорт прямо на Drive.'
        ),
    ),
    (
        'hstu_rf_s84',
        'hstu_rf',
        84,
        384,
        4,
        'v2_hstu84',
        'v2_0406 — HSTU-RankFormer + Anti-Berkson (`hstu_rf_s84`, d=384, lr=2.5e-4, Early Stopping)',
        (
            'Перенесённый с H100 запуск `hstu_rf_s84` (`seed=84`) с полной защитой от переобучения и коллапса:\n'
            '- **Anti-Berkson DeepNegInject** (`prob=0.40, k=24`) + `future_x2_vt_w=0.30`\n'
            '- Пониженный `lr=2.5e-4`, **Early Stopping** (`patience=4`) и **Collapse Guard** (`collapse_drop=0.004`)\n'
            '- Автоматический строгий **FP32** экспорт 6 паркетов из `best_hstu_rf_s84.pt` прямо на Drive.'
        ),
    ),
]


def build_v2_notebook(
    out_path: Path,
    *,
    tag: str,
    arch: str,
    seed: int,
    dim: int,
    epochs: int,
    channel: str,
    title: str,
    description_md: str,
    gpu_type: str = 'A100',
    lr: str = '4.0e-4',
    extra_args: str = '',
) -> Path:
    cells = []

    def md(text: str):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text})

    def code(text: str):
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': text})

    kit_rel = 'recipes_0400/kits/v2_kit.tar.gz'
    sha_rel = 'recipes_0400/kits/SHA256SUMS_v2_kit'

    md(
        f'# {title}\n\n{description_md}\n\n'
        '> **Запуск в 1 клик:** выберите среду **A100 / H100 High-RAM** и нажмите **Среда выполнения → Выполнить все** (`Runtime → Run all`).'
    )
    code("from google.colab import drive\ndrive.mount('${COLAB_ROOT:-.}/drive')")
    code(
        f"!ls -lh {DRIVE_DIR}/{kit_rel} {DRIVE_DIR}/s10_store.tar || echo 'MISSING REQUIRED FILE ON DRIVE'\n"
        f"!ls -d {DRIVE_DIR}/competition || echo 'MISSING competition/ ON DRIVE'\n"
        f"!ls -lh {DRIVE_DIR}/store_modA_v2/modA_v2_meta.json 2>/dev/null || echo 'NOTE: store_modA_v2 still uploading from A100 #3 (will auto-check or build locally)'\n"
        f'!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; free -g | head -2; df -h /content | tail -1'
    )
    code(
        f'!mkdir -p /content && rm -rf ${COLAB_ROOT:-.}/v2_kit && tar -xzf {DRIVE_DIR}/{kit_rel} -C /content\n'
        f'!chmod +x ${COLAB_ROOT:-.}/v2_kit/recipes_0400/v2_0406/colab_v2.sh\n'
        f"!ls -la ${COLAB_ROOT:-.}/v2_kit/recipes_0400/v2_0406/colab_v2.sh && echo 'V2_KIT UNPACKED OK'"
    )
    code(
        f'%%bash\n'
        f'export DRIVE_DIR={DRIVE_DIR}\n'
        f'export V2_ARM={tag}:{arch}:{seed}:{dim}\n'
        f'export V2_EPOCHS={epochs}\n'
        f'export V2_LR={lr}\n'
        + (f'export V2_EXTRA_ARGS="{extra_args}"\n' if extra_args else '')
        + f'if pgrep -f "train_v2.*{tag}" > /dev/null; then\n'
        f"  echo 'ALREADY RUNNING ({tag}) - skipping duplicate start'\n"
        f'  exit 0\n'
        f'fi\n'
        f'cd /content\n'
        f'setsid nohup bash ${COLAB_ROOT:-.}/v2_kit/recipes_0400/v2_0406/colab_v2.sh > {DRIVE_DIR}/colab_{channel}.nohup 2>&1 < /dev/null &\n'
        f'sleep 3\n'
        f"echo 'Started colab_v2.sh in background (channel={channel}, run={tag})'\n"
        f'tail -n 10 {DRIVE_DIR}/colab_{channel}.nohup 2>/dev/null || true'
    )
    code(
        f'# Live progress monitor (можно перезапускать в любой момент)\n'
        f'!nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader\n'
        f'!tail -n 25 {DRIVE_DIR}/run_{tag}/driver.log 2>/dev/null || tail -n 25 {DRIVE_DIR}/colab_{channel}.nohup'
    )
    code(
        '# Keep Colab session alive (кнопка Stop НЕ убивает фоновое обучение!)\n'
        'import time, datetime, os\n'
        'from IPython.display import clear_output\n'
        'while True:\n'
        '    clear_output(wait=True)\n'
        f"    print('ALIVE [{tag}]', datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'), flush=True)\n"
        f"    res = '{DRIVE_DIR}/run_{tag}/out/result_{tag}.json'\n"
        '    if os.path.exists(res):\n'
        "        print('=== FINISHED! ===')\n"
        '        print(open(res).read())\n'
        '        break\n'
        '    time.sleep(600)'
    )
    md(
        f'### Восстановление после обрыва сессии\n'
        f'Просто нажмите снова **Выполнить все** (или ячейки 1 → 3 → 4 → 6). Чекпоинт `ckpt_{tag}.pt` и лучшие веса `best_{tag}.pt` '
        f'хранятся на Drive в `{DRIVE_DIR}/run_{tag}/out/` и автоматически подхватываются с последнего шага.'
    )

    nb = {
        'cells': cells,
        'metadata': {
            'accelerator': 'GPU',
            'colab': {'provenance': [], 'machine_shape': 'hm', 'gpuType': gpu_type},
            'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
            'language_info': {'name': 'python'},
        },
        'nbformat': 4,
        'nbformat_minor': 0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    return out_path


def main(out_dir: str):
    out = Path(out_dir)
    for tag, arch, seed, dim, ep, ch, title, desc in ARMS:
        lr = '2.5e-4' if tag in ('hstu_rf_s83', 'hstu_rf_s84') else '4.0e-4'
        extra_args = (
            '--berkson-inj-prob 0.40 --berkson-inj-k 24 --future-x2-vt-w 0.30 --early-stop-patience 4 --collapse-drop 0.004'
            if tag in ('hstu_rf_s83', 'hstu_rf_s84')
            else '--early-stop-patience 4 --collapse-drop 0.004'
        )
        p = build_v2_notebook(
            out / f'{tag}.ipynb',
            tag=tag,
            arch=arch,
            seed=seed,
            dim=dim,
            epochs=ep,
            channel=ch,
            title=title,
            description_md=desc,
            lr=lr,
            extra_args=extra_args,
        )
        print('WROTE:', p)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'recipes_0400/v2_0406/notebooks')
