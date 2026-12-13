from __future__ import annotations

import json
from pathlib import Path


def write_colab_notebook(
    out_path: str | Path,
    *,
    title: str,
    description_md: str,
    kit_name: str,
    driver_script: str,
    env_exports: str,
    run_tag: str,
    channel: str,
    drive_dir: str = '${DRIVE_ROOT:-drive}/avito_s10_v2',
    gpu_type: str = 'A100',
    required_files: list[str] | None = None,
) -> Path:
    cells = []

    def md(text: str):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text})

    def code(text: str):
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': text})

    req_list = required_files or [f'{kit_name}.tar', 's10_store.tar']
    req_ls = ' '.join(f'{drive_dir}/{f}' for f in req_list)

    kit_rel = f'recipes_0400/kits/{kit_name}.tar'
    md(
        f'# {title}\n\n{description_md}\n\n> **Запуск в 1 клик:** нажмите в меню Colab **Среда выполнения → Выполнить все** (`Runtime → Run all`).'
    )
    code("from google.colab import drive\ndrive.mount('${COLAB_ROOT:-.}/drive')")
    code(
        f"!ls -lh {drive_dir}/{kit_rel} {drive_dir}/s10_store.tar || echo 'MISSING REQUIRED FILE ON DRIVE'\n"
        f"!ls -d {drive_dir}/competition || echo 'MISSING competition/ ON DRIVE'\n"
        f'!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; free -g | head -2'
    )
    code(
        f'!mkdir -p /content && rm -rf ${COLAB_ROOT:-.}/{kit_name} && tar -xf {drive_dir}/{kit_rel} -C /content\n'
        f"!cd ${COLAB_ROOT:-.}/{kit_name} && sha256sum -c SHA256SUMS_kit --quiet && echo 'KIT SHA256 VERIFIED OK'"
    )
    code(
        f'%%bash\n'
        f'export DRIVE_DIR={drive_dir}\n'
        f'{env_exports}\n'
        f'if pgrep -f "[{driver_script[0]}]{driver_script[1:]}" > /dev/null; then\n'
        f"  echo 'ALREADY RUNNING - skipping duplicate start'\n"
        f'  exit 0\n'
        f'fi\n'
        f'cd /content\n'
        f'setsid nohup bash ${COLAB_ROOT:-.}/{kit_name}/{driver_script} > {drive_dir}/colab_{channel}.nohup 2>&1 < /dev/null &\n'
        f"echo 'Started {driver_script} in background (channel={channel}, run={run_tag})'"
    )
    code(
        f'# Live progress monitor (re-run anytime)\n'
        f'!tail -n 25 {drive_dir}/run_{run_tag}/driver.log 2>/dev/null || tail -n 25 {drive_dir}/colab_{channel}.nohup'
    )
    code(
        '# Keep Colab session alive (Stop button does NOT kill background training)\n'
        'import time, datetime\n'
        'from IPython.display import clear_output\n'
        'while True:\n'
        '    clear_output(wait=True)\n'
        f"    print('ALIVE [{run_tag}]', datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'), flush=True)\n"
        '    time.sleep(600)'
    )
    md(
        f'### Восстановление после обрыва сессии\n'
        f'Запустите заново ячейки 1 → 3 → 4 → 6. Чекпойнты и кэши сохраняются в `{drive_dir}/run_{run_tag}` '
        f'и автоматически подхватываются при перезапуске.'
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
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    return out
