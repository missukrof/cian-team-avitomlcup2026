from __future__ import annotations

import json
from pathlib import Path

D = '${DRIVE_ROOT:-drive}/avito_s10_v2'


def build_master_notebook(out_path: str | Path) -> Path:
    cells = []

    def md(s: str):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s})

    def code(s: str):
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s})

    md(
        '# Avito ML Cup 2026 (0.400+ NDCG) — Единая панель запуска на Colab\n\n'
        'Всё уже настроено и лежит на Google Drive в `avito_s10_v2/recipes_0400/`.\n'
        '**Как пользоваться:** выберите нужный пункт в ячейке 2 (`TARGET`) и нажмите **Среда выполнения → Выполнить все** (`Runtime → Run all`).\n'
        'Для параллельного обучения на нескольких GPU просто откройте отдельные тетради из `avito_s10_v2/recipes_0400/notebooks/`.'
    )
    code("from google.colab import drive\ndrive.mount('${COLAB_ROOT:-.}/drive')")
    code(
        "#@title Выбор рецепта для запуска (просто выберите из списка и нажмите Run All) { run: 'auto' }\n"
        "TARGET = 'r1_xdec_s82'  #@param ['r1_xdec_s82', 'r1_xdec_s83', 'r1_xdec_s84_d384', 'r1_joint_s91', 'r1_joint_s92', 'r2_cf_full_s82', 'r2_cf_full_s83_d48', 'r2_cf_primary_s91', 'r2_cf_primary_s92', 'r3_debiased_s82', 'r3_dbn_s83', 'r3_ctrl_s82', 'r4_argus_stack', 'r5_cascade_kd', 'r6_final_submit']\n"
        "OOF_FOLD = -1  #@param [-1, 0, 1] {type:'integer'}\n\n"
        'DISPATCH = {\n'
        "    'r1_xdec_s82':      ('r1_kit', 'colab_r1.sh', 'R1_ARM=r1_xdec_s82:xdec:82:320'),\n"
        "    'r1_xdec_s83':      ('r1_kit', 'colab_r1.sh', 'R1_ARM=r1_xdec_s83:xdec:83:320'),\n"
        "    'r1_xdec_s84_d384': ('r1_kit', 'colab_r1.sh', 'R1_ARM=r1_xdec_s84_d384:xdec:84:384'),\n"
        "    'r1_joint_s91':     ('r1_kit', 'colab_r1.sh', 'R1_ARM=r1_joint_s91:joint:91:256'),\n"
        "    'r1_joint_s92':     ('r1_kit', 'colab_r1.sh', 'R1_ARM=r1_joint_s92:joint:92:320'),\n"
        "    'r2_cf_full_s82':   ('r2_kit', 'colab_r2.sh', 'R2_ARM=r2_cf_full_s82:cf_full:82:320:32'),\n"
        "    'r2_cf_full_s83_d48': ('r2_kit', 'colab_r2.sh', 'R2_ARM=r2_cf_full_s83_d48:cf_full:83:320:48'),\n"
        "    'r2_cf_primary_s91':('r2_kit', 'colab_r2.sh', 'R2_ARM=r2_cf_primary_s91:cf_primary:91:320:32'),\n"
        "    'r2_cf_primary_s92':('r2_kit', 'colab_r2.sh', 'R2_ARM=r2_cf_primary_s92:cf_primary:92:320:48'),\n"
        "    'r3_debiased_s82':  ('r3_kit', 'colab_r3.sh', 'R3_ARM=r3_debiased_s82:debiased:82'),\n"
        "    'r3_dbn_s83':       ('r3_kit', 'colab_r3.sh', 'R3_ARM=r3_dbn_s83:dbn_debiased:83'),\n"
        "    'r3_ctrl_s82':      ('r3_kit', 'colab_r3.sh', 'R3_ARM=r3_ctrl_s82:control:82'),\n"
        "    'r4_argus_stack':   ('r4_kit', 'colab_r4.sh', 'R4_TAG=r4_argus_s42'),\n"
        "    'r5_cascade_kd':    ('r5_kit', 'colab_r5.sh', 'R5_TAG=r5_cascade_kd_s82 R5_MODE=both'),\n"
        "    'r6_final_submit':  ('r6_kit', 'colab_r6.sh', 'R6_ANON_LEAK=1 R6_VAL_OOF_CAL=1'),\n"
        '}\n'
        'KIT, SCRIPT, ENV_SPEC = DISPATCH[TARGET]\n'
        "print(f'Selected: {TARGET} -> kit={KIT}, script={SCRIPT}, env={ENV_SPEC}, oof_fold={OOF_FOLD}')"
    )
    code(
        f'import os, subprocess\n'
        f"D = '{D}'\n"
        f"kit_tar = f'{{D}}/recipes_0400/kits/{{KIT}}.tar'\n"
        f"assert os.path.exists(kit_tar), f'Missing {{kit_tar}} on Drive'\n"
        f"assert os.path.exists(f'{{D}}/s10_store.tar'), 'Missing s10_store.tar on Drive'\n"
        f"subprocess.run(f'rm -rf ${COLAB_ROOT:-.}/{{KIT}} && tar -xf {{kit_tar}} -C /content && cd ${COLAB_ROOT:-.}/{{KIT}} && sha256sum -c SHA256SUMS_kit --quiet', shell=True, check=True)\n"
        f"print('Kit unpacked & SHA256 verified OK!')\n"
        f'!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader; free -g | head -2'
    )
    code(
        f'import os, subprocess\n'
        f'env = os.environ.copy()\n'
        f"env['DRIVE_DIR'] = '{D}'\n"
        f'for kv in ENV_SPEC.split():\n'
        f"    k, v = kv.split('=', 1)\n"
        f'    env[k] = v\n'
        f'if OOF_FOLD in (0, 1):\n'
        f"    env['R1_OOF_FOLD'] = env['R2_OOF_FOLD'] = env['R3_OOF_FOLD'] = str(OOF_FOLD)\n"
        f"proc = subprocess.Popen(['bash', f'${COLAB_ROOT:-.}/{{KIT}}/{{SCRIPT}}'], env=env)\n"
        f'rc = proc.wait()\n'
        f"assert rc == 0, f'Run failed with exit code {{rc}}'\n"
        f"print('=== FINISHED SUCCESSFULLY ===')"
    )
    code(
        f'# Статус всех готовых моделей и финальных сабмитов на Google Drive\n'
        f'import glob, json\n'
        f"for f in sorted(glob.glob('{D}/run_r*/out/result_*.json')):\n"
        f'    r = json.load(open(f))\n'
        f"    print(f, '->', {{k: r.get(k) for k in ('tag', 'val_fresh', 'val_k4_pub', 'val_k7_priv', 'val_k7_x2off') if k in r}})\n"
        f"!ls -lh {D}/run_r6_final/submissions/*.parquet 2>/dev/null || echo 'Финальные сабмиты появятся после запуска r6_final_submit'"
    )

    nb = {
        'cells': cells,
        'metadata': {
            'accelerator': 'GPU',
            'colab': {'provenance': [], 'machine_shape': 'hm', 'gpuType': 'A100'},
            'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
            'language_info': {'name': 'python'},
        },
        'nbformat': 4,
        'nbformat_minor': 0,
    }
    p = Path(out_path)
    p.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print('Master notebook ->', p)
    return p


if __name__ == '__main__':
    build_master_notebook('recipes_0400/00_START_HERE_COLAB.ipynb')
