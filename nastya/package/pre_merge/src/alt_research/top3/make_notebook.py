from __future__ import annotations

import json
import sys
from pathlib import Path

out, arm, profile = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
tag = arm.split(':', 1)[0]
cells = [
    {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            f'# TOP3 arm `{tag}`\n',
            f'Profile `{profile}`, arm `{arm}`. Runtime: A100/H100/RTX PRO 6000, High-RAM.\n',
            'The run is resumable; rerunning the last cell continues from Drive.\n',
        ],
    },
    {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [
            'from google.colab import drive\n',
            "drive.mount('${COLAB_ROOT:-.}/drive')\n",
        ],
    },
    {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [
            '%%bash\n',
            'set -euo pipefail\n',
            'D=${DRIVE_ROOT:-drive}/avito_s10_v2\n',
            'stage=$(mktemp -d ${COLAB_ROOT:-.}/top3.XXXXXX)\n',
            'tar -xf "$D/top3_kit.tar" -C "$stage"\n',
            'cd "$stage/top3kit"\n',
            'sha256sum --quiet -c SHA256SUMS_kit\n',
            f"TOP3_ARM='{arm}' TOP3_PROFILE='{profile}' bash colab_top3.sh\n",
        ],
    },
]
nb = {
    'nbformat': 4,
    'nbformat_minor': 4,
    'metadata': {
        'accelerator': 'GPU',
        'colab': {'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
    },
    'cells': cells,
}
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(out)
