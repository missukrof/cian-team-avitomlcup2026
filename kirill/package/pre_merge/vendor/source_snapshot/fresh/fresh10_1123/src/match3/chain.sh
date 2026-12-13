#!/usr/bin/env bash
# Цепочка прогонов семьи C по одному: h811_full.sh (готовые пропускает, начатые возобновляет), затем fam_c по прогону.
# После перезапуска пода (L4 -> H100) запускать заново той же командой.
set -euo pipefail
cd work/fresh10_1123
for name in "$@"; do
    bash src/match3/h811_full.sh "$name"
    PYTHONPATH=work/fresh6_1120/src:work/fresh7_1120/src:work/fresh8_1122/src \
        python -u src/fam_c.py "runs/$name/val_pred_ema.npy" > "logs/${name}_fam.log" 2>&1
    echo "CHAIN_RUN_DONE $name $(date -Is)"
done
echo CHAIN_DONE
