#!/bin/bash
cd ~/avito_claude
/opt/conda/bin/python predict_ckpt.py night_dcn_mlm night_s12000
/opt/conda/bin/python blend.py --runs night_s12000:1 --out night_s12000_nn
/opt/conda/bin/python blend.py --runs night_s12000:1 --extra ext/codex_v11.parquet:1.5 --out night_s12000_nn04_v11_06
/opt/conda/bin/python blend.py --runs night_s12000:1 --extra ext/codex_v11.parquet:1 --out night_s12000_nn05_v11_05
mkdir -p ${SHARED:-$HOME/shared}/kirill/avito_night2/submissions && cp submissions/night_s12000_* ${SHARED:-$HOME/shared}/kirill/avito_night2/submissions/
echo SUB12K_DONE
