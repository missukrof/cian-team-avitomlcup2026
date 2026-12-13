#!/bin/bash
# 19.11: (1) reproduce u4749_s42_h47w3_h49w3 test anchor with copied builder (must match Kirill's md5/scores), (2) A17 = seed s0 per model, weights x2 (ft) / x6 (hm), same total 248.
cd work/fresh5_1118; [ -f packed/test/meta.json ] || PYTHONDONTWRITEBYTECODE=1 /opt/conda/bin/python src/pack5.py; export PYTHONDONTWRITEBYTECODE=1 ADJ_DIR=research_claude/adj; PY=/opt/conda/bin/python
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m$1c3_s$s:$2"; done; echo "$o"; }
S42="$H12$(H 37 6)$(H 39 6)$(H 41 6)$(H 40 6)$(H 42 6)"
ADD_RUNS="$S42$(H 47 3)$(H 49 3)" $PY src/anchor5.py "$CFG" rep_u4749_s42_h47w3_h49w3
A17="ftval_lagc2_s0:2,ftval_t4c4_s0:2,ftval_n3ac2_lo_s0:2,ftval_sslc3_lo_s0:2,ftval_s103c4_lo_s0:2,ftval_m17c3_lo_s0:4,ftval_m24c2_lo_s0:4,ftval_m28c3_lo_s0:2"
A17="$A17,hm_fut2full_m30c3_s0:6,hm_fut2full_m33c3_s0:6"; for m in 37 39 41 40 42; do A17="$A17,hm_fut2full_m${m}c3_s0:36"; done; A17="$A17,hm_fut2full_m47c3_s0:18,hm_fut2full_m49c3_s0:18"
RUNS_ALL="$A17" $PY src/anchor5.py "$CFG" a17_s0
echo DONE
