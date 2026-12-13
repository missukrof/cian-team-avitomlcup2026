#!/bin/bash
cd ${WORK_ROOT:-.}
PY="${PY:-python3}"
run() { tag=$1; shift; $PY -I re/r90_forms.py --variants "" --tag $tag "$@" > re/r90_$tag.log 2>&1; echo "$tag $(tail -1 re/r90_$tag.log)"; }
RES_ROOT="${RESULTS_ROOT:-..}"
run m_e11 --extra a="$RES_ROOT/e11_results/x/e5_e11_s82" --extra b="$RES_ROOT/e11_results/x/e5c_e11_s82" --extra c="$RES_ROOT/e11_results/x/e5j_e11_s82"
run m_e9 --extra a="$RES_ROOT/e9_results_2026-11-24/x/e5_e9_s29" --extra b="$RES_ROOT/e9_results_2026-11-24/x/e5c_e9_s29" --extra c="$RES_ROOT/e9_results_2026-11-24/x/e5j_e9_s29"
run m_ah0 --extra a="$RES_ROOT/ah0_results_2026-11-24/x/e4_ah_g1_s97"
run m_spr --extra a="$RES_ROOT/spring_results/x/sprA" --extra b="$RES_ROOT/spring_results/x/sprC"
run m_drl --extra a="$RES_ROOT/alt_results/drl/drlh" --extra b="$RES_ROOT/alt_results/drl/drlr"
run m_f5n --extra a="$RES_ROOT/alt_results/f5t2n/f5t2n" --extra b="$RES_ROOT/alt_results/f5t2b/f5t2b"
$PY -I re/r91_honest.py --tag forms1 --specs m_e11/E,m_e9/E,m_ah0/E,m_spr/E,m_drl/E,m_f5n/E,E+m_cs/E+m_e11/E,E+m_cs/E+m_spr/E,E+m_cs/E+m_drl/E,E+m_cs/E+m_f5n/E,E+m_cs/E+m_e9/E,E+m_cs/E+m_ah0/E 2>&1 | tail -12
echo R92C DONE
