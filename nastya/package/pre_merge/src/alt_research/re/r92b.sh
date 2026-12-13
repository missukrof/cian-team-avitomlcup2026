#!/bin/bash
cd ${WORK_ROOT:-.}
PY="${PY:-python3}"
until grep -q "R93 DONE" re/r93_run.log; do sleep 10; done
$PY -I re/r90_forms.py --variants "" --tag m_r2p --extra r2p=r6_prelim_work/run_r2_cf_primary_s91/out/r2_cf_primary_s91 > re/r90_m_r2p.log 2>&1
$PY -I re/r90_forms.py --variants "" --tag m_csr --extra coh=deliveries/cohist1/cohist1 --extra skm=deliveries/skipmem/skipmem --extra r2p=r6_prelim_work/run_r2_cf_primary_s91/out/r2_cf_primary_s91 > re/r90_m_csr.log 2>&1
$PY -I re/r91_honest.py --tag forms1 --specs m_r2p/E,E+m_r2p/E,E+m_cs/E+m_csr/E,E+m_coh/E+m_skm/E+m_cs/E+m_r2p/E,E+m_coh/E+m_skm/E+m_cs/E+FRESH 2>&1 | tail -5
echo R92B DONE
