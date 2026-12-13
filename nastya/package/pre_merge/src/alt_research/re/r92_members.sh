#!/bin/bash
cd ${WORK_ROOT:-.}
PY="${PY:-python3}"
run() { tag=$1; shift; $PY -I re/r90_forms.py --variants "" --tag $tag "$@" > re/r90_$tag.log 2>&1; echo "$tag $(tail -1 re/r90_$tag.log)"; }
run m_t96b --extra t96b=interface/t96/t96p2
run m_coh --extra coh=deliveries/cohist1/cohist1
run m_hwk --extra hwk=r6_prelim_work/run_f5_hawkes_v3/out/f5_hawkes_v3
run m_ma75 --extra ma75=deliveries/ma75/ma75
run m_skm --extra skm=deliveries/skipmem/skipmem
run m_t96a --extra t96a=interface/t96/t96p1
run m_sel --extra t96b=interface/t96/t96p2 --extra coh=deliveries/cohist1/cohist1 --extra hwk=r6_prelim_work/run_f5_hawkes_v3/out/f5_hawkes_v3 --extra ma75=deliveries/ma75/ma75 --extra skm=deliveries/skipmem/skipmem --extra t96a=interface/t96/t96p1
$PY -I re/r91_honest.py --tag forms1 --specs m_t96b/E,m_coh/E,m_hwk/E,m_ma75/E,m_skm/E,m_t96a/E,m_sel/E,E+m_sel/E,E+m_t96b/E+m_coh/E+m_hwk/E+m_ma75/E+m_skm/E+m_t96a/E
echo R92 DONE
