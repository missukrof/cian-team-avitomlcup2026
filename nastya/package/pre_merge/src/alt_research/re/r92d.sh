#!/bin/bash
cd ${WORK_ROOT:-.}
PY="${PY:-python3}"
for i in 1 2 3 4 5 6; do
  $PY -I re/r90_forms.py --variants "" --tag sub$i --drop 0.3 --subseed $i --extra coh=deliveries/cohist1/cohist1 --extra skm=deliveries/skipmem/skipmem > re/r90_sub$i.log 2>&1
  echo "sub$i $(tail -1 re/r90_sub$i.log)"
done
$PY -I re/r91_honest.py --tag forms1 --specs sub1/E+sub2/E+sub3/E+sub4/E+sub5/E+sub6/E,E+m_cs/E+sub1/E+sub2/E+sub3/E+sub4/E+sub5/E+sub6/E,E+m_cs/E+sub1/E+sub2/E 2>&1 | tail -3
echo R92D DONE
