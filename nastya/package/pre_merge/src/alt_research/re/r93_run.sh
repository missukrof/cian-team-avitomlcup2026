#!/bin/bash
cd ${WORK_ROOT:-.}
PY="${PY:-python3}"
$PY -I re/r93_build.py --out chk_final7_repro --gamma 0.5 > re/r93_repro.log 2>&1; tail -2 re/r93_repro.log
$PY -I re/r93_build.py --out final8_bag_coh_skm --bag --gamma -1 --extra coh=deliveries/cohist1/cohist1 --extra skm=deliveries/skipmem/skipmem > re/r93_bag.log 2>&1; tail -3 re/r93_bag.log
echo R93 DONE
