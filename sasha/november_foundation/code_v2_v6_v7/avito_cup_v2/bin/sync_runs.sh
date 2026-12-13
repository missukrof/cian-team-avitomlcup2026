#!/bin/bash
# usage: bin/sync_runs.sh [-w] name1 name2 ...   pull run outputs gpu2 -> Mac ./runs -> kek ./tmp/cup2/runs (+share)
# -w also copies weights (pre.pt, final.pt)
cd "$(dirname "$0")/.."
W=0; if [ "$1" = "-w" ]; then W=1; shift; fi
for n in "$@"; do
  files="$n/val_oof.npy $n/test_ft.npy $n/val_zs.npy $n/test_zs.npy $n/result.json $n/log.txt $n/cfg.json $n/val_aux.npy $n/test_aux.npy"
  [ $W = 1 ] && files="$files $n/pre.pt $n/final.pt"
  bin/gpu2 "cd ./shm/cup2/runs && tar -cf - $files 2>/dev/null" | tar -C runs -xf - || { echo "pull failed $n"; continue; }
  tar -C runs -cf - $n | bin/kek "mkdir -p ./tmp/cup2/runs $SASHA_STORE/avito_cup_v2/runs && tar -C ./tmp/cup2/runs -xf - && cp -r ./tmp/cup2/runs/$n $SASHA_STORE/avito_cup_v2/runs/ && cd ./tmp/cup2/runs/$n && rm -f MD5.txt && md5sum * > ./tmp/cup2/runs/$n.md5 && cd $SASHA_STORE/avito_cup_v2/runs/$n && md5sum \$(ls | grep -vx MD5.txt) | diff - ./tmp/cup2/runs/$n.md5 > /dev/null && cp ./tmp/cup2/runs/$n.md5 $SASHA_STORE/avito_cup_v2/runs/$n/MD5.txt && echo synced+verified $n || echo SHARE_MD5_MISMATCH $n"
done
