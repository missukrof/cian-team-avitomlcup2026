#!/bin/bash
# 06.11 claude, ночная очередь GPU: seed135 (60k) параллельно с seed134 (маска >= 64);
# после seed134: если прошёл отсечку - seed136 = 60k + маска >= 64, иначе seed136 = 60k без маски; к c3 каждой линии ещё 4 дообучения на val
cd ~/avito_claude
L=logs/night_1106.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
say start
bash research_claude/h100_s135.sh &
bash research_claude/m35c3_more.sh &
until grep -q DONE logs/h100_preM30L64.log 2>/dev/null; do sleep 120; done
if grep -q "keep seed134" logs/h100_preM30L64.log; then
  say "seed134 kept -> seed136 60k + mask"; bash research_claude/m34c3_more.sh &
  bash research_claude/h100_s136L.sh &
  bash research_claude/m36c3_more.sh &
else
  say "seed134 pruned -> seed136 60k plain"
  bash research_claude/h100_s136.sh &
  sed 's/seed136_preM60L64/seed136_preM60k/' research_claude/m36c3_more.sh > research_claude/m36c3_more_plain.sh
  bash research_claude/m36c3_more_plain.sh &
fi
wait
say DONE
