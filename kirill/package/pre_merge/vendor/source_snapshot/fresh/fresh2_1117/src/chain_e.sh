cd work/fresh2_1117
until grep -q "campaign e_cd done" logs/camp_cd.log; do sleep 30; done
bash src/camp_ic.sh
