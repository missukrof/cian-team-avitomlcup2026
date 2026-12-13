cd work/fresh_1113; date
echo "RUNNING: $(ps -eo args | grep '^python src/nn.py --name' | awk '{print $5}' | tr '\n' ' ')"
for r in full_e full_g full_h full_i full_j full_k full_l full_m; do
  f=logs/$r.log; [ -f $f ] || continue
  st=$(grep -E '^[0-9]+ [0-9]+ loss' $f | tail -1 | awk '{print $1"/"$2}')
  v=$(grep val_ndcg $f | tail -1 | python3 -c "import sys,json
try:
    d=json.loads(sys.stdin.read()); print(d['step'],d['c'],d['s0.25'])
except Exception: print('-')")
  b=$(python3 -c "import json
try:
    r=[json.loads(l) for l in open('runs/$r/log.jsonl')]; b=max(r,key=lambda d:d['val_ndcg']); print('best',b['step'],b['val_ndcg'])
except Exception: print('')")
  echo "$r: step $st | last $v | $b | err=$(grep -cE 'Traceback|OutOfMemory' $f) done=$(grep -c 'test predicted' $f)"
done
echo "FILLER: $(tail -2 logs/night_filler.log 2>/dev/null | tr '\n' ' ') alive=$(ps -eo args | grep -c '^python src/night_filler.py')"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; free -g | sed -n 2p | awk '{print "mem used "$3" GB of "$2}'
ls subs/*.parquet | xargs -n1 basename | tr '\n' ' '; echo
for f in logs/finalize_v*.log; do echo "$f: $(grep 'val:' $f | cut -c1-70)"; done
echo "chains waiting: $(ps -eo args | grep -c '[u]ntil grep')"
