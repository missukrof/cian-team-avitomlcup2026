# fresh4 H15 test side: eq46 heads predicted on test with ist2 = train + labeled val (test_ist2v), then candidate build + dedup.
cd work/fresh4_1118
export EMBCPU=1 BUDGET=15000 OMP_NUM_THREADS=4
R=$(cat work/fresh2_1117/subs/f2_eq46_runs.txt)
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 68000 ]; do sleep 30; done
python src/pred4.py ist2v test ist2=ist2v $R || exit 1
python -c "R=open('work/fresh2_1117/subs/f2_eq46_runs.txt').read().strip().split(','); open('src/eq46_ist2v.txt','w').write(','.join(r+'@ist2v' for r in R))"
OMP_NUM_THREADS=2 python src/build_sub.py c_ist2v src/eq46_ist2v.txt && python src/dedup.py subs/c_ist2v.parquet && echo h15 test done
