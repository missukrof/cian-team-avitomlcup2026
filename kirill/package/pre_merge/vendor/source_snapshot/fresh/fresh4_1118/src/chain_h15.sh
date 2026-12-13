# fresh4 H15: eq46 on val-vr (train<=14.09 + sample of 17-19.09 at val size) vs val-vt (train<=14.09 only). Waits for GPU room.
cd work/fresh4_1118
export EMBCPU=1 BUDGET=15000 OMP_NUM_THREADS=4
R=$(cat work/fresh2_1117/subs/f2_eq46_runs.txt)
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 68000 ]; do sleep 30; done
python src/pred4.py vr val ist2=ist2vr $R && python src/ev4.py vt,vr $R && echo h15 val done
