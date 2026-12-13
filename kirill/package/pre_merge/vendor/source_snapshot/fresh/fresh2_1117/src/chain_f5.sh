# chain_f5.sh : after full_ist2c predicts test -> stack f2_f5 (f2_f4a heads + full_ist2c best/ema) -> f5 correction -> t4_0 blend (w 0.35)
cd work/fresh2_1117
until grep -q "test predicted" logs/full_ist2c.log; do
  if ! ps -p 75912 > /dev/null; then grep -q "test predicted" logs/full_ist2c.log || { echo "full_ist2c died"; exit 1; }; fi; sleep 60; done
python src/ev.py full_ist2c full_ab
R=$(cat subs/f2_f4a_runs.txt),full_ist2c:best,full_ist2c:ema
L2H=1 L2Z=1 THREADS=12 python src/assemble_f2.py f2_f5 $R || exit 1
cd subs; for s in val test; do ln -sf f2_f5_$s.npy f2_f5b_$s.npy; done; cd ..
PYTHONPATH=work/fresh_1113/pylib python src/f5corr_f2.py f2_f5 f2_f5b_f5 1.0 && PREF=f2_f5 PYTHONPATH=work/fresh_1113/pylib python src/nb_f2.py
python src/cmp_sub.py subs/t4_0_f2_f4as_w35_futfix.parquet subs/t4_0_f2_f5s_w35_futfix.parquet
python src/chk_sub.py f2_f4a f2_f5
echo chain_f5 done
