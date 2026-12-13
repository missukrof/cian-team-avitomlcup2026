# chain_L.sh : after the two long ist2c fine-tunes predict test -> equal-weight f2_eqL (eq46 heads + L_* best/ema) -> f5 corr -> t4_0 blend
cd work/fresh2_1117
for n in L_ic_full_s_best L_ic_full_w_ema; do until grep -q "test predicted" logs/$n.log; do sleep 30; done; done
python src/ev.py L_ic_full_s_best full_s
python src/ev.py L_ic_full_w_ema full_w
R=$(cat subs/f2_eq46_runs.txt),L_ic_full_s_best:best,L_ic_full_s_best:ema,L_ic_full_w_ema:best,L_ic_full_w_ema:ema
echo "$R" > subs/f2_eqL_runs.txt
EQONLY=1 L2H=1 L2Z=1 THREADS=14 python src/assemble_f2.py f2_eqL $R || exit 1
cd subs; for s in val test; do ln -sf f2_eqL_$s.npy f2_eqLb_$s.npy; done; cd ..
PYTHONPATH=work/fresh_1113/pylib python src/f5corr_f2.py f2_eqL f2_eqLb_f5 1.0 && PREF=f2_eqL PYTHONPATH=work/fresh_1113/pylib python src/nb_f2.py
python src/cmp_sub.py subs/t4_0_f2_eq46s_w35_futfix.parquet subs/t4_0_f2_eqLs_w35_futfix.parquet
python src/chk_sub.py f2_eq46 f2_eqL
md5sum subs/t4_0_f2_eqLs_w35_futfix.parquet
echo chain_L done
