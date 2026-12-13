# chain_eq.sh : equal-weight ensemble of all cold-fixed heads (no stacker/GBDT) -> future override -> f5 correction -> t4_0 blend (w 0.35)
cd work/fresh2_1117
EQONLY=1 L2H=1 L2Z=1 THREADS=12 python src/assemble_f2.py f2_eq46 $(cat subs/f2_eq46_runs.txt) || exit 1
cd subs; for s in val test; do ln -sf f2_eq46_$s.npy f2_eq46b_$s.npy; done; cd ..
PYTHONPATH=work/fresh_1113/pylib python src/f5corr_f2.py f2_eq46 f2_eq46b_f5 1.0 && PREF=f2_eq46 PYTHONPATH=work/fresh_1113/pylib python src/nb_f2.py
python src/cmp_sub.py subs/t4_0_f2_f4as_w35_futfix.parquet subs/t4_0_f2_eq46s_w35_futfix.parquet
python src/chk_sub.py f2_f4a f2_eq46
python src/chk_cold.py f2_f4a f2_eq46
echo chain_eq done
