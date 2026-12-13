cd work/fresh3_1117
C="--epochs 1 --max_feeds 700000 --train_eval 200000 --d 256 --nc 3 --hmax 128 --budget 60000 --bmax 512 --lr 1e-3 --eta 0.3 --pos_w 3 --kappa 1 --lam 0.25 --cf --xfr f5w --xf covis2,ist2c --emb_cpu --workers 4 --eval_every 1000"
python src/nn3.py --name h5we_s1 --seed 1 --days 6,12,13,19,20 $C > logs/h5we_s1.log 2>&1 &
python src/nn3.py --name h5we_s2 --seed 2 --days 6,12,13,19,20 $C > logs/h5we_s2.log 2>&1 &
python src/nn3.py --name h5all_s1 --seed 1 $C > logs/h5all_s1.log 2>&1 &
wait
echo chain_h5 done
