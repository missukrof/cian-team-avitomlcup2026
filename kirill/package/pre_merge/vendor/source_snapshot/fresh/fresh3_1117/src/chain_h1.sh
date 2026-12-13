cd work/fresh3_1117
until grep -q "^done" logs/mk_ist2g.log; do sleep 15; done
python src/mk_ist2s.py > logs/mk_ist2s.log 2>&1
C="--epochs 1 --max_feeds 1200000 --train_eval 200000 --d 256 --nc 3 --hmax 128 --budget 60000 --bmax 512 --lr 1e-3 --eta 0.3 --pos_w 3 --kappa 1 --lam 0.25 --cf --xfr f5w --emb_cpu --workers 4 --eval_every 1000"
python src/nn3.py --name h1g_s1 --seed 1 --xf covis2,ist2g $C > logs/h1g_s1.log 2>&1 &
python src/nn3.py --name h1g_s2 --seed 2 --xf covis2,ist2g $C > logs/h1g_s2.log 2>&1 &
python src/nn3.py --name h1s_s1 --seed 1 --xf covis2,ist2s $C > logs/h1s_s1.log 2>&1 &
wait
echo chain_h1 done
