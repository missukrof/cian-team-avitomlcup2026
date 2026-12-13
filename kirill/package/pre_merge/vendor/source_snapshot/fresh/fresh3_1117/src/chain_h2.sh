cd work/fresh3_1117
until grep -q "chain_h1 done" logs/chain_h1.log; do sleep 15; done
C="--epochs 1 --max_feeds 1200000 --train_eval 200000 --d 256 --nc 3 --hmax 128 --budget 60000 --bmax 512 --lr 1e-3 --eta 0.3 --pos_w 3 --lam 0.25 --cf --xfr f5w --xf covis2,ist2c --emb_cpu --workers 4 --eval_every 1000"
python src/nn3.py --name h2k8_s1 --seed 1 --kappa -8 $C > logs/h2k8_s1.log 2>&1 &
python src/nn3.py --name h2k8_s2 --seed 2 --kappa -8 $C > logs/h2k8_s2.log 2>&1 &
python src/nn3.py --name h2k3_s1 --seed 1 --kappa -3 $C > logs/h2k3_s1.log 2>&1 &
wait
echo chain_h2 done
