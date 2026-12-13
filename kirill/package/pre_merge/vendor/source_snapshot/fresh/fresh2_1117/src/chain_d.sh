cd work/fresh2_1117
until grep -q "chain_c done" logs/chain_c.log; do sleep 30; done
F="--d 384 --nc 4 --nh 2 --hmax 256 --drop 0.2 --wd 0.1 --cf --xfr f5w --eta 0.3 --pos_w 3 --kappa 1 --lam 0.25 --budget 80000 --bmax 1024 --emb_cpu --workers 5 --lr 1e-4 --warm 200 --epochs 1 --eval_every 400 --val_budget 40000 --save_last_pred --predict_test"
AB="--init work/fresh_1113/runs/full_ab/best.pt"
python src/nn2.py --name d_ab_cd05 --seed 1 $AB --xf covis2,ist2 --colddrop 0.5 --max_feeds 600000 $F > logs/d_ab_cd05.log 2>&1 &
python src/nn2.py --name d_ab_cd03L --seed 1 $AB --xf covis2,ist2 --colddrop 0.3 --max_feeds 1500000 $F > logs/d_ab_cd03L.log 2>&1 &
wait
python src/nn2.py --name d_ab_ist2c --seed 1 $AB --xf covis2,ist2c --max_feeds 600000 $F > logs/d_ab_ist2c.log 2>&1 &
python src/nn2.py --name d_ab_cd03_s2 --seed 2 $AB --xf covis2,ist2 --colddrop 0.3 --max_feeds 600000 $F > logs/d_ab_cd03_s2.log 2>&1 &
wait
echo chain_d done
