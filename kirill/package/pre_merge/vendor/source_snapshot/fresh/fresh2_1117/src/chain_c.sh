cd work/fresh2_1117
until grep -q "chain_b done" logs/chain_b.log; do sleep 30; done
until grep -q "written" logs/ist2c.log; do sleep 30; done
C="--epochs 1 --max_feeds 1200000 --train_eval 200000 --d 256 --nc 3 --hmax 128 --budget 60000 --bmax 512 --lr 1e-3 --eta 0.3 --pos_w 3 --kappa 1 --lam 0.25 --cf --xfr f5w --emb_cpu --workers 4 --eval_every 1000"
F="--init work/fresh_1113/runs/full_ab/best.pt --d 384 --nc 4 --nh 2 --hmax 256 --drop 0.2 --wd 0.1 --cf --xf covis2,ist2 --xfr f5w --eta 0.3 --pos_w 3 --kappa 1 --lam 0.25 --budget 80000 --bmax 1024 --emb_cpu --workers 4 --lr 1e-4 --warm 200 --epochs 1 --max_feeds 600000 --eval_every 400 --val_budget 40000 --save_last_pred"
python src/nn2.py --name c_ist2c_s1 --seed 1 --xf covis2,ist2c $C > logs/c_ist2c_s1.log 2>&1 &
python src/nn2.py --name c_ist2c_cd03_s1 --seed 1 --xf covis2,ist2c --colddrop 0.3 $C > logs/c_ist2c_cd03_s1.log 2>&1 &
python src/nn2.py --name b_cd03_s1 --seed 1 --colddrop 0.3 $F > logs/b_cd03_s1.log 2>&1 &
wait
python src/nn2.py --name c_cd03ist_s1 --seed 1 --xf covis2,ist2 --colddrop 0.3 --cd_parts ist2 $C > logs/c_cd03ist_s1.log 2>&1 &
python src/nn2.py --name c_cd03pop_s1 --seed 1 --xf covis2,ist2 --colddrop 0.3 --cd_parts covis,cf $C > logs/c_cd03pop_s1.log 2>&1 &
python src/nn2.py --name c_ist2c_s2 --seed 2 --xf covis2,ist2c $C > logs/c_ist2c_s2.log 2>&1 &
wait
python src/nn2.py --name c_ist2c_cd03_s2 --seed 2 --xf covis2,ist2c --colddrop 0.3 $C > logs/c_ist2c_cd03_s2.log 2>&1 &
python src/nn2.py --name c_cd03ist_s2 --seed 2 --xf covis2,ist2 --colddrop 0.3 --cd_parts ist2 $C > logs/c_cd03ist_s2.log 2>&1 &
python src/nn2.py --name c_cd03pop_s2 --seed 2 --xf covis2,ist2 --colddrop 0.3 --cd_parts covis,cf $C > logs/c_cd03pop_s2.log 2>&1 &
wait
echo chain_c done
