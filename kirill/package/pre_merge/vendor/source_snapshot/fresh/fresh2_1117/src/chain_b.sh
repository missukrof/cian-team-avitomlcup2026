cd work/fresh2_1117
until grep -q "chain_a done" logs/chain_a.log; do sleep 30; done
F="--init work/fresh_1113/runs/full_ab/best.pt --d 384 --nc 4 --nh 2 --hmax 256 --drop 0.2 --wd 0.1 --cf --xf covis2,ist2 --xfr f5w --eta 0.3 --pos_w 3 --kappa 1 --lam 0.25 --budget 80000 --bmax 1024 --emb_cpu --workers 4 --lr 1e-4 --warm 200 --epochs 1 --max_feeds 600000 --eval_every 400 --val_budget 40000 --save_last_pred"
python src/nn2.py --name b_ctrl_s1 --seed 1 $F > logs/b_ctrl_s1.log 2>&1 &
python src/nn2.py --name b_rec_s1 --seed 1 --days 17,18,19 $F > logs/b_rec_s1.log 2>&1 &
wait
python src/nn2.py --name b_pl1_s1 --seed 1 --pl test,val --pl_valday 1 --pl_every 2 $F > logs/b_pl1_s1.log 2>&1 &
python src/nn2.py --name b_pl0_s1 --seed 1 --pl test,val --pl_valday 0 --pl_every 2 $F > logs/b_pl0_s1.log 2>&1 &
wait
echo chain_b done
