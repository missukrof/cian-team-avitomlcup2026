cd work/fresh3_1117
A="--init work/fresh2_1117/runs/full_ist2c/ema.pt --d 384 --nc 4 --nh 2 --heads 8 --hmax 256 --drop 0.2 --wd 0.1 --cf --xf covis2,ist2c --xfr f5w --eta 0.3 --pos_w 3 --kappa 1 --lam 0.25 --emb_cpu --workers 4 --nfolds -1"
python src/nn3.py --name h7v_f0 --train_split val --fold 0 --lr 3e-5 --warm 20 --epochs 10 --budget 20000 --bmax 256 --val_budget 40000 --eval_every 50 --seed 1 $A > logs/h7v_f0.log 2>&1 &
python src/nn3.py --name h7v_f1 --train_split val --fold 1 --lr 3e-5 --warm 20 --epochs 10 --budget 20000 --bmax 256 --val_budget 40000 --eval_every 50 --seed 1 $A > logs/h7v_f1.log 2>&1 &
python src/nn3.py --name h7m_f0 --mix_every 2 --fold 0 --lr 1e-4 --warm 200 --epochs 1 --max_feeds 300000 --budget 80000 --bmax 1024 --val_budget 40000 --eval_every 200 --seed 1 $A > logs/h7m_f0.log 2>&1 &
wait
echo chain_h7 done
