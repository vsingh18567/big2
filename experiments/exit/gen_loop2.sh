#!/bin/zsh
# Usage: gen_loop2.sh PREFIX CHUNKS THREADS  (root g2.bin, rollouts roll256)
PREFIX=$1; CHUNKS=$2; THREADS=$3
for i in $(seq 1 $CHUNKS); do
  ./big2-bot/target/release/gen_exit --search "net=experiments/exit/g2.bin+rollnet=experiments/runs/roll256.bin+worlds=256+k=6+batch=64+minp=0.01+lw=0" \
    --out experiments/exit/${PREFIX}_$i --games 4000 --threads $THREADS --seed $((7000*i + 11)) --lw 0.1 \
    --pool "self:0.6,smart:0.15,greedy:0.1,random:0.05,net:experiments/runs/a140.bin:1.0:0.1" >> experiments/logs/gen_${PREFIX}.log 2>&1
done
