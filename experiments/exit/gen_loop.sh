#!/bin/zsh
# Usage: gen_loop.sh NET_BIN PREFIX CHUNKS THREADS
NET=$1; PREFIX=$2; CHUNKS=$3; THREADS=$4
for i in $(seq 1 $CHUNKS); do
  ./big2-bot/target/release/gen_exit --search "net=$NET+worlds=128+k=6+batch=64+minp=0.01" \
    --out experiments/exit/${PREFIX}_$i --games 2000 --threads $THREADS --seed $((1000*i + 7)) \
    --pool "self:0.8,smart:0.1,greedy:0.1" >> experiments/logs/gen_${PREFIX}.log 2>&1
done
