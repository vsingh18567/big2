#!/bin/zsh
# Final held-out evaluation. Seeds below were never used during development
# (dev used 5, 7, 31, 77, 999, 4242, 12345).
# Usage: experiments/final_eval.sh [OUT_DIR]
cd /Users/vikramsingh/Desktop/coding/big2
OUT=${1:-experiments/final}
mkdir -p $OUT
SEED=20261129
FAST=models/policy.bin
BEST="search:net=models/policy.bin+rollnet=models/rollout.bin+ms=950+threads=14+batch=16+k=8+minp=0.01+lw=0.02"

echo "$(date) fast net, Rust duplicate eval (5000 deals = 20000 games per opponent)" >> $OUT/progress.log
./big2-bot/target/release/eval --bot net:$FAST --opp smart,greedy,random --deals 5000 --seed $SEED --threads 14 \
  > $OUT/fast_rust.jsonl

echo "$(date) fast net, official Python harness (2000 games per opponent)" >> $OUT/progress.log
for o in smart greedy random; do
  .venv/bin/python -m big2.bot.harness --spec fast --opponent $o --games 2000 --seed $SEED >> $OUT/fast_official.jsonl
done

echo "$(date) best (search ~1 s/move, 14 threads), official Python harness" >> $OUT/progress.log
.venv/bin/python -m big2.bot.harness --spec best --opponent smart --games ${SMART_GAMES:-500} --seed $SEED >> $OUT/best_official.jsonl
echo "$(date) best vs smart done" >> $OUT/progress.log
.venv/bin/python -m big2.bot.harness --spec best --opponent greedy --games ${GREEDY_GAMES:-300} --seed $SEED >> $OUT/best_official.jsonl
echo "$(date) best vs greedy done" >> $OUT/progress.log
.venv/bin/python -m big2.bot.harness --spec best --opponent random --games ${RANDOM_GAMES:-300} --seed $SEED >> $OUT/best_official.jsonl
echo "$(date) best vs random done" >> $OUT/progress.log

echo "$(date) best vs 3x fast net (Rust, sequential games, full budget)" >> $OUT/progress.log
./big2-bot/target/release/eval --bot "$BEST" --opp net:$FAST --deals ${NET_DEALS:-60} --seed $SEED --threads 1 \
  > $OUT/best_vs_net.jsonl
echo "$(date) all done" >> $OUT/progress.log
