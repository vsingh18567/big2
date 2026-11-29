#!/bin/zsh
# Final held-out evaluation, v2 (widened policy net + tempered belief weighting). Same held-out seed as v1.
# Usage: experiments/final_eval2.sh [OUT_DIR]
cd /Users/vikramsingh/Desktop/coding/big2
OUT=${1:-experiments/final_v2}
mkdir -p $OUT
SEED=20261129
FAST=models/policy.bin
BEST=$(.venv/bin/python -c "from big2.bot.harness import resolve_spec; print(resolve_spec('best'))")
echo "$(date) best spec: $BEST" >> $OUT/progress.log

echo "$(date) fast net, Rust duplicate eval (5000 deals = 20000 games per opponent)" >> $OUT/progress.log
./big2-bot/target/release/eval --bot net:$FAST --opp smart,greedy,random,net:models/policy_small.bin --deals 5000 --seed $SEED --threads 14 \
  > $OUT/fast_rust.jsonl
echo "$(date) fast net, official Python harness (2000 games per opponent)" >> $OUT/progress.log
for o in smart greedy random; do
  .venv/bin/python -m big2.bot.harness --spec fast --opponent $o --games 2000 --seed $SEED >> $OUT/fast_official.jsonl
done

for o in smart greedy random; do
  N=${(P)${:-${(U)o}_GAMES}:-500}
  echo "$(date) best vs $o ($N games, official harness)" >> $OUT/progress.log
  .venv/bin/python -m big2.bot.harness --spec best --opponent $o --games $N --seed $SEED >> $OUT/best_official.jsonl
done

echo "$(date) best vs 3x fast net (Rust, sequential games, full budget)" >> $OUT/progress.log
./big2-bot/target/release/eval --bot "$BEST" --opp net:$FAST --deals ${NET_DEALS:-150} --seed $SEED --threads 1 \
  --dump $OUT/best_vs_net > $OUT/best_vs_net.jsonl
echo "$(date) all done" >> $OUT/progress.log
