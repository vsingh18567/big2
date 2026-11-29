#!/bin/zsh
# Best-response bracket runs (after the final eval frees the CPU).
cd /Users/vikramsingh/Desktop/coding/big2
until grep -q "all done" experiments/final/progress.log; do sleep 30; done
O=./big2-bot/target/release/oracle
for opp in greedy random smart; do
  $O --play --opp $opp --deals 250 --threads 14 --solves 512 --pool 1024 --seed 20261129 >> experiments/final/br.jsonl
  $O --play --perfect --opp $opp --deals 250 --threads 14 --solves 512 --seed 20261129 >> experiments/final/br.jsonl
done
echo done >> experiments/final/br.jsonl
