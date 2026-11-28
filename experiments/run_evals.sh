#!/bin/zsh
# Usage: run_evals.sh TAG DEALS OPP BOTSPEC... ; appends JSON lines to experiments/evals.jsonl
TAG=$1; DEALS=$2; OPP=$3; shift 3
for B in "$@"; do
  R=$(./big2-bot/target/release/eval --bot "$B" --opp "$OPP" --deals $DEALS --seed ${SEED:-5} --threads ${THREADS:-14})
  echo "$R" | sed "s/^{/{\"tag\": \"$TAG\", /" >> experiments/evals.jsonl
  echo "$R"
done
