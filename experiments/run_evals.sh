#!/bin/zsh
# Usage: run_evals.sh TAG DEALS OPP BOTSPEC... ; appends JSON lines to experiments/evals.jsonl,
# per-game dumps to experiments/dumps/<tag>__<sanitized spec>.<opp>.csv
TAG=$1; DEALS=$2; OPP=$3; shift 3
for B in "$@"; do
  NAME=$(echo "$B" | sed -E 's#experiments/(runs|exit)/##g; s#[/:+=]#_#g')
  R=$(./big2-bot/target/release/eval --bot "$B" --opp "$OPP" --deals $DEALS --seed ${SEED:-5} --threads ${THREADS:-14} --dump "experiments/dumps/${TAG}__${NAME}")
  echo "$R" | sed "s/^{/{\"tag\": \"$TAG\", /" >> experiments/evals.jsonl
  echo "$R"
done
