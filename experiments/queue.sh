#!/bin/zsh
# Sequential job queue: append shell commands (one per line) to experiments/queue.txt.
cd /Users/vikramsingh/Desktop/coding/big2
touch experiments/queue.txt
while true; do
  CMD=$(head -n 1 experiments/queue.txt)
  if [ -z "$CMD" ]; then sleep 10; continue; fi
  tail -n +2 experiments/queue.txt > experiments/queue.tmp && mv experiments/queue.tmp experiments/queue.txt
  echo "$(date '+%H:%M:%S') START $CMD" >> experiments/logs/queue.log
  eval "$CMD" >> experiments/logs/queue.log 2>&1
  echo "$(date '+%H:%M:%S') END" >> experiments/logs/queue.log
done
