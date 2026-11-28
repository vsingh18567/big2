# Big 2 bot — experiment log

Started 2026-11-28 17:54 EST. Deadline ~2026-11-29 12:54 EST. Hardware: M5 Pro (5P+10E cores, 24 GB), MPS.

## Goal
Strongest 4-player Big 2 bot. Primary metric: win rate with one bot seat vs 3 copies of a fixed opponent
(random / greedy / smart), seat-balanced. README targets: smart 30%+, greedy 60%+, random 80%+.
Prior best in this repo (PPO, old snapshot): random 0.858, greedy 0.651, smart 0.451.
Play-time budget agreed with the user: search allowed at ~1 s/move; also ship a fast network-only bot.

## Infrastructure (built 18:00–19:10)
- `big2-bot/` Rust crate: fast copyable game engine using reference catalog move IDs
  (lockstep-tested against `big2_rust::Big2Env` over 3000 games: identical legal lists, transitions, rewards),
  exact ports of greedy/smart (verified: identical win rate and reward to the Python harness on 400 games x 4 matchups),
  feature encoder (u8 features + scale vector), CPU NN inference (sparse axpy), self-play data generator with GAE,
  duplicate-deal parallel eval harness.
- `big2/bot/` Python: torch mirror of the network (forward parity 2e-7 with Rust), PPO trainer on MPS.
- Throughput: self-play ~140k decisions/s on 14 threads with a 3x512 tower; PPO iteration of 8000 games ≈ 7.5 s.

## Baselines (Python harness, 400 games, seed 7)
| bot \ opp x3 | random | greedy | smart |
|---|---:|---:|---:|
| random | 0.275 | 0.028 | 0.045 |
| greedy | 0.595 | 0.248 | 0.190 |
| smart  | 0.735 | 0.410 | 0.303 |

## Experiments
