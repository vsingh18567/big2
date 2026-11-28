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

### E1 ppo_a — PPO baseline (18:08)
3x512 tower, joint 256 + head 128. 8000 games/iter, 3 epochs, mb 8192, lr 3e-4, ent 0.01, temp 1, lam 0.95,
loser reward -0.5*cards/13, pool self 0.8 / smart 0.05 / greedy 0.05 / past-snapshots 0.1.
- Learns very fast: it10 smart 0.42 / greedy 0.61 / random 0.86 (500 duplicate deals = 2000 games each).
- Then plateaus vs heuristics: it20–80 smart 0.45–0.47, greedy 0.59–0.61, random 0.82–0.86. Entropy collapses to ~0.35 by it50.
- Self-play progress is real but slow: it80 vs 3x it20 = 0.276 [0.263, 0.290]; vs 3x it40 = 0.267.

### E2 ppo_b — loser card penalty 0.1 instead of 0.5 (18:12)
Same as ppo_a otherwise (seed 2). Early evals similar (it29 smart 0.445).

### Harness checks
- `big2/bot/harness.py` adapter (rebuilds public history from the 16-slot window) reproduces the Rust eval exactly:
  net:a40 vs smart, 400 games seed 7 → 0.49 / reward 0.3323 in both.

### S1 search scaling (a40 = ppo_a it40 snapshot, vs 3x smart, 200 duplicate deals)
| bot | win | ms/dec (1 thread) |
|---|---:|---:|
| net argmax | 0.461 | 0.08 |
| search 8 worlds k6 (unbatched) | 0.406 | 64 |
| search 32 worlds k6 (unbatched, 300 deals, it20 net) | 0.492 vs net 0.461 | 259 |
Batched lockstep rollouts with Accelerate sgemm: 6.6x faster per rollout (32 worlds: 403 → 61 ms).
| search 128 worlds k6 batch64 | **0.549** [0.514, 0.583] | 214 |
| search 128 worlds k6 batch64 rtemp 0.5 | 0.546 | 209 |
→ Search is a large win (+8.8 pts over the same net) and scales with worlds; rollout temperature 0.5 vs 1.0 is a wash.

### E2 result
ppo_b (loser penalty 0.1) tracked ppo_a closely (it69 smart 0.479 vs ppo_a it69 0.470): no clear effect. Stopped at it69
to free the GPU for E3.

### E3 ppo_c — privileged critic (18:33)
Separate training-only critic sees state + the 3 hidden hands (156 bits); GAE recomputed in Python from critic values.
Policy (and its own value head, used for search truncation) remain information-legal. Otherwise = ppo_a.
Hypothesis: lower-variance advantages → faster PPO progress past the it20–100 plateau.

### X0 expert iteration round 0 (18:30)
`gen_exit`: self-play where learner seats use search (64 worlds, k6, minp 0.01) on ppo_a it100; records per-candidate
search Q. `distill.py`: CE toward softmax(Q/tau) + value MSE toward mix of outcome and search value.
