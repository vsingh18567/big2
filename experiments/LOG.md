# Big 2 bot — experiment log

Started 2026-11-28 17:54 EST. Deadline ~2026-11-29 12:54 EST. Hardware: M5 Pro (5P+10E cores, 24 GB), MPS.

Timestamps (EST): "(YYYY-MM-DD HH:MM)" = when the experiment started; "(logged …)" = backfilled from the
git commit time of that entry (within minutes of when the result was recorded).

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

### E1 ppo_a — PPO baseline (2026-11-28 18:08)
3x512 tower, joint 256 + head 128. 8000 games/iter, 3 epochs, mb 8192, lr 3e-4, ent 0.01, temp 1, lam 0.95,
loser reward -0.5*cards/13, pool self 0.8 / smart 0.05 / greedy 0.05 / past-snapshots 0.1.
- Learns very fast: it10 smart 0.42 / greedy 0.61 / random 0.86 (500 duplicate deals = 2000 games each).
- Then plateaus vs heuristics: it20–80 smart 0.45–0.47, greedy 0.59–0.61, random 0.82–0.86. Entropy collapses to ~0.35 by it50.
- Self-play progress is real but slow: it80 vs 3x it20 = 0.276 [0.263, 0.290]; vs 3x it40 = 0.267.

### E2 ppo_b — loser card penalty 0.1 instead of 0.5 (2026-11-28 18:12)
Same as ppo_a otherwise (seed 2). Early evals similar (it29 smart 0.445).

### Harness checks (logged 2026-11-28 18:30)
- `big2/bot/harness.py` adapter (rebuilds public history from the 16-slot window) reproduces the Rust eval exactly:
  net:a40 vs smart, 400 games seed 7 → 0.49 / reward 0.3323 in both.

### S1 search scaling (a40 = ppo_a it40 snapshot, vs 3x smart, 200 duplicate deals) (logged 2026-11-28 18:30)
| bot | win | ms/dec (1 thread) |
|---|---:|---:|
| net argmax | 0.461 | 0.08 |
| search 8 worlds k6 (unbatched) | 0.406 | 64 |
| search 32 worlds k6 (unbatched, 300 deals, it20 net) | 0.492 vs net 0.461 | 259 |
Batched lockstep rollouts with Accelerate sgemm: 6.6x faster per rollout (32 worlds: 403 → 61 ms).
| search 128 worlds k6 batch64 | **0.549** [0.514, 0.583] | 214 |
| search 128 worlds k6 batch64 rtemp 0.5 | 0.546 | 209 |
→ Search is a large win (+8.8 pts over the same net) and scales with worlds; rollout temperature 0.5 vs 1.0 is a wash.

### E2 result (logged 2026-11-28 18:30)
ppo_b (loser penalty 0.1) tracked ppo_a closely (it69 smart 0.479 vs ppo_a it69 0.470): no clear effect. Stopped at it69
to free the GPU for E3.

### E3 ppo_c — privileged critic (2026-11-28 18:33)
Separate training-only critic sees state + the 3 hidden hands (156 bits); GAE recomputed in Python from critic values.
Policy (and its own value head, used for search truncation) remain information-legal. Otherwise = ppo_a.
Hypothesis: lower-variance advantages → faster PPO progress past the it20–100 plateau.

### X0 expert iteration round 0 (2026-11-28 18:30)
`gen_exit`: self-play where learner seats use search (64 worlds, k6, minp 0.01) on ppo_a it100; records per-candidate
search Q. `distill.py`: CE toward softmax(Q/tau) + value MSE toward mix of outcome and search value.
- Round 0 data: 3000 games, 42,850 searched decisions (minp 0.01 skips ~60% of decisions), 457 s on 8 threads
  (≈94 searched decisions/s). Search player vs heuristic pool: 0.584 win.
- Distillation (tau 0.05, 4 epochs, lr 1e-4): val CE 1.40 → 1.09 but argmax agreement only 0.54 → 0.55.
  Net-only eval: base it100 smart 0.480 / greedy 0.609 / random 0.835; distilled 0.482 / 0.613 / 0.843 → **no gain**.
  Diagnosis: 64-world Q estimates have SE ≈ 0.075 per candidate vs typical Q gaps of a few hundredths, so
  softmax(Q/0.05) targets are mostly noise; 43k decisions is also small. Shelved; revisit with more worlds/decision.

### Time-budget search (logged 2026-11-28 18:45)
`ms=1000+threads=14+batch=16`: ~3000 worlds per searched decision under load, 980 ms mean / 1065 ms max
(adaptive stop predicts the next chunk's duration).

### Misc (2026-11-28 18:40)
- `show` viewer: it120 net plays sensibly (pairs off low cards, saves 2♣ for control, passes correctly).
- Rollout cost: network ≈70% of rollout time with the 3x512 net (random-weight timing: 3x512 340 ms, 2x256 222 ms,
  2x128 99 ms per 128-world decision). → distilling a 2x256 rollout net (`distill_policy.py`, run roll256).
- GPU only ~55% utilised with 2 PPO runs + distill: learners are launch-overhead bound, so extra runs are cheap.

### E4 ppo_d — bigger net (2026-11-28 18:42)
4x1024 tower, joint 512, head 256; otherwise ppo_a. ~5x inference cost; iteration ~60 s under load (vs ~8–20 s).

### S2 search variants (a40, vs 3x smart, 200 duplicate deals = 800 games; uniform-world baseline 0.549) (logged 2026-11-28 19:16)
| variant | win | ms/dec |
|---|---:|---:|
| 512 worlds k6 | **0.581** [0.547, 0.615] | 1437 |
| belief=4 bbeta=1 (importance-resampled worlds by policy likelihood of history) | 0.464 | 672 |
| belief=4 bbeta=0.5 | 0.513 | 808 |
→ Belief weighting with our own policy as the opponent model *hurts* vs smart (deterministic, unlike our policy):
weights collapse onto few worlds (low ESS) and the model is wrong. Dropped.
- Distilled 2x256 rollout net (roll256, teacher it140 0.48): net-only 0.463 vs smart.
| depth=1 (value-head truncation at my 2nd future decision) | 0.501 | 131 |
| depth=3 | 0.553 | 292 |
→ Value-head truncation loses at depth 1 and saves little at depth 3: keep full rollouts.

### PPO status (2026-11-28 19:00)
- ppo_a it189: smart 0.487 / greedy 0.616 / random 0.829 — plateau since ~it100; random slowly dropping (narrowing).
- ppo_c (privileged critic) it69 0.470 = ppo_a it69 0.470; critic EV 0.43 ≈ actor EV → returns dominated by future-play
  noise, not hidden cards. No benefit so far.
- ppo_d (4x1024) it29 0.449 vs ppo_a it29 0.468, 2x slower per iteration → stopped.
- 3 concurrent learners slow every iteration to ~30 s (GPU 3-way share + CPU load from search evals/generation).

### E5 ppo_e — diverse pool fine-tune from ppo_a it180 (2026-11-28 19:02)
pool self 0.6 / smart 0.1 / greedy 0.05 / random 0.05 / past 0.2, entropy 0.02.
| k=10 | 0.548 | 558 |
| k=3 | 0.551 | 225 |
→ k (number of top-prior candidates searched) 3/6/10 all equal within noise.

### S3 rollout net (root a140 = ppo_a it140; vs smart, 200 deals) (logged 2026-11-28 19:16)
| config | win | ms/dec |
|---|---:|---:|
| 128 worlds, rollouts with a140 (3x512) | 0.551 | 438 |
| 128 worlds, rollouts with roll256 (2x256 distilled) | 0.548 | 129 |
| 256 worlds, roll256 | 0.556 | 297 |
→ Distilled rollout net ≈ same strength per world at ~3x the speed. (a140 vs a40 as root: 0.551 vs 0.549 — a slightly
stronger net adds little; worlds matter more.)

### E5/E6 results (2026-11-28 19:17)
- ppo_e (diverse pool, from ppo_a it180): it39 smart **0.516** / greedy **0.661** / random 0.850 (ppo_a it229: 0.483 / 0.632 / 0.826).
  Not just exploitation: ppo_e it40 vs 3x ppo_a it220 = 0.258 [0.247, 0.269]; ppo_a vs 3x ppo_e = 0.246.
- ppo_f (lr 1e-4→2e-5, 16k games/iter, mb 16384, from ppo_a it200): it9 smart 0.500 / greedy 0.644 — LR was too high.
- ppo_a stopped at it~230 (plateau).

### E7 ppo_g — diverse pool + annealed lr, from ppo_e it40 (2026-11-28 19:18)

### X1 expert iteration round 1 (2026-11-28 19:20)
Data: g0 (43k decisions) + 2 chunks of 128-world search on ppo_a it160 (54k) = 97k decisions; search player vs pool 0.59–0.65.
Init ppo_a it160 (smart 0.486 / greedy 0.620 / random —).
| tau | val agree | smart | greedy | random |
|---|---:|---:|---:|---:|
| 0.02 (eps 0.1) | 0.567 → 0.581 | 0.492 | 0.646 | 0.867 |
| 0.1 (eps 0.1) | 0.641 → 0.629 | 0.486 | 0.635 | 0.859 |
→ Marginal (+0.5 smart, +2.5 greedy; borderline vs CI ±2.2). Much less than the diverse-pool PPO fine-tune at a fraction
of the cost. Parked; candidate for a large overnight run on the final net.
| 1024 worlds, roll256 | 0.566 [0.532, 0.600] | 895 |
→ Diminishing returns past ~256–512 worlds (0.549 → 0.556 → 0.566/0.581, all within ±3.5%). PIMC with our policy as
the opponent model saturates; the network quality is the remaining lever.
- Batched inference now uses sgemm for the u8 input layers too (sparse axpy was the hotspot): ~2x faster rollouts.
  Time mode: ~5300 worlds per decision in 500 ms on 8 threads (under load). VECLIB_MAXIMUM_THREADS makes no difference.

### PPO status (2026-11-28 19:30)
- ppo_g it19: smart **0.518** / greedy **0.672** / random 0.852 (best). ppo_e it79 0.498 / 0.666; ppo_f it39 0.503 / 0.657.
- ppo_f stopped (dominated by ppo_g). New: ppo_h = ppo_g recipe from ppo_g it20 with loser penalty 0.1.
| 2048 worlds, roll256 | 0.569 [0.534, 0.603] | 1156 |
→ Saturated at ≈0.57 for this net (1024 → 2048 no change).

### S4 search outcome weight lw (root a140, roll256, 256 worlds, vs smart 200 deals) (logged 2026-11-28 19:53)
| lw (loser outcome = -lw*cards/13) | win | avg reward |
|---|---:|---:|
| 0.5 | 0.556 | — |
| 0.2 | 0.568 | 0.382 |
| 0 | **0.579** | 0.380 |
→ Monotone toward pure win (each step within noise). Use lw=0.05 (pure win + tiny tiebreak to shed cards when lost).
Paired (same deals, `experiments/paired.py`): lw=0 − lw=0.5 = **+0.023 ± 0.018** (significant); lw=0 − lw=0.2 = +0.011 ± 0.013.
→ Final search uses lw=0.02.

### S5 time-budget pruning (ms=250 single thread, minp 0.01, lw 0.5) (logged 2026-11-28 19:53)
no prune 0.545, prune z=2 0.541; paired −0.004 ± 0.017 → no effect; keep it off by default (simpler).
Pairing on duplicate deals shrinks CIs from ±3.5 to ±1.3–1.8 points for 800 games.

### D1 diagnostic: value of a perfect opponent model (NOT used by the bot) (logged 2026-11-28 19:53)
Rollouts where opponents play the actual `smart` heuristic (128 worlds, a140 root, roll256 for my own moves):
**0.625** [0.591, 0.658] vs ≈0.55 with our policy as the opponent model. A correct opponent model is worth ≈+7 points
vs this benchmark, and is also why belief weighting with our policy hurt (wrong likelihood model). Hard-coding the
benchmark heuristic into the bot would be fitting the test rather than playing better Big 2, so it is excluded;
online opponent modelling is the natural next step beyond this project.

### S6 root vs rollout net (vs smart, 256 worlds, lw 0; paired vs a140 root + roll256 rollouts = 0.579) (logged 2026-11-28 20:11)
| root | rollouts | win | paired Δ |
|---|---|---:|---:|
| g60 (ppo_g it60, net-only 0.52) | rollg60 (2x256 from g60) | 0.549 | −0.030 ± 0.029 |
| a140 | a140 (3x512 teacher) | 0.546 | −0.033 ± 0.025 |
| a140 | rollg60 | 0.558 | −0.021 ± 0.027 |
| g60 | roll256 | **0.586** | +0.008 ± 0.014 |
→ The rollout policy matters more than the root, and the best rollout policy is *not* the strongest player:
roll256 (net-only 0.463) beats its own teacher a140 (0.48) as a rollout policy. Smoother/higher-entropy rollouts
average better and model diverse opponents better. Testing rollout temperature next.
Rollout temperature (root g60, paired vs roll256 rtemp 1 = 0.586): roll256 rtemp 1.5 −0.005 ± 0.025, rtemp 2.0
+0.005 ± 0.028; big g60 net as rollout policy at rtemp 1.5: −0.028 ± 0.029. → Temperature is not the explanation;
the small a140-distilled student is simply a better rollout/opponent model than the big nets or the g60 student.

### PPO status (2026-11-28 20:15)
ppo_g it109 0.520 / 0.690 / 0.865; ppo_h (loser penalty 0.1) it69 0.521 / 0.698 / 0.879; ppo_e it219 0.505 / 0.678 / 0.848.
Net-only already beats all README targets (30 / 60 / 80). Net-only plateau ≈0.52 vs smart.

### S7 rollout-opponent mixtures (queued 20:15) (logged 2026-11-28 20:25)
`mix=A|B`: per world, each opponent seat is played by a model drawn from {rollnet, A, B}; `mixonly=1`: opponents only
from the mix list (rollnet plays my seat). roll256_a40 student (teacher ppo_a it40): net-only 0.455.

### X2 expert iteration round 2 (2026-11-28 20:16)
Search is now ~10x cheaper (roll256 rollouts + sgemm): 256 worlds ≈ 40 ms/decision/thread. Generating 40 chunks x 4000
games with root ppo_h it60, rollouts roll256, 256 worlds, k6, minp 0.01, lw 0; pool self 0.6 / smart 0.15 / greedy 0.1 /
random 0.05 / a140 net 0.1; 8 threads.
Results (root g60, 256 worlds, lw 0; paired vs rollnet roll256 = 0.586):
- rollnet rolla40 (student of ppo_a it40): 0.593, +0.006 ± 0.026 → as good as roll256.
- **BUG found**: first mix runs scored 0.496 / 0.505 / mixonly 0.323. Cause: in `rollout_mixed` each model group was
  selected by the game's *current* turn while iterating models, so a game stepped in model 0's group could be picked
  up again by model 1's group in the same pass with a stale legal list (silently corrupting the game). Fixed by
  assigning row→model before stepping, plus a hard assert that the legal list belongs to the player to act.
  Unmixed rollouts (all earlier results, ExIt generation) were unaffected (single group). Mix tests re-queued.
After the fix (root g60, paired vs roll256 = 0.586): mix roll256+rolla40 0.589 (+0.003 ± 0.025); g60 for my seat +
roll256 opponents (mixonly) 0.571 (−0.015 ± 0.027). → No gain from opponent-model mixtures. Final rollout policy: roll256.

### S8 search vs other opponents (root g60, roll256, 256 worlds, lw 0; 200 deals, seed 5) (logged 2026-11-28 20:46)
| opponent | net-only g60 | search | Δ |
|---|---:|---:|---:|
| smart | 0.52 | 0.586 | ≈+7 |
| greedy | 0.700 | 0.709 | +0.9 |
| random | 0.867 | 0.893 | +2.6 |
→ Search helps far less vs greedy/random: rollouts model opponents as our (competent) policy, which matches smart
better than greedy (always lowest) or random. Testing blending the net prior into the final choice
(score = Q + c·log prior), since the net was trained against these heuristics.
### E9 ppo_i — heavier heuristic pool (self 0.3 / smart 0.2 / greedy 0.15 / random 0.15 / past 0.2) from ppo_h it80 (2026-11-28 20:50)
| 3x net g60 (our own strong policy) | 0.25 (parity) | **0.294** [0.263, 0.326] | +4.4 |
→ Search is also clearly stronger than equal-strength network opponents (≈17% relative), not just vs heuristics.

### PPO status (2026-11-28 21:00)
ppo_h it119 0.531 / 0.697 / 0.883; ppo_i it19 0.530 / 0.708 / 0.886; ppo_g it189 0.518 / 0.698 / 0.864 → ppo_g stopped.
ExIt round 2: 4 chunks, 165k searched decisions in 37 min (search player vs pool ≈0.60).

### S9 blend net prior into the final choice (score = Q + c·log prior), paired vs c=0 (logged 2026-11-28 21:02)
| opp | c=0.02 | c=0.05 |
|---|---:|---:|
| greedy | +0.023 ± 0.027 | +0.030 ± 0.028 |
| random | +0.001 ± 0.022 | −0.015 ± 0.024 |
| smart | −0.011 ± 0.029 | −0.025 ± 0.030 |
→ Trades greedy for smart; no net gain. Keep c=0.

### X2 result (2026-11-28 21:05)
Distilled 165k round-2 decisions (256-world search with roll256 rollouts) into ppo_h it60 (tau 0.02, eps 0.1, 3 epochs):
val agree 0.594 → 0.602; net-only smart 0.520 / greedy 0.695 / random 0.887 vs base 0.521 / 0.691 / 0.883 → **no gain**.
The net already agrees with search where search is confident; the disagreements are near-ties dominated by rollout
noise, so there is little learnable signal. ExIt abandoned; generation stopped to free CPU.

### D2 opponent-model ceilings vs greedy / random (diagnostic only, 128 worlds, root g60) (logged 2026-11-28 21:06)
True-heuristic opponent rollouts: greedy **0.801** (vs 0.709 with our policy as the model, ≈+9), random **0.933**
(vs 0.893, ≈+4). Opponent modelling is the dominant remaining lever against these fixed benchmarks. Learning it
legitimately would need either revealed hands (not exposed by the simulator) or EM over sampled worlds; out of scope.

### E10 bigger net via warm start (2026-11-28 21:05)
Distil ppo_h it120 → 4x1024 / joint 512 / head 256 student (`big_from_h`), then PPO fine-tune with the ppo_h recipe.

### Net-only comparison, 2000 duplicate deals (8000 games/opponent, CI ≈ ±1.1), seed 4242 (logged 2026-11-28 21:06)
| net | smart | greedy | random |
|---|---:|---:|---:|
| ppo_i it40 | **0.534** | **0.745** | **0.893** |
| ppo_h it120 | 0.530 | 0.729 | 0.890 |
| ppo_h it80 | 0.528 | 0.718 | 0.884 |
| ppo_g it60 | 0.513 | 0.705 | 0.868 |
Head-to-head (8000 games): ppo_i vs 3x ppo_h 0.245 [0.235, 0.254]; ppo_h vs 3x ppo_i 0.256 → ppo_i trades ≈1 pt of
self-play strength for heuristic exploitation.

### S10 root ppo_i it40 vs ppo_g it60 (roll256, 256 worlds, paired, 200 deals) (logged 2026-11-28 21:36)
smart 0.591 (+0.005 ± 0.009), greedy 0.715 (+0.006 ± 0.012), random 0.901 (+0.009 ± 0.007). The root net only chooses
the candidate set, so a better root adds little. Search currently: **smart 0.591 / greedy 0.715 / random 0.901**.

### Where things stand (2026-11-28 21:15)
- Search is saturated in this paradigm (worlds, k, temperature, truncation, mixtures, prior blending all flat).
  The dominant remaining gap is the opponent model (D1/D2), which is deliberately not fitted to the benchmark.
- Remaining live experiments: warm-started big net (E10), rollout student from ppo_h (rollcmp, 400 deals), continued PPO.
- Final held-out evaluation (`experiments/final_eval.sh`) planned for ~07:00–08:00.

### S11 rollout student of ppo_h it120 vs roll256 (root i40, 400 deals seed 31, paired) (logged 2026-11-28 21:36)
rollh120 0.553 vs roll256 0.576: **−0.023 ± 0.020**. Students of the heuristic-pool nets (g60, h120) are consistently
worse rollout policies than the a-family student. Keep roll256.

### E11 learned style-conditioned opponent model (2026-11-28 21:20)
Motivation: D1/D2 show the opponent model is the dominant lever. Instead of hard-coding the benchmark heuristics, learn
a single opponent model by behaviour cloning on a *population* (our nets ppo_h/ppo_i/ppo_a-it40/roll256 sampled at
temp 1, plus smart/greedy/random — the same kind of exposure the PPO pool already has), conditioned on public
per-player style statistics (`style.rs`: response pass rate, mean overshoot when beating, lead-type mix, mean lead
rank, early high-card rate). In rollouts the model plays the opponent seats with each opponent's *observed* style.
- Data: 40k games, 1.23M decisions (19 s). Model 2x256 (`bc.py`), 6 epochs.
- Val accuracy / NLL by population member (with style → without style):
  smart 0.850 / 0.496 vs 0.824 / 0.574; greedy 0.853 / 0.493 vs 0.805 / 0.633; nets ≈0.68 / 0.8 either way;
  random 0.277 / 1.93 (unpredictable, as expected). Style features identify the deterministic players.
- Search with the opponent model playing all opponent seats in rollouts (`mix=oppext+mixonly=1`, roll256 for my seat,
  root i40, 256 worlds), paired vs the same search without it:
  | vs | without | with opp model | Δ |
  |---|---:|---:|---:|
  | smart | 0.591 | **0.623** | +0.031 ± 0.029 |
  | greedy | 0.715 | **0.791** | +0.076 ± 0.026 |
  | random | 0.901 | **0.921** | +0.020 ± 0.022 |
  | 3x net g60 (argmax) | 0.294 | 0.263 | **−0.031 ± 0.029** |
  Near the diagnostic ceilings vs heuristics, but *worse* vs our own net. Likely cause: the population only contained
  temperature-1 sampled nets, while the eval opponent plays argmax (a deterministic style the model never saw).
  → pop3/pop4 add argmax nets (h120, i40, g60, a140) to the population; retraining (opp_v2).
- opp_v2 (population incl. argmax nets), mixonly: smart +0.030 ± 0.029, greedy +0.073 ± 0.027, random +0.008 ± 0.021;
  vs 3x net g60 still −0.023 ± 0.028.
- Per-opponent Bayesian model selection (`select=64`: log-mean-exp over 64 worlds of each opponent's history likelihood
  under roll256 vs the opponent model): vs 3x net −0.016 ± 0.027 — better, still negative.
- Why: per-decision NLL (pop4 held-out) roll256 vs opp model — heuristics: smart 1.854 vs 0.494, greedy 2.760 vs 0.501,
  random 4.372 vs 1.962 (opp model better by 1.4–2.4 nats/decision); nets: −0.24 … +0.12. The opp model *does* fit
  some nets slightly better, but a sharper model of a competent player is a worse rollout policy (same effect as
  teacher vs student). → margin of 0.5 nats per observed decision (`smargin=0.5`): opp model only for clearly
  non-self-like players.
- E10 result: 4x1024 student of ppo_h (KL 0.14) net-only 0.516 vs smart; PPO fine-tune (ppo_j) it9 0.518 / 0.690 / 0.884
  at ~170 s/iteration → not viable in the remaining time; stopped. The 3x512 opponent model barely beat 2x256
  (val NLL 0.769 vs 0.788) and is slower in rollouts; keep 2x256.
- `select=64+smargin=0.5` (paired vs no opponent model): smart +0.015 ± 0.028, greedy **+0.063 ± 0.026**,
  random **+0.035 ± 0.023**, 3x net −0.009 ± 0.027 (≈neutral). Keeps most of the heuristic gains while no longer
  hurting vs a competent opponent. Smart gets only half of the always-on gain: identification needs several
  observed decisions → testing a cross-game table prior (`tprior=5`: previous games' per-decision advantage as 5
  pseudo-decisions; the same opponents sit at the table across games, as in real play).
- **Table prior** (`select=64+smargin=0.5+tprior=5`), paired vs no opponent model:
  smart **0.626 (+0.035 ± 0.028)**, greedy **0.804 (+0.089 ± 0.026)**, 3x net 0.291 (−0.003 ± 0.026, neutral).
  Matches the diagnostic ceilings (0.625 / 0.801) without any benchmark code in the bot, at no cost vs competent
  opponents. → adopted for the "best" preset.
### E12 ppo_k — from ppo_i it160, pool self 0.25 / smart 0.25 / greedy 0.15 / random 0.15 / past 0.2, lr 5e-5→1e-5 (2026-11-28 22:01). ppo_h stopped (plateau ≈0.533 / 0.70 / 0.88).
- Belief weighting with the *selected* per-opponent models (`select=512+bsel=1+bbeta=0.5`), paired vs sel2:
  smart −0.034 ± 0.028, greedy −0.011 ± 0.025, 3x net −0.006 ± 0.029 → still hurts (resampling costs more world
  diversity than the likelihood information gains). Belief weighting dropped for good.
- Adopted config (sel3) vs random: **0.939** (+0.038 ± 0.023 vs no opponent model).
- With the opponent model: 1024 worlds vs 256: smart +0.009 ± 0.021, greedy +0.011 ± 0.018; rollnet=i40 (stronger
  policy for my seat *and* self-like opponents): smart +0.014 ± 0.025, greedy +0.018 ± 0.022 (not yet checked vs
  nets, where big rollout nets hurt before) → added `selfnet` so self-like opponents keep roll256 while my seat
  uses the stronger net (candB). opp_v3 = BC on pop1–4 (4.9M decisions, 8 epochs): smart/greedy accuracy
  0.850 / 0.855 (v2: 0.832 / 0.828) (candA).

### E13 ppo_s — style-aware policy (2026-11-28 22:50)
Policy input = state features + the three opponents' public style vectors (510 dims). Warm start from ppo_i (it280) with
zero-initialised weights for the 33 new inputs (verified: identical play, 651/1200 wins both). PPO fine-tune with the
ppo_i pool, so the fast network can learn style-dependent play (it cannot use the search's opponent model).
- candA (opp_v3 instead of v2): smart −0.003 ± 0.024, greedy −0.010 ± 0.020, 3x net −0.004 ± 0.027 → no change.
- candB (opp_v3 + stronger net for my seat, roll256 for self-like opponents): smart +0.001, greedy +0.016 ± 0.020,
  3x net −0.015 ± 0.028 → no clear gain. **Search config frozen**: root = fast net, rollouts roll256, opponent model
  opp_v2 with per-opponent selection (margin 0.5/decision) and table prior (5), k 8, minp 0.01, lw 0.02,
  950 ms on 14 threads.
- **BUG (23:05)**: the first ppo_s run trained from scratch (it0 entropy 1.42, value EV 0.00; smart 0.40–0.43 by it40)
  because a leftover `if a.opp_style ...: pass` in train.py swallowed the `elif a.init:` branch. Fixed and relaunched
  from ppo_i it300 (it0 entropy now 0.275, as expected). Other runs were launched before the edit (ppo_k it0 entropy
  0.311 confirms its warm start).
- ppo_i finished (it299: 0.548 / 0.752 / 0.916); ppo_k it199: 0.556 / 0.750 / 0.907 (500-deal in-training evals).
- Full-budget check (950 ms x 14 threads, sequential games, vs smart, deals 0–99 of seed 5): 0.593 vs the 256-world
  fixed config on the same 400 games 0.598 (−0.005 ± 0.035) → saturated; the 1 s budget is ample.

### Final fast-net selection (2000 duplicate deals = 8000 games per opponent, seed 4242, CI ≈ ±1.1) (logged 2026-11-28 23:33)
| net | smart | greedy | random | vs 3x ppo_h it120 |
|---|---:|---:|---:|---:|
| ppo_i it300 | 0.562 | 0.783 | 0.909 | 0.253 |
| ppo_k it200 | 0.560 | 0.786 | 0.911 | 0.258 |
| ppo_s it100 (style-aware) | **0.567** | **0.789** | 0.909 | **0.260** |
All within noise; ppo_s marginally best on every axis (and above parity vs the self-play-trained ppo_h).


### B1 best-response bracket vs fixed opponents (2026-11-29 01:10)
User question: what would an optimal ("GTO") bot score vs greedy / random? Vs fixed opponents the relevant ceiling is
the *best response* (Nash play does not maximise win rate against weak fixed players). Bracketed by `oracle`:
- Upper bound — perfect-information oracle (sees all hands, knows the policy); exact DFS with failure memoisation,
  8000 games each (seed 20261129), all solved within budget:
  greedy **0.947**, smart **0.891**, random **≤ 0.997** (clairvoyant: also knows random's future draws — loose).
- Lower bound — realisable best-response bot (legal information + known policy): worlds most consistent with the
  observed opponent moves, every candidate solved exactly per world, play the move winning most worlds.
  Ballpark vs greedy 0.81 (100 games); full 1000-game runs queued after the final eval (`experiments/br_runs.sh`).
- Results (seed 20261129, 250 duplicate deals = 1000 games each; `experiments/final/br.jsonl`):

  | vs x3 | realisable best response | perfect-info oracle | our `best` (official harness) |
  |---|---:|---:|---:|
  | greedy | 0.827 | 0.952 | 0.826 |
  | smart | 0.640 | 0.891 (8000 games) | 0.618 |
  | random | 0.813* | 0.831* | 0.938 |

  *The solver treats random as a fixed per-world draw sequence, which is badly wrong for a stochastic opponent, so
  these two rows are not bounds (our bot beats them). Vs the deterministic heuristics our bot is within ~2 points of
  a bot that *knows the opponents' exact code*; the remaining gap to the perfect-info oracle is hidden information.
  Conclusion: little left to gain by exploiting the heuristics further — consistent with the user's guidance
  (2026-11-29 01:20) to optimise general strength, not the benchmarks.

## Final held-out eval (seed 20261129) (2026-11-28 23:33 → 2026-11-29 02:35)
| bot | smart | greedy | random | vs 3x fast net |
|---|---:|---:|---:|---:|
| fast (net only), Rust eval, 20000 games | 0.568 | 0.782 | 0.913 | 0.250 (self) |
| fast (net only), official harness, 2000 games | 0.578 | 0.788 | 0.927 | |
| best (search ~1 s/move), official harness | **0.618** (1000) | **0.826** (500) | **0.938** (500) | 0.263 (400, no opp model) |

## Phase 2: general strength (2026-11-29 02:36 →)
User guidance (01:20): the goal is the best bot, not one overfit to the fixed opponents. From here, decisions are
judged first by strength vs strong opponents (our own nets, leagues), heuristics second.

### L1 network league (1000 duplicate deals per ordered pair, seed 31337; one seat vs 3 copies; 0.25 = parity) (2026-11-29 02:37)
|      | a200 | h120 | i300 | k200 | s200 | g60 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| a200 | - | 0.229 | 0.226 | 0.226 | 0.226 | 0.240 | 0.229 |
| h120 | 0.267 | - | 0.247 | 0.249 | 0.242 | 0.264 | 0.254 |
| i300 | 0.282 | 0.262 | - | 0.246 | 0.244 | 0.263 | 0.260 |
| k200 | 0.278 | 0.263 | 0.257 | - | 0.263 | 0.265 | **0.265** |
| s200 | 0.280 | 0.263 | 0.257 | 0.251 | - | 0.267 | **0.264** |
| g60 | 0.258 | 0.242 | 0.233 | 0.235 | 0.239 | - | 0.241 |
General strength rose monotonically along the training lineage (a → g → h → i → k/s) even though the later runs
used heuristic-heavy pools — the heuristic-pool training did not trade away strength vs strong nets. k200 ≈ s200
(k200 one seat vs 3x s200 = 0.263, s200 vs 3x k200 = 0.251; ±1.35 CI).

### Quick checks (2026-11-29 03:00)
- Sampling vs argmax (shipped net vs 3x itself argmax, 1000 deals): T=0.3 0.250, T=0.6 0.248, T=1.0 0.242 → argmax fine.
- SWA (`experiments/swa.py`, weight average of ppo_s it120–200 or it160–200): vs 3x s200 0.250 / 0.248, vs 3x k200
  0.260, vs smart 0.568 → no gain; the single net is at a plateau for this training recipe.

### E14 ppo_t — general-strength pool (2026-11-29 02:43)
From ppo_s it200 (style-aware). Pool: self 0.3, own past 0.25, k200 0.1, i300 0.05, h120 0.05, smart 0.1, greedy
0.075, random 0.075 (75% networks). lr 1e-4→2e-5, 400 iters. In-training eval vs 3x s200, 3x k200, smart.

### E15 ppo_w — 4x1024 tower via function-preserving widening (2026-11-29 02:51)
`experiments/widen.py`: Net2Net widening of ppo_s it200 (3x512 / joint 256 / head 128 → 4x1024 / joint 512 / head 256;
copied units split their outgoing weights, the 4th layer is an identity map — exact after ReLU). Verified exact
(max |Δlogit| 8e-5; identical wins on 2000 games vs smart). Noise 0.003 on incoming weights to break symmetry
(no measurable strength change). PPO with the ppo_t pool (+ s200 itself 0.05), lr 5e-5→1e-5, 300 iters,
≈28 s/iter under load (vs ≈10 s for 3x512). Rationale: the 3x512 net has plateaued (SWA, longer runs, pools all flat),
so capacity is the untested lever; widening avoids the distillation loss that sank E10 (student 0.516 vs teacher 0.533).
- ppo_t stopped at it211 (2026-11-29 03:30): in-training eval vs 3x k200 flat at 0.254–0.260 (it19–159), smart
  0.558–0.565. No gain from the 75%-network pool over ppo_s.

### S12 search vs strong opponents (root = shipped policy s200, 256 worlds, lw 0; vs 3x s200; 400 deals seed 5 = 1600 games) (2026-11-29 02:39)
| variant | win | paired Δ |
|---|---:|---:|
| net only (reference) | 0.250 | |
| rollouts roll256 (shipped) | 0.264 | ref |
| rollouts s200 (= exact model of these opponents) | 0.271 | +0.007 ± 0.020 vs roll256 |
| roll256 + opponent model + selection (shipped `best`) | 0.270 | ≈ +0.006 |
| roll256 + belief=1 (fixed beta 1) | **0.216** | −0.048 |
Search gains only +1.4–2 points over the bare net vs equal-strength nets (vs +4.4 when the root was the weaker g60).

**Bug found in belief weighting** (2026-11-29 03:05): with full-history likelihoods (sharp policy, |logit| ~18) and
fixed beta = 1, the importance weights collapse — median ESS ≈ 2 of a 512-world pool (`B2_BELIEF_DIAG=1`), so the
search effectively evaluated ~2 deals. This explains every earlier belief result being negative. Fix: adaptive
tempering (`bbeta<0` = choose the largest beta ≤ 1 with ESS ≥ |bbeta|·pool; typical beta ≈ 0.05–0.12).
- rollouts s200 + belief=8 + bbeta=−0.25: **0.2825** vs 0.2706 without belief (+0.012 ± 0.019). Promising; larger
  test on a fresh seed queued (gs4).
- gs4 (fresh seed 6, 500 deals = 2000 games, rollouts s200, paired vs no belief = 0.2930):
  belief=8 bbeta=−0.25 **0.3045 (+0.0115 ± 0.0164)**; bbeta=−0.1 0.3010 (+0.008 ± 0.017).
  Also gs3 roll256 rollouts + belief=8 bbeta=−0.25: 0.2812 vs 0.2637 (+0.0175 ± 0.0189).
  Pooled over the three ESS-0.25 comparisons (5200 paired games): **≈ +1.3 ± 1.0 points vs 3x the shipped net** —
  the first search change that clearly helps against strong opponents (search's whole gain over the bare net here is
  ~+2–4). Cost: ~4x per decision at 256 worlds (likelihood of the whole history for 8x256 candidate deals);
  now multi-threaded in time mode. Next: check vs smart with the opponent model (gs5), then adopt.
- ppo_w (4x1024) in-training eval flat through it159: vs 3x s200 0.250–0.261, vs 3x k200 0.254–0.262, smart ~0.56.
- gs5 vs 3x smart (shipped search config: roll256 + opponent model + selection + tprior, 256 worlds; 400 deals seed 5):
  | variant | win | paired Δ | ms/dec |
  |---|---:|---:|---:|
  | shipped (no belief) | 0.629 | ref | 138 |
  | + belief=8 bbeta=−0.25 (likelihood under the learned opponent model) | **0.655** | **+0.026 ± 0.018** | 392 |
  | select=512 + bsel=1 (per-opponent selected model) bbeta=−0.25 | 0.636 | +0.007 ± 0.018 | 231 |
  With working tempering, belief weighting helps vs the heuristic too (previously always negative).
- gs6 full shipped config + belief=8 bbeta=−0.25 (likelihood under the learned opponent model), paired vs without:
  3x net +0.006 ± 0.019 (0.2756 vs 0.2700, seed 5 = gs1 deals); greedy **+0.020 ± 0.016** (0.820 vs 0.800, 300
  deals); random −0.005 ± 0.018 (0.9325 vs 0.9375). Time mode (ms=950, 14 threads): 436 ms/decision vs 439 without
  (belief likelihoods are parallel and inside the budget).
  → **Adopted**: `best` preset now adds `belief=8+bbeta=-0.25`; the previous config is kept as `best-v1`.
- gs7 vs smart (paired vs belief=8 bbeta=−0.25 = 0.655): bbeta=−0.5 0.648 (−0.007 ± 0.017); belief=16 0.643
  (−0.012 ± 0.016) → keep belief=8, ESS target 0.25.

### L2 league with the new nets (2000 duplicate deals = 8000 games per ordered pair, seed 4243, CI ≈ ±0.95) (2026-11-29 05:35)
|      | w300 | w280 | t200 | s200 | k200 | mean |
|---|---:|---:|---:|---:|---:|---:|
| w300 (ppo_w it300, 4x1024) | - | 0.252 | 0.257 | 0.259 | 0.266 | **0.258** |
| w280 | 0.249 | - | 0.255 | 0.258 | 0.263 | 0.256 |
| t200 (ppo_t it200) | 0.248 | 0.247 | - | 0.253 | 0.258 | 0.252 |
| s200 (shipped until now) | 0.244 | 0.240 | 0.253 | - | 0.257 | 0.248 |
| k200 | 0.233 | 0.238 | 0.246 | 0.242 | - | 0.240 |
The widened net is the strongest: one seat vs 3x s200 0.259, and s200 vs 3x w300 only 0.244 (both directions agree,
≈ +1 point). Its in-training evals only turned up in the last ~60 iterations as lr annealed. Vs heuristics
(2000 deals seed 4242): w300 0.569 / 0.795 / 0.909 vs s200 0.567 / 0.794 / 0.913 — unchanged. 0.7 ms/decision.
→ **Adopted w300 as `models/policy.bin`** (old net kept as `models/policy_small.bin`; `best-v1` uses it).
- gs8 check (2026-11-29 05:45): `best` fixed-world config with the w300 root vs smart 0.652 vs s200 root 0.655
  (−0.003 ± 0.011, paired) → the root net swap is neutral for search vs heuristics.
- Ops note: the queued v2 final eval (chained behind gs8 with `nohup zsh -c "while pgrep …"`) never started — the
  waiting background shell died around 05:45 and the machine sat idle until 10:08. Re-run directly at 10:09 with
  reduced game counts to fit the deadline.

## Final held-out eval v2 (seed 20261129) (2026-11-29 10:09 → 12:01) — `experiments/final_v2/`
`best` = w300 root + roll256 rollouts + opponent model / selection / table prior + belief=8 bbeta=−0.25, 950 ms × 14 threads.
| bot | smart | greedy | random | vs 3x `fast` |
|---|---:|---:|---:|---:|
| fast (w300), Rust, 20000 games | 0.567 | 0.786 | 0.914 | vs 3x old s200: **0.257** [0.251, 0.263] |
| fast (w300), official harness, 2000 games | 0.574 | 0.789 | 0.913 | |
| best, official harness | **0.637** [0.597, 0.674] (600) | 0.810 [0.762, 0.850] (300) | 0.897 [0.857, 0.926] (300) | **0.288** [0.245, 0.334] (400, vs 3x w300) |
| best-v1 (from the first final eval) | 0.618 (1000) | 0.826 (500) | 0.938 (500) | 0.263 (400, vs 3x s200) |
Vs random the v2 number is 4 points below v1 on 300 games (≈2 SE). The paired fixed-budget test (gs6, 1200 games)
put the belief change at −0.5 ± 1.8 vs random, so this is most likely sampling noise, but a small loss vs
random cannot be ruled out with the time left. Greedy is likewise within noise (paired: +2.0 ± 1.6).
Vs strong opponents — the target the user set — v2 is better on every measurement: the net +1 point (L2),
search +1.3 (belief, pooled paired tests), and best vs 3x its own net 0.288 vs 0.263.

## Summary (2026-11-29 12:10)
- Benchmarks: smart 0.637 / greedy 0.81 / random 0.90 for `best` (targets 0.30 / 0.60 / 0.80; previous repo best
  0.451 / 0.651 / 0.858); `fast` 0.574 / 0.789 / 0.913 at <1 ms per move.
- Vs the fixed heuristics we are within ~2 points of a bot that knows their exact code (B1), so the benchmarks are
  close to saturated; the remaining headroom is general strength.
- What worked: fast Rust engine + PPO with mixed pools; rollout search with a smooth distilled rollout net;
  learned opponent model with Bayesian selection; tempered belief weighting (after fixing weight collapse);
  function-preserving widening to 4x1024 followed by PPO.
- What did not: expert iteration (search targets too noisy), privileged critic, bigger nets from scratch or via
  distillation, SWA, strong-net-only pools at 3x512, value truncation, prior blending, more worlds beyond ~256.
- Ideas not tried for lack of time: a particle-filter belief maintained across the game (instead of resampling from
  uniform deals each move, which forces heavy tempering); search in self-play to train the policy at scale;
  longer PPO on the widened net (it was still improving when the lr schedule ended).
- Follow-up (2026-11-29 12:03): paired check vs random on a fresh seed (11, 400 deals = 1600 games, fixed 256 worlds,
  w300 root): belief 0.929 vs no belief 0.934 (−0.005 ± 0.015). Pooled with gs6: −0.005 ± 0.012 → belief weighting
  is neutral vs random; at fixed budget `best` scores ≈ 0.93 vs random, so the 0.897 harness number (300 games) is
  mostly sampling noise.

## Phase 3: follow-ups (2026-11-29 evening → 11-30)
- **Held-out re-run.** A queued copy of `final_eval2.sh` (from the stuck 05:45 chain) started on its own at 19:27
  and ran to 22:33 with more games: `best` vs smart **0.629** [0.599, 0.658] (1000), greedy **0.824** [0.788, 0.855]
  (500), random **0.946** [0.923, 0.963] (500), vs 3x `fast` **0.293** [0.258, 0.331] (600). All agree with the
  first v2 run (0.637 / 0.810 / 0.897 / 0.288) within noise; random's 0.897 was indeed sampling noise. `fast`
  reproduced its numbers exactly (deterministic). Caveat: the smart and greedy parts ran while a 12-process LLM
  judge competed for CPU, which can only have weakened the time-budgeted search. These larger runs are now the
  headline numbers (`experiments/final_v2/`).
- **LLM ladder** (`experiments/llm/README.md`): one LLM seat vs 3x our net. Best: Gemini 4 Neon medium 0.207 (150),
  GPT-6.2 Sol medium 0.185 (200), Neon low 0.185; smart_v2 0.152; small models ≈ greedy. Per-move regret from our
  search judge: Sol/Neon medium 2.8–3.0 points per decision vs smart_v2 3.1 and our net 1.8.
- **Medium-effort extension** (2026-11-30, $18.35): Sol medium 80 → 200 games, Neon and Opus medium 80 → 150.
  Sol low → medium regret 3.30 → 2.83 (2.2 SE, real); Neon 3.35 → 2.96 (1.5 SE); Opus 3.65 → 3.88 (no gain; the
  earlier "medium worse than low" on 80 games was noise).
- **Write-ups**: `experiments/paper/index.html` (short paper: method, results, ablations, LLMs) and
  `experiments/llm/results/pareto.csv` (cost / latency / regret frontier data). Both are also published as private
  claude.ai artifacts.
