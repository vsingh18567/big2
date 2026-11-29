# smart_v2 — deterministic rule-based bot: experiment log

Started 2026-11-29 12:20 EST.

Timestamps (EST): "(YYYY-MM-DD HH:MM)" = when the entry/experiment started.

## Goal
A deterministic bot (no search, no network, no randomness) that is better than the benchmark `smart` heuristic.
"Better" is measured one seat vs 3 copies of each of: our trained net (`models/policy.bin`), the old `smart`, and
`greedy` (duplicate deals, seats balanced). `random` is reported as a sanity check only.
Uses only legal information: own hand + public history (the same `Info` the other bots get).

Protocol: tune on seed 202 (with the *previous* net `models/policy_small.bin` as the net opponent, so the shipped net
is not tuned against directly); report on held-out seeds (101 for the quick table below, a fresh seed for the final).

## Baselines (seed 101, 1000 duplicate deals = 4000 games per opponent; 95% CI ≈ ±1.3)
| bot | vs 3x net (policy.bin) | vs 3x smart | vs 3x greedy | vs 3x random |
|---|---:|---:|---:|---:|
| smart | 0.096 | 0.250 | 0.374 | 0.746 |

## Design (v1, `big2-bot/src/smart_v2.rs`) (2026-11-29 12:20)
1. Card counting: for each combo size, list every combo the unseen cards could form → "beaters" of each of my combos
   (0 = winner). A size is unbeatable if no opponent holds that many cards.
2. Hand planning: exact DP over all 2^n subsets of the hand → cheapest partition into singles / pairs / triples /
   five-card hands; cost of a combo = 1 − λ·ctrl, ctrl = 1 for winners, else μ·exp(−beaters/τ_size).
3. Move choice: score each legal move by the plan cost of the hand it leaves (leading: + danger penalty if an
   opponent with exactly that many cards might go out on it, small tie-breaks for more/lower cards; following:
   − value of winning the lead (∝ ctrl, raised by danger), + penalty for spending winners early; passing: + danger
   penalty if the trick owner is close to out). Go out when possible; when all planned combos but one are winners,
   cash winners first.
- Untuned v1 (seed 101): net **0.178**, smart **0.339**, greedy 0.381, random 0.707. Already ~2x smart vs the net.

## Tuning
