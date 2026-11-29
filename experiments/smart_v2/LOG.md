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
### T1 coordinate descent (seed 202, 3000 deals per opponent, opponents = policy_small / smart / greedy, equal weight) (2026-11-29 12:24)
`experiments/smart_v2/tune.py`, accept a step if the mean improves by > 0.002 (all opponents deterministic, so
candidates are compared on identical games). Log: `tune1.log`, every evaluation in `tune.jsonl`.
start 0.303 [net 0.181, smart 0.337, greedy 0.391] → λ 1.5 (0.344) → μ 1.2 (0.382) → v_lead 0.2 → d_lead 1.33 →
τ1 5 → **0.399 [0.170, 0.429, 0.598]**; then 3 sweeps without improvement.
Bigger λ·μ = more credit for strong (hard-to-beat) combos → the plan keeps strong cards together and the bot plays
more decisively; most of the gain is vs greedy (+0.21) and smart (+0.09); the net score slipped by ~1 point.

### T2 net weighted 2x (seed 202, 2000 deals) (2026-11-29 12:34)
From the T1 point: no single-parameter step improves (`tune2.log`) → T1 is a local optimum for this design even when
the net counts double. Variants that score higher vs the net (e.g. λ 1.5, μ 1.0, τ1 5: net 0.187) give up 5–12
points vs smart/greedy, so they are not adopted.

## Held-out results (seed 303, 2000 duplicate deals = 8000 games per opponent; 95% CI ≈ ±0.9–1.1) (2026-11-29 12:31)
| bot | vs 3x net (policy.bin) | vs 3x smart | vs 3x greedy | mean of the three | vs 3x random |
|---|---:|---:|---:|---:|---:|
| smart | 0.096 | 0.250 | 0.380 | 0.242 | 0.747 |
| smart_v2 untuned (v1 weights) | 0.178 | 0.325 | 0.384 | 0.295 | 0.707 |
| **smart_v2 (shipped defaults)** | **0.171** [0.163, 0.179] | **0.424** [0.413, 0.435] | **0.585** [0.574, 0.595] | **0.393** | **0.818** |
Official Python harness (`python -m big2.bot.harness --spec smart_v2`, seed 20261130, 1000 games):
vs smart **0.420** [0.390, 0.451], vs greedy **0.566** [0.535, 0.596].

**smart_v2 beats smart against every opponent**: 1.8x smart's win rate vs our net (0.171 vs 0.096), 0.424 vs
smart's own 0.250 in the smart mirror, +20 points vs greedy, +7 vs random. ~0.02 ms per decision.
For scale: our trained net scores 0.567 vs smart and 0.786 vs greedy, so a large gap to learned play remains.

## Usage
- Rust agent spec `smart_v2` (weights overridable: `smart_v2:lambda=1.5+mu=1.2+...`, names in `Params`).
- Python: `big2.bot.harness.HarnessBot("smart_v2")` (via the `big2_bot` binding).
- Watch a game: `big2-bot/target/release/play --bot smart_v2 --opp smart --seed 3`.

## Ideas not yet tried
- Use the public pass record (`pass_min`: weakest move each opponent declined) to infer who holds the high cards,
  and per-opponent beater counts instead of pooling all unseen cards as one hand.
- Structural endgame rules (exact solving when few cards remain is deterministic and cheap).
- Tuning against a broader set of nets / self-play to avoid fitting the three tuning opponents.
