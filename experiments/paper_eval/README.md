# Our bots on the evaluations of two published Big 2 papers (2026-11-29)

## 1. Charlesworth 2018 — arXiv:1808.10442 ("Application of Self-Play RL to a Four-Player Game of Imperfect Information")
**Their evaluation.** PPO self-play net (412-bit state, 1695-way action head). Reproducible metric: *average score per game,
one network vs three random players, 10,000 games* (Fig. 2a); score = winner gets the number of cards left in the other three
hands, each loser gets minus its own count. Also: final net vs earlier checkpoints, and 664 games vs 7 amateur humans
(humans averaged −0.96 ± 0.38) — neither reproducible here.
Their curve ends at ≈ **13.3–13.4** (read off Fig. 2a).

**Rules differ slightly**: Charlesworth's game also allows 4-card hands (two-pair, four-of-a-kind as 4 cards) and ranks
five-card hands straight < flush < full house < straight flush; ours (and the repo's) has no 4-card hands and puts
four-of-a-kind (+kicker) between full house and straight flush. Same deck order, same 3♦ opening, first out wins.

**Ours** (Rust eval, 2500 duplicate deals = 10,000 games, seed 1808, card-count score added to `eval`):
| bot | win rate vs 3x random | avg score vs 3x random |
|---|---:|---:|
| Charlesworth 2018 PPO (end of training, Fig. 2a) | n/a | ≈ 13.3–13.4 |
| our `fast` net | 0.910 | **13.68 ± 0.08** |
(In main's Python simulator, 10,000 games: 0.914 / **13.82 ± 0.08**.)
Our net was trained for win rate (loser penalty only 0.1·cards/13), not this score, yet matches/exceeds it.

## 2. Patwa 2026 — arXiv:2605.28863 ("Self-Play RL under Imperfect Information in Big 2"), built on this repo's `main`
**Their evaluation** (`main:big2/train_helpers.py::play_evaluation_game`): agent = player 0 in `big2.simulator.env.Big2Env`
(random deal → random starting seat) vs 3 copies of the simulator's `random` / `greedy` / `smart`
(`big2/simulator/*_strategy.py` — note: *not* the `big2/benchmarks` smart used in our main README; main's `smart` is a
stronger hand-tuned scorer); 1000 games per opponent; win rate and the same card-count average score; single seed.

Rules: main's simulator and our engine agree (3♦ opens, no wheel / no 2s in straights, five-card category order
S < F < FH < 4K < SF, first out wins; a passed player may re-enter after a new play in both) except tie-breaks between two
flushes / two straight flushes (suit compared before rank in the simulator). Our bots play inside the simulator itself,
choosing among its legal candidates (`sim_eval.py`, mapping by card mask).

| agent | vs 3x random | vs 3x greedy | vs 3x smart (main's) |
|---|---:|---:|---:|
| Patwa 2026 best: PPO β=0.05, current self-play (their Table 3) | 90.1% (13.10) | 64.8% (5.40) | 43.5% (2.00) |
| Patwa 2026 PPO β=0 (Table 1) | 85.4% (11.56) | 58.2% (4.58) | 37.1% (1.44) |
| **our `fast` net**, their protocol (1000 games, seed 2605) | **91.4%** (13.74) | **77.7%** (9.18) | **50.1%** (3.52) |
| our `fast` net, 10,000 games (seed 2606), ±SE | **91.4% ± 0.3** (13.82) | **78.6% ± 0.4** (9.42) | **52.0% ± 0.5** (4.17) |
| our `best` (search, ~1 s/move), 300 games | **94.3%** ± 1.3 (14.44) | **82.3%** ± 2.2 (10.29) | **60.7%** ± 2.8 (5.24) |
| `smart_v2` (deterministic rules), 10,000 games | 82.0% (9.03) | 59.1% (4.23) | 37.6% (0.80) |
| benchmark `smart` (this branch's), 1000 games | 73.2% (9.59) | 37.5% (2.45) | 24.6% (0.17) |
Average score per game in parentheses. Win-rate SE at 1000 games ≈ ±1.6 points.

Our network beats the paper's best agent on every opponent and both metrics (+1.3 / +13 / +8.5 points win rate at 10k
games), with no search; with search (`best`) the margins are +4 / +18 / +17 points (300 games, wider error bars). Main's `smart` is harder than the benchmark `smart` (our net: 0.52 vs 0.57).

Files: `sim_eval.py` (protocol), `patwa_1000.jsonl`, `patwa_10000.jsonl`, `patwa_best_300.jsonl`.
