# Big 2 bot

## Main goal

Build the strongest possible bot for four-player Big 2. Its job is to be the first player to empty its hand as often as possible, using only information available to a real player and choosing only legal moves.

The Rust simulator is the source of truth for the game. The architecture of the bot is deliberately undecided: no inherited neural network, training algorithm, feature encoder, or checkpoint is required.

## Objective and evaluation

- **Primary metric:** win rate (first player to go out), measured with one bot seat against three test opponents. Equal-strength players have a 25% reference win rate over balanced seats and deals.
- **Secondary metric:** average terminal reward. The simulator awards the winner +1 and other players `-cards_remaining / 13`.
- Measure against each fixed opponent separately, using identical seeds and balanced seat rotation when comparing bots. Report number of games, win rate, 95% confidence interval, average reward, and seat breakdown.
- Keep evaluation seeds separate from development decisions when measuring final performance.
- The bot must never receive the other players' private hands or choose actions outside the simulator's legal candidate list.

### Initial win-rate targets

| Opponent (three copies) | Target win rate |
| --- | ---: |
| Smart | 30%+ |
| Greedy | 60%+ |
| Random | 80%+ |

Aim to reach all three targets on held-out, seat-balanced evaluations. These are initial milestones, not ceilings: continue improving against stronger strategies and other versions of the bot.

## Current bot

Two configurations of one system (details: [docs/wiki/bot.md](docs/wiki/bot.md); full experiment history:
[experiments/LOG.md](experiments/LOG.md)):

- **`fast`** — a policy/value network (`models/policy.bin`, 4x1024 MLP tower) trained by self-play PPO against a
  pool of itself, past snapshots, other strong networks and the fixed heuristics. ~0.7 ms per move.
- **`best`** — determinized rollout search guided by that network (~1 s per move on all cores): sample deals of the
  unseen cards consistent with public information, play each candidate out with a fast rollout policy
  (`models/rollout.bin`), and choose the move with the highest win rate. Opponents in rollouts are played either by
  our own policy or by a learned, style-conditioned opponent model (`models/opponent.bin`), chosen per opponent by
  Bayesian model selection on their observed public actions (with a prior carried across games at the same table).
  Sampled deals are weighted by how well they explain the opponents' observed play (tempered so the weights never
  collapse onto a handful of deals).

Both use only public information plus the bot's own hand and always choose from the legal candidate list.

### Held-out results

Held-out seed 20261129 (never used in development). One bot seat vs three copies of the opponent, seats balanced.
Official harness = `big2.bot.harness` → `big2.benchmarks.evaluate`; 95% intervals in brackets.

| bot | vs smart | vs greedy | vs random | vs 3x our own `fast` net (0.25 = parity) |
|---|---:|---:|---:|---:|
| README targets | 0.30 | 0.60 | 0.80 | |
| previous best in this repo | 0.451 | 0.651 | 0.858 | |
| `fast`, official harness (2000 games each) | **0.574** [0.552, 0.596] | **0.789** [0.770, 0.806] | **0.913** [0.900, 0.925] | 0.250 (by definition) |
| `fast`, Rust duplicate eval (20000 games each) | 0.567 [0.561, 0.574] | 0.786 [0.780, 0.792] | 0.914 [0.910, 0.917] | |
| `best`, official harness | **0.629** [0.599, 0.658] (1000) | **0.824** [0.788, 0.855] (500) | **0.946** [0.923, 0.963] (500) | **0.293** [0.258, 0.331] (600, Rust) |
| `best`, first held-out run | 0.637 [0.597, 0.674] (600) | 0.810 [0.762, 0.850] (300) | 0.897 [0.857, 0.926] (300) | 0.288 [0.245, 0.334] (400, Rust) |
| `best-v1` (before the belief fix and the wider net), official harness | 0.618 [0.588, 0.648] (1000) | 0.826 [0.790, 0.857] (500) | 0.938 [0.913, 0.956] (500) | 0.263 vs its own net (400) |

How close is this to optimal against the fixed opponents? A bot that is told the opponents' exact code (legal
information otherwise) scores 0.827 vs greedy and 0.640 vs smart; with the hands visible too, 0.952 / 0.891.
`best` is within a few points of the first bound, so further gains have to come from genuine strength rather than
exploiting the heuristics. Against strong opponents, `fast` wins 0.257 [0.251, 0.263] one seat vs 3x the previous
net (20000 games), and `best` adds about +3–4 points over the network it searches with.

The first `best` row is a larger re-run of the same held-out evaluation (same bot and seed, more games); the two
agree within noise. The paired fixed-budget comparisons in the log (1200 games each) put the belief change at
+2.0 ± 1.6 vs greedy and −0.5 ± 1.8 vs random.

```sh
cargo build --release --manifest-path big2-bot/Cargo.toml
uv pip install -e ./big2-bot
.venv/bin/python -m big2.bot.harness --spec fast --opponent smart --games 1000
.venv/bin/python -m big2.bot.harness --spec best --opponent smart --games 200
```

## What is already available

| Location | Purpose |
| --- | --- |
| [big2-bot/](docs/wiki/bot.md) | The bot: fast engine, features, CPU network inference, search, self-play and eval tools, Python binding. |
| [big2/bot/](big2/bot/) | PyTorch training (PPO, distillation, behaviour cloning) and the official-harness adapter. |
| [models/](models/) | Final trained weights. |
| [experiments/](experiments/LOG.md) | Experiment log, eval scripts and per-game dumps. |
| [big2-rust/](big2-rust/README.md) | Rust rules engine, action catalog, single and vectorized games, public observations, rewards, tests, and Python binding. |
| [big2/benchmarks/](big2/benchmarks/) | Fixed opponents, a NumPy adapter, and a model-independent evaluation harness. |
| [big2/llm_evals/](big2/llm_evals/) | Optional LLM player evaluation using public state and legal choices, no local model checkpoint required. |
| [big2/simulator/](big2/simulator/) | Older Python simulator and heuristic strategies; retained for reference and existing server use. Use Rust for new bot work. |
| [big2/game_server/](big2/game_server/README.md) | Existing standalone game API; not part of the bot architecture. |

### Fixed test opponents

- **Random:** uniformly samples from legal moves, including pass if available.
- **Greedy:** plays the lowest-ranked non-pass option according to move metadata, passing only when necessary.
- **Smart:** prioritizes finishing the hand, prefers shedding cards, penalizes spending high cards early, and may pass against strong five-card plays. This is the existing Rust-backed heuristic, not a learned model.

The original Python greedy and smart strategies are also retained; their heuristics differ from the Rust-backed benchmark versions.

## Quick start

Install Python dependencies and build the Rust binding into the project environment:

```sh
uv sync                 # add --extra train to train networks (PyTorch)
uv pip install -e ./big2-rust
uv pip install -e ./big2-bot   # rerun after changing Rust code in big2-bot
```

Run the simulator and evaluation tests:

```sh
cargo test --manifest-path big2-rust/Cargo.toml
uv run pytest big2
```

Run an architecture-independent benchmark:

```sh
uv run python -m big2.benchmarks.evaluate --bot smart --opponent greedy --games 100 --seed 123
```

A future bot can implement the move-selector callback and pass it to `big2.benchmarks.evaluate.evaluate`; it can use any internal approach. The callback returns a global legal move ID, not an index into the candidate list.

## Simulator documentation

- [Rust environment and rules](docs/wiki/rust-env.md)
- [Python binding contract](docs/wiki/rust-python-api.md)
- [Test and benchmark runbook](docs/wiki/test-runbook.md)

The old bot and experimental training code are preserved in the preceding Git snapshot. They are not part of the new architecture.
