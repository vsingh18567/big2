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

- **`fast`** — a policy/value network (`models/policy.bin`) trained by self-play PPO against a pool of itself, past
  snapshots and the fixed heuristics. ~0.1 ms per move.
- **`best`** — determinized rollout search guided by that network (~1 s per move on all cores): sample deals of the
  unseen cards consistent with public information, play each candidate out with a fast rollout policy
  (`models/rollout.bin`), and choose the move with the highest win rate. Opponents in rollouts are played either by
  our own policy or by a learned, style-conditioned opponent model (`models/opponent.bin`), chosen per opponent by
  Bayesian model selection on their observed public actions (with a prior carried across games at the same table).

Both use only public information plus the bot's own hand and always choose from the legal candidate list.

### Held-out results

FINAL_RESULTS_TABLE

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
