# Test and benchmark runbook

Run these commands from the repository root.

## Setup

```sh
uv sync
uv pip install -e ./big2-rust
uv run python -c 'import big2_rust; print(big2_rust.OBS_DIM)'
```

## Test

```sh
cargo test --manifest-path big2-rust/Cargo.toml
cargo check --manifest-path big2-rust/Cargo.toml --features python
uv run pytest big2
```

The Rust tests cover the action catalog, legal move generation, rules, observation encoding (including public history), and vectorized stepping. Python tests cover the benchmark adapter, legal heuristic choices, reproducible evaluation, mocked LLM games, and the existing Python simulator and game API.

## Bot tests and evaluation

```sh
cargo test --manifest-path big2-bot/Cargo.toml        # engine/history equivalence vs the reference engine
uv pip install -e ./big2-bot && .venv/bin/python -m pytest big2/bot/tests   # harness adapter parity
.venv/bin/python -m big2.bot.harness --spec fast --opponent smart --games 1000
big2-bot/target/release/eval --bot net:models/policy.bin --opp smart,greedy,random --deals 1000
experiments/final_eval.sh                             # full held-out evaluation (~3 h, needs the whole machine)
```

The Rust `eval` plays each deal four times with the bot in every seat (duplicate format); `--dump` writes per-game
results so two bots on the same deals can be compared with `experiments/paired.py`.

## Fixed-opponent benchmark

```sh
uv run python -m big2.benchmarks.evaluate --bot smart --opponent random --games 100 --seed 123
uv run python -m big2.benchmarks.evaluate --bot smart --opponent greedy --games 100 --seed 123
uv run python -m big2.benchmarks.evaluate --bot smart --opponent smart --games 100 --seed 123
```

For a future bot, use the same harness:

```python
from big2.benchmarks.evaluate import evaluate

def choose_move(batch, row, metadata):
    # Replace with the bot's own decision logic.
    # Return a legal global move ID, not a candidate slot.
    return int(batch.candidate_ids[row, batch.candidate_mask[row]][0])

result = evaluate(choose_move, opponent="smart", games=100, seed=123)
print(result)
```

The harness runs one bot against three copies of the specified opponent, rotates the bot seat in seeded four-game blocks, validates all selected moves, and returns win rate, confidence interval, terminal reward, and per-seat results. Use the same settings to compare different bots. Use more games for conclusions about strength.

## Optional external LLM evaluation

The existing LLM evaluation harness is independent of checkpoints. It tests one LLM seat against three random, greedy, or smart opponents. To use a real provider, configure `OPENROUTER_API_KEY` and create a local JSON configuration, for example:

```json
{
  "opponent": "smart",
  "games_per_model": 4,
  "seed": 123,
  "models": [{"name": "my-llm", "model": "provider/model-id"}]
}
```

```sh
uv run python -m big2.llm_evals.cli --config /path/to/config.json
```

This makes external API calls; the automated test suite uses a mock client instead. A custom opponent selector can be supplied to `LLMMatchRunner` to test future bot implementations against an LLM.

## Troubleshooting

- If `big2_rust` cannot be imported, rebuild the binding in the project virtual environment using the setup command.
- If candidate lists are truncated, increase `max_candidates` (default 2048). Dropping legal moves invalidates an evaluation.
