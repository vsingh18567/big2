# Big 2 bot

The bot is a policy/value network trained by self-play PPO, used either on its own
(fast, ~0.1 ms/move) or as the guide for a determinized rollout search (PIMC) at
play time (~1 s/move on all cores). Everything runs locally; the network is small
enough for CPU inference in Rust.

Final results and the full experiment history are in [`experiments/LOG.md`](../../experiments/LOG.md).

## Layout

| Path | Purpose |
| --- | --- |
| `big2-bot/src/tables.rs` | Move tables keyed by the reference catalog `MoveId`; comparison keys derived from catalog metadata. |
| `big2-bot/src/game.rs` | Fast copyable game state and direct legal-move generation (lockstep-tested against `big2_rust::Big2Env`). |
| `big2-bot/src/info.rs` | `Info`: the acting player's information state (own hand + public info). Agents only ever see this. |
| `big2-bot/src/heuristics.rs` | Exact ports of the benchmark random/greedy/smart opponents. |
| `big2-bot/src/features.rs` | State and candidate-move features (u8 values + fixed scale vector). |
| `big2-bot/src/nn.rs`, `batch.rs` | CPU inference: sparse single-decision path and batched (Accelerate sgemm) path. |
| `big2-bot/src/search.rs` | Determinized rollout search. |
| `big2-bot/src/selfplay.rs` | Self-play data generation (with GAE) for PPO. |
| `big2-bot/src/eval.rs` | Parallel duplicate-deal evaluation harness. |
| `big2-bot/src/python.rs` | PyO3 `big2_bot.Bot` used by the official harness adapter. |
| `big2/bot/model.py`, `train.py` | PyTorch mirror of the network and the PPO trainer. |
| `big2/bot/harness.py` | Adapter that plugs a bot spec into `big2.benchmarks.evaluate`. |
| `models/` | Final trained weights: `policy.bin` (network), `rollout.bin` (fast rollout policy), `opponent.bin` (learned opponent model). |

## Network

- State features (477): own hand, unknown cards, cards played by each opponent, card counts, the current trick
  (mask, type, rank, suit, who played it, who passed), own hand structure (rank/suit counts, pairs, triples,
  straights, flushes…), unknown-card rank counts, guaranteed-winner singles, and per-opponent "pass signals"
  (the weakest single/pair/triple/five-card move each opponent has passed on).
- Candidate features (109): move mask, type, rank, suit, strength, cards left after the move, hand structure
  after the move, cards split from pairs/triples, how many unknown combinations could beat it, etc.
- Architecture: state MLP tower (4x1024; widened from a trained 3x512 net by function-preserving Net2Net
  widening, `experiments/widen.py`) → value head; each legal candidate is scored by
  `head(relu(W_h h + W_a a))` and the policy is a softmax over the legal candidates. The network therefore
  never needs a fixed action head and can only ever choose legal moves.

## Training

`big2/bot/train.py` runs PPO. Each iteration the Rust `selfplay` binary plays thousands of games on all cores
with the current weights (exported in a small binary format), writes features/actions/log-probs/advantages as
`.npy`, and the learner updates the network on MPS. The opponent pool mixes the current policy, past
snapshots, and the fixed heuristics.

## Search

For each decision: take the network's top-k legal moves, sample "worlds" (deals of the unknown cards to the
opponents consistent with their card counts), and for each world play every candidate out to the end of the
game with a (distilled, faster) copy of the policy for all players, using common random numbers across
candidates. Pick the candidate with the best mean outcome. Rollouts for many worlds run in lockstep so every
network call is a batched matrix multiply. Under a time budget, worker threads keep sampling worlds until the
deadline; optional successive elimination drops clearly worse candidates part-way. Only public information and
the bot's own hand are used.

**Belief weighting** (`belief=8+bbeta=-0.25`, on in `best`): draw 8x as many uniform worlds, weight each by the
likelihood of the whole public history under the opponent model, and resample. Full-history likelihoods are so
sharp that fixed weights collapse onto ~2 worlds (`B2_BELIEF_DIAG=1` prints the effective sample size), so the
exponent is chosen adaptively per decision (`temper_weights` in `search.rs`): the largest beta ≤ 1 whose effective
sample size is ≥ 25% of the pool. Measured gain: +2.6 vs smart, +2.0 vs greedy, about +1.3 vs 3x our own net.

## Learned opponent model

Search quality is limited mainly by how well rollouts model the opponents. Rather than hard-coding any benchmark
heuristic, the bot carries a separately trained **opponent model**: a small network trained by behaviour cloning on a
population of players (several of our own networks, sampled and argmax, plus simple heuristic players), whose input
adds the acting player's public **style statistics** for the current game (`big2-bot/src/style.rs`: response pass
rate, how far their plays overshoot what they beat, mix of lead types, mean lead rank, early high-card rate).

At each decision the search runs a **Bayesian model selection** per opponent: over 64 sampled worlds, it compares
the marginal likelihood of that opponent's observed actions under the opponent model versus under our own rollout
policy, and uses the opponent model for that seat only if it wins by more than 0.5 nats per observed decision. A
smoothed **table prior** from previous games (the same opponents stay at the table) counts as 5 extra decisions, so
known opponent types are modelled from the first move. Against competent players (our own networks) the selection
keeps our policy and the search is unchanged; against simple players it switches to the opponent model.

| Path | Purpose |
| --- | --- |
| `big2-bot/src/style.rs` | Public per-player style statistics (updated in `Game::step` and in history reconstruction). |
| `big2-bot/src/bin/gen_opp.rs` | Population self-play data for behaviour cloning. |
| `big2/bot/bc.py` | Behaviour-cloning trainer for the opponent model. |

## Usage

Build the extension and the tools:

```sh
cargo build --release --manifest-path big2-bot/Cargo.toml
uv pip install -e ./big2-bot
```

Official harness (network only, then search at about 1 s/move):

```sh
.venv/bin/python -m big2.bot.harness --spec net:models/policy.bin --opponent smart --games 1000
.venv/bin/python -m big2.bot.harness --spec fast --opponent smart --games 1000   # same as the line above
.venv/bin/python -m big2.bot.harness --spec best --opponent smart --games 200    # search + opponent model
.venv/bin/python -m big2.bot.harness --spec best-noopp --opponent smart --games 200  # search only
```

From Python code:

```python
from big2.benchmarks.evaluate import evaluate
from big2.bot.harness import HarnessBot

bot = HarnessBot("net:models/policy.bin")
print(evaluate(bot, opponent="smart", games=1000, seed=123))
```

Fast Rust evaluation (duplicate deals, one bot seat vs three opponents, all cores):

```sh
big2-bot/target/release/eval --bot net:models/policy.bin --opp smart,greedy,random --deals 1000
```

Agent spec strings: `random`, `greedy`, `smart`, `net:PATH[:TEMP]`, and
`search:net=PATH+rollnet=PATH+worlds=N|ms=T+k=K+threads=N+batch=B+minp=P+prune=Z`.

## Tests

```sh
cargo test --manifest-path big2-bot/Cargo.toml   # dev profile (release uses fat LTO)
```

Covers: catalog comparison equivalence, legal moves / transitions / rewards in lockstep with the reference
engine, reference-seed deals, and information-state reconstruction from public history.
