# Big2 v2 Belief/Card-Set Live Log

## Update Rule

Keep this file compact. Upsert rows in the tables below; do not append a new
section per eval. Add a short decision note only when the action changes or an
eval materially changes the read. Raw per-batch JSON belongs in Modal metrics.

## Objective

Test legal information-set/model-structure improvements not covered by prior
width/head sweeps:

- Public-history / belief-state context from public actions only.
- Card-set / action-set inductive bias.

Reference to beat:

| checkpoint | random | greedy | smart | greedy+smart |
| --- | ---: | ---: | ---: | ---: |
| `dynamic_action_winloss_table_profiles_seed2442` b550 | 0.887 | 0.680 | 0.499 | 1.179 |

Legality constraints: no hidden cards, no opponent identity, no benchmark-specific
features. Public history is actor-relative public action sequence only.

## Implementation Checkpoint

| area | useful state |
| --- | --- |
| Rust env/obs | `GameState.public_history`; observation appends 16 public-history slots. |
| Baseline guard | Default model slices obs to old 135 base features unless history flag is on. |
| History model | `--public-history-context`; default GRU over public-history slots; legal attention encoder available via `--public-history-encoder attention`. |
| Card-set model | `--card-set-context`; learned card-set pooling for state/candidate actions. Default `summary`; legal set-conditioned card attention pooling available via `--card-set-encoder attention`. |
| Action-set model | `--candidate-set-encoder attention`; legal self-attention over the current candidate action set. Default remains `summary`. |
| Modal wrapper | Passes history/card/action flags through `Big2V2Config`; named recipes cover queued lead resume and cold starts. |
| Validation | `cargo check`, `cargo test`, `ruff`, `maturin develop`, and `pytest` passed; CPU smoke passed. Latest: ruff targeted files plus full `uv run pytest big2/training/big2_v2/tests/test_big2_v2.py` passed after history/card/action attention wiring. |

## Active Run

| field | value |
| --- | --- |
| run | `modal_belief_cardset_seed9403` |
| Modal app | `ap-xbsYhgCFPkQmZt5u27zyTr` |
| gpu | L4 |
| params | 4,240,513 |
| launch | cold start, no init checkpoint |
| flags | `--public-history-context --history-hidden 192 --card-set-context --card-emb-dim 64` |
| schedule | `--batches 300 --checkpoint-interval 10 --eval-interval 25 --eval-games 512` |
| checkpoint pool | current-run checkpoints only |

Launch command:

```bash
uvx modal run modal_big2_v2_train.py --gpu l4 \
  --run-name modal_belief_cardset_seed9403 \
  --batches 300 --seed 9403 \
  --extra-args "--public-history-context --history-hidden 192 --card-set-context --card-emb-dim 64 --checkpoint-interval 10 --eval-interval 25 --eval-games 512 --logging-mode max"
```

## Eval Trajectory

| batch | random | greedy | smart | greedy+smart | read |
| ---: | ---: | ---: | ---: | ---: | --- |
| 25 | 0.753 | 0.450 | 0.287 | 0.736 | viable, not breakout |
| 50 | 0.806 | 0.522 | 0.345 | 0.867 | learning; b50 enters pool |
| 75 | 0.821 | 0.563 | 0.356 | 0.919 | still improving |
| 100 | 0.819 | 0.565 | 0.405 | 0.970 | first strong smart lift; b100 enters pool |
| 125 | 0.798 | 0.568 | 0.387 | 0.955 | small smart/random dip, not collapse |
| 150 | 0.827 | 0.585 | 0.414 | 1.000 | best local read; b150 enters pool |
| 175 | 0.830 | 0.596 | 0.420 | 1.017 | best local read; continue |
| 200 | 0.822 | 0.602 | 0.421 | 1.022 | best local greedy+smart; b200 saved |
| 225 | 0.824 | 0.628 | 0.450 | 1.078 | best local smart/greedy+smart; continue |
| 250 | 0.832 | 0.634 | 0.449 | 1.083 | random/greedy improved; smart flat; b250 saved |
| 275 | 0.850 | 0.624 | 0.445 | 1.069 | mixed; random best, greedy/smart small dip; no strike |
| 300 | 0.833 | 0.619 | 0.453 | 1.072 | final; best smart, but greedy+smart below b250 |

Best saved checkpoint by greedy+smart: b250 (`1.083`), below reference by
`0.096`. Best saved checkpoint by smart: b300 (`0.453`), below reference by
`0.046`.

## Eval Health

| batch | rollout | update | eval | KL | clip | entropy | value EV | action p | trunc | pool |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 20.6s | 18.2s | 177.2s | 0.0159 | 0.131 | 0.475 | 0.408 | 0.754 | 0 | 0 |
| 50 | 22.4s | 17.7s | 197.4s | 0.0148 | 0.115 | 0.433 | 0.453 | 0.769 | 0 | 1 |
| 75 | 23.7s | 17.1s | 186.5s | 0.0143 | 0.105 | 0.385 | 0.468 | 0.795 | 0 | 1 |
| 100 | 23.5s | 17.7s | 178.3s | 0.0131 | 0.100 | 0.367 | 0.472 | 0.800 | 0 | 2 |
| 125 | 25.3s | 17.0s | 175.7s | 0.0115 | 0.090 | 0.342 | 0.455 | 0.812 | 0 | 2 |
| 150 | 25.4s | 17.3s | 179.6s | 0.0121 | 0.090 | 0.333 | 0.463 | 0.818 | 0 | 3 |
| 175 | 26.2s | 18.2s | 188.4s | 0.0126 | 0.093 | 0.321 | 0.438 | 0.822 | 0 | 3 |
| 200 | 26.1s | 17.6s | 177.9s | 0.0111 | 0.082 | 0.325 | 0.469 | 0.822 | 0 | 4 |
| 225 | 27.8s | 17.5s | 181.7s | 0.0120 | 0.091 | 0.344 | 0.473 | 0.815 | 0 | 4 |
| 250 | 27.8s | 17.9s | 180.4s | 0.0118 | 0.083 | 0.311 | 0.462 | 0.832 | 0 | 4 |
| 275 | 27.8s | 18.2s | 182.3s | 0.0112 | 0.081 | 0.323 | 0.482 | 0.825 | 0 | 4 |
| 300 | 27.6s | 17.7s | 188.5s | 0.0123 | 0.083 | 0.334 | 0.449 | 0.819 | 0 | 4 |

Final status: run completed at b300 and saved b300. Technically stable throughout
with no candidate truncation. It did not beat the reference; b250 is best by
greedy+smart and b300 is best by smart. Keep both checkpoints if comparing
policy tradeoffs.

## Decisions

| point | decision | reason |
| --- | --- | --- |
| b25 | continue | Eval viable; optimization clean. |
| b50 | continue | Greedy and smart both improved; first checkpoint entered pool. |
| b100 | continue | Smart jumped to 0.405; not random-only learning. |
| b125 | continue/watch | Dip was small and smart remained above b75. |
| b150 | continue | Best local greedy/smart read despite low entropy. |
| b175 | continue | Best local read again; low entropy has not hurt eval yet. |
| b200 | continue | Greedy improved and smart held; still learning toward reference. |
| b225 | continue | Smart rose to 0.450 and greedy+smart to 1.078; still below reference but trajectory is alive. |
| b250 | continue | Not disappointing; greedy+smart improved to 1.083 and b250 entered checkpoint pool. |
| b275 | continue | Mixed, no strike; run is close to configured b300 finish. |
| b300 | complete | Final eval: smart improved to 0.453, but greedy+smart ended below b250 and reference. |

Stop/branch trigger: require two consecutive disappointing evals before cutting
off. Treat an eval as disappointing only if smart or greedy+smart materially
retreats from the local best without a compensating gain elsewhere, or if
technical metrics degrade. One noisy eval is a watch item, not a stop.

## Ablation Runs

| run | gpu | flags | status | purpose/read |
| --- | --- | --- | --- | --- |
| `modal_belief_cardset_seed9403` | L4 | history + card-set | complete b300 | Combined idea learned but did not beat reference; b250 best greedy+smart, b300 best smart. |
| `modal_belief_history_seed9401` | T4/local MPS update | history only | local b375, cut/branch | b300 remains best smart 0.451 and G+S 1.102; b350/b375 are two consecutive material retreats, so stop this resume. |
| `modal_belief_cardattn_seed9501` | L4/local fallback | history + card-attn | next | Next branch: test whether legal card-set attention pooling fixes the summary bottleneck without action-set cost. |
| `modal_cardset_seed9402` | T4 | card-set only | stopped budget | Last durable checkpoint b125 G+S 0.952; improving but clearly trails history-only. |

## Ablation Eval Snapshot

| run | batch | random | greedy | smart | greedy+smart | read |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `modal_belief_history_seed9401` | 25 | 0.780 | 0.448 | 0.292 | 0.740 | viable; matches/slightly beats combined b25. |
| `modal_belief_history_seed9401` | 50 | 0.785 | 0.503 | 0.342 | 0.845 | real climb; continue. |
| `modal_belief_history_seed9401` | 75 | 0.817 | 0.559 | 0.379 | 0.938 | best ablation; ahead of combined b75 on smart/G+S. |
| `modal_belief_history_seed9401` | 100 | 0.812 | 0.598 | 0.388 | 0.985 | improved G+S; lead branch, below combined b100 on smart. |
| `modal_belief_history_seed9401` | 125 | 0.817 | 0.599 | 0.412 | 1.010 | improved smart/G+S; no strike, continue. |
| `modal_belief_history_seed9401` | 150 | 0.801 | 0.584 | 0.423 | 1.008 | local continuation; smart best, G+S near b125 best; no strike. |
| `modal_belief_history_seed9401` | 175 | 0.831 | 0.581 | 0.433 | 1.014 | local continuation; new smart/G+S best; gate 0 strikes. |
| `modal_belief_history_seed9401` | 200 | 0.855 | 0.632 | 0.448 | 1.081 | local continuation; new smart/G+S best and close to combined branch; gate 0 strikes. |
| `modal_belief_history_seed9401` | 225 | 0.851 | 0.625 | 0.435 | 1.061 | first strike vs b200 best; technically clean, continue under two-eval rule. |
| `modal_belief_history_seed9401` | 250 | 0.836 | 0.632 | 0.449 | 1.081 | recovered from b225; new smart/G+S best by a small margin; gate 0 strikes. |
| `modal_belief_history_seed9401` | 275 | 0.828 | 0.634 | 0.430 | 1.063 | weak eval vs b250 but below material retreat threshold; gate 0 strikes, continue/watch. |
| `modal_belief_history_seed9401` | 300 | 0.858 | 0.651 | 0.451 | 1.102 | new run best; ahead of combined branch on G+S, below reference by 0.077. |
| `modal_belief_history_seed9401` | 325 | 0.839 | 0.640 | 0.448 | 1.088 | below b300 but under material retreat threshold; gate 0 strikes, continue/watch. |
| `modal_belief_history_seed9401` | 350 | 0.814 | 0.637 | 0.445 | 1.082 | first material strike after b300; technically clean, continue to b375 under two-eval rule. |
| `modal_belief_history_seed9401` | 375 | 0.817 | 0.635 | 0.444 | 1.079 | second strike after b300; cut history-only resume and branch to card/action attention. |
| `modal_cardset_seed9402` | 25 | 0.770 | 0.383 | 0.282 | 0.665 | weaker early; continue through at least b50 under two-eval rule. |
| `modal_cardset_seed9402` | 50 | 0.797 | 0.478 | 0.318 | 0.796 | improved, no strike; continue to b75. |
| `modal_cardset_seed9402` | 75 | 0.793 | 0.531 | 0.360 | 0.891 | improving but behind history-only; continue. |
| `modal_cardset_seed9402` | 100 | 0.800 | 0.529 | 0.388 | 0.917 | smart caught history, greedy lags; continue. |
| `modal_cardset_seed9402` | 125 | 0.809 | 0.555 | 0.396 | 0.952 | improved vs b100; no strike, but behind history-only. |

## Ablation Health Snapshot

| run | batch | rollout | update | eval | KL | clip | entropy | value EV | action p | trunc | pool |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `modal_belief_history_seed9401` | 25 | 31.6s | 21.0s | 244.9s | 0.0143 | 0.124 | 0.474 | 0.444 | 0.752 | 0 | 0 |
| `modal_belief_history_seed9401` | 50 | 32.6s | 19.9s | 245.3s | 0.0151 | 0.107 | 0.366 | 0.414 | 0.804 | 0 | 1 |
| `modal_belief_history_seed9401` | 75 | 35.0s | 20.3s | 247.3s | 0.0141 | 0.104 | 0.382 | 0.442 | 0.797 | 0 | 2 |
| `modal_belief_history_seed9401` | 100 | 36.3s | 21.4s | 257.7s | 0.0121 | 0.097 | 0.371 | 0.452 | 0.801 | 0 | 3 |
| `modal_belief_history_seed9401` | 125 | 37.6s | 21.4s | 250.0s | 0.0100 | 0.083 | 0.356 | 0.449 | 0.809 | 0 | 4 |
| `modal_belief_history_seed9401` | 150 | 40.2s | 54.1s | 202.2s | 0.0128 | 0.091 | 0.323 | 0.433 | 0.823 | 0 | 4 |
| `modal_belief_history_seed9401` | 175 | 43.8s | 54.9s | 216.1s | 0.0115 | 0.089 | 0.331 | 0.455 | 0.819 | 0 | 4 |
| `modal_belief_history_seed9401` | 200 | 40.8s | 53.4s | 213.6s | 0.0118 | 0.088 | 0.321 | 0.466 | 0.822 | 0 | 4 |
| `modal_belief_history_seed9401` | 225 | 42.9s | 62.3s | 214.5s | 0.0110 | 0.086 | 0.326 | 0.478 | 0.820 | 0 | 4 |
| `modal_belief_history_seed9401` | 250 | 42.7s | 66.3s | 212.9s | 0.0124 | 0.085 | 0.315 | 0.485 | 0.827 | 0 | 4 |
| `modal_belief_history_seed9401` | 275 | 43.0s | 66.4s | 214.5s | 0.0101 | 0.079 | 0.311 | 0.471 | 0.828 | 0 | 4 |
| `modal_belief_history_seed9401` | 300 | 43.2s | 62.8s | 218.5s | 0.0107 | 0.083 | 0.318 | 0.481 | 0.827 | 0 | 4 |
| `modal_belief_history_seed9401` | 325 | 42.4s | 56.0s | 214.4s | 0.0112 | 0.077 | 0.293 | 0.478 | 0.833 | 0 | 4 |
| `modal_belief_history_seed9401` | 350 | 57.7s | 78.6s | 308.3s | 0.0108 | 0.082 | 0.304 | 0.480 | 0.833 | 0 | 4 |
| `modal_belief_history_seed9401` | 375 | 57.8s | 74.4s | 300.9s | 0.0118 | 0.081 | 0.299 | 0.463 | 0.835 | 0 | 4 |
| `modal_cardset_seed9402` | 25 | 34.7s | 25.5s | 303.5s | 0.0162 | 0.136 | 0.509 | 0.402 | 0.737 | 0 | 0 |
| `modal_cardset_seed9402` | 50 | 37.7s | 25.1s | 270.0s | 0.0160 | 0.117 | 0.402 | 0.441 | 0.787 | 0 | 1 |
| `modal_cardset_seed9402` | 75 | 36.9s | 24.7s | 262.0s | 0.0154 | 0.108 | 0.368 | 0.448 | 0.803 | 0 | 2 |
| `modal_cardset_seed9402` | 100 | 33.9s | 24.0s | 226.1s | 0.0156 | 0.106 | 0.337 | 0.421 | 0.817 | 0 | 3 |
| `modal_cardset_seed9402` | 125 | 37.4s | 24.3s | 249.2s | 0.0140 | 0.092 | 0.312 | 0.411 | 0.830 | 0 | 4 |

## Ablation Decisions

| point | decision | reason |
| --- | --- | --- |
| b25 | continue both | History-only viable; card-set-only weak but one eval is not enough to cut. |
| b50 | continue both | Both improved; history-only leads, card-set-only recovered enough to avoid a strike. |
| b75 | continue both | History-only is now the lead branch; card-set-only is still improving and has no disappointing streak. |
| b100 | continue both | History leads by G+S and continues improving; card smart caught up but greedy lags; neither has a disappointing streak. |
| b125 | continue both | History improved to G+S 1.010 and card improved to 0.952; no strikes, but history-only is the clear lead. |
| technical | monitor | History has isolated rollout truncations at b60/b101/b107; eval trunc remains 0. |
| technical | wait | Both T4 jobs queued for GPU_T4 capacity after history b146/card b130; not a code crash. |
| budget | stop | L4 continuation failed with Modal workspace spend limit reached; stopped queued T4 runners. b126-b146/history and b126-b130/card are not treated as durable checkpoints. |
| artifacts | local mirror | Pulled 9401/9402/9403 metrics JSONL from Modal volume; latest durable ablation checkpoints remain b125 only. |
| billing | blocked | `modal billing report --for today -r h --tz local` totals $21.22; `--for "this month"` totals $30.04, but Modal still rejects app creation on spend limit. |
| resume | next | If budget is restored, resume `modal_belief_history_seed9401` first; card-set-only is lower priority unless history stalls. |
| budget | recheck | L4 history resume retried and still rejected by Modal spend limit; no active Modal training tasks. |
| analysis | added | `trajectory_analysis.md` records JSONL-derived curve comparison and next-run gates. |
| tooling | added | `summarize_metrics.mjs` regenerates compact Markdown summaries from mirrored JSONL metrics. |
| validation | pass | Added focused public-history invariant tests; `cargo test --manifest-path big2-rust/Cargo.toml` and `uv run pytest big2/training/big2_v2/tests/test_big2_v2.py` pass. |
| gating | policy | Across active branches, wait for two consecutive disappointing evals before cutting a run; variance is high enough that one bad eval is not decisive. |
| architecture | prepared | Added legal public-history attention encoder option; default remains GRU, no hidden/opponent-ID inputs. Not trained yet because Modal spend limit blocks app creation. |
| validation | pass | `uvx ruff check` on touched training files passed; full `uv run pytest big2/training/big2_v2/tests/test_big2_v2.py` passed with attention encoder/checkpoint tests. |
| billing | recheck | `uvx modal app list` shows only stopped apps/0 tasks; `modal billing report --for "this month" -r d --json` sums to $30.03970752. |
| architecture | prepared | Added legal candidate-set self-attention. History+action-attn params: 4,646,401; history+card-summary+action-attn params: 4,767,617. Not trained yet due Modal spend limit. |
| validation | pass | `uvx ruff check` on touched training files passed; full `uv run pytest big2/training/big2_v2/tests/test_big2_v2.py` passed: 38 tests. |
| budget | recheck | Lead history-only L4 resume retried and again failed: workspace billing cycle spend limit reached. |
| validation | pass | Tiny CPU smoke with `--public-history-context --candidate-set-encoder attention` completed rollout+PPO update. |
| architecture | prepared | Added legal card-set attention pooling. History+card-attn params: 4,253,185; history+card-attn+action-attn params: 4,780,289. Not trained yet due Modal spend limit. |
| validation | pass | `uvx ruff check` on touched training files passed; full `uv run pytest big2/training/big2_v2/tests/test_big2_v2.py` passed: 41 tests. Tiny CPU smoke with public-history + card-attn completed rollout+PPO update. |
| budget | recheck | `uvx modal app list` shows only stopped apps/0 tasks; L4 lead history resume still fails at app creation with workspace billing cycle spend limit reached. |
| queue | added | `experiment_queue.md` stores compact recipe commands, priority order, parameter counts, and two-eval gates for lead resume plus cold-start history/card/action attention candidates. `validate_modal_recipes.py --markdown` confirms recipe flags/counts. |
| validation | pass | Queue recipe flags validated locally: all-attention and public-history-attention CPU smokes completed rollout+PPO update; parameter counts regenerated from `build_policy`. |
| budget | recheck | 2026-06-01 22:48 PDT: priority-1 `--gpu l4 --recipe history_resume` still fails at app creation with workspace billing cycle spend limit reached; app list shows only stopped apps/0 tasks. |
| tooling | added | `gate_metrics.mjs --compact` applies the two-disappointing-evals rule to metrics JSONL; latest `gate_snapshot.md` says all mirrored runs have 0 strikes. |
| validation | pass | Checkpoint architecture detection now prefers saved config with state-key fallback; `uvx ruff check` passed and full `uv run pytest big2/training/big2_v2/tests/test_big2_v2.py` passed: 42 tests. |
| architecture | refined | Replaced expensive per-candidate 52-card self-attention with set-conditioned attention pooling; CPU probe for `(512,256,52)` candidate masks took 0.086s and returned finite summaries. |
| validation | pass | Refactored card-attention pooling path validated: `uvx ruff check` passed, focused card tests passed, full `uv run pytest big2/training/big2_v2/tests/test_big2_v2.py` passed: 43 tests, and tiny public-history + card-attn CPU smoke completed rollout+PPO update. |
| architecture | refined | Card attention pooling now uses true multi-head scoring; params unchanged. CPU probe for `(512,256,52)` masks took 0.127s with 4 heads/head_dim 16. |
| validation | pass | Multi-head card-attn path validated: `uvx ruff check` passed, focused card tests passed, full `uv run pytest big2/training/big2_v2/tests/test_big2_v2.py` passed: 43 tests. |
| architecture | refined | Candidate-set attention now computes global candidate summary/value context after contextualizing legal actions; summary mode unchanged. |
| validation | pass | Latest 2026-06-02: `uvx ruff check` passed on local runner/update-device files; recipe validator passed; full `uv run pytest big2/training/big2_v2/tests/test_big2_v2.py` passed: 44 tests in 105.56s. |
| local | prepared | Added shared recipe module and `local_big2_v2_train.py`; b25/b50/b75/b100/b125 history checkpoints pulled from Modal volume and verified with `torch.load`. |
| local | benchmark | One resumed b126 batch, eval/checkpoint disabled: CPU 115.8s (rollout 39.9/update 75.9), all-MPS 114.6s (rollout 56.2/update 58.4), CPU rollout + MPS update 93.0s (rollout 37.6/update 55.4). Use `--device cpu --extra-args "--update-device mps"`. |
| local | b150 continue | Local CPU-rollout/MPS-update resume reached b150 and saved checkpoint. Eval: random 0.801, greedy 0.584, smart 0.423, G+S 1.008. Smart improved vs b125; G+S dipped only 0.002 from local best, so gate remains 0 strikes. |
| local | b175 continue | Local CPU-rollout/MPS-update resume reached b175 and saved checkpoint. Eval: random 0.831, greedy 0.581, smart 0.433, G+S 1.014. New run best for smart and G+S; gate remains 0 strikes, continue toward b200. |
| local | b200 continue | Local CPU-rollout/MPS-update resume reached b200 and saved checkpoint. Eval: random 0.855, greedy 0.632, smart 0.448, G+S 1.081. New run best for smart and G+S; gate remains 0 strikes, continue toward b225. |
| local | b225 continue/watch | Local CPU-rollout/MPS-update resume reached b225 and saved checkpoint. Eval: random 0.851, greedy 0.625, smart 0.435, G+S 1.061. This is the first strike after b200, but health is clean and the two-eval rule says continue toward b250. |
| local | b250 continue/watch | Local CPU-rollout/MPS-update resume reached b250 and saved checkpoint. Eval: random 0.836, greedy 0.632, smart 0.449, G+S 1.081. Gate reset to 0 strikes; continue, but watch low entropy/action confidence. |
| local | b275 continue/watch | Local CPU-rollout/MPS-update resume reached b275 and saved checkpoint. Eval: random 0.828, greedy 0.634, smart 0.430, G+S 1.063. Below b250, but gate keeps 0 strikes because retreat is under material threshold; continue to b300 before branching. |
| local | b300 continue | Local CPU-rollout/MPS-update resume reached b300 and saved checkpoint. Eval: random 0.858, greedy 0.651, smart 0.451, G+S 1.102. New history-only best with 0 strikes; continue toward b325/b550 while watching confidence. |
| local | b325 continue/watch | Local CPU-rollout/MPS-update resume reached b325 and saved checkpoint. Eval: random 0.839, greedy 0.640, smart 0.448, G+S 1.088. Below b300 but not a material retreat by gate rule; 0 strikes, continue toward b350 while watching confidence. |
| local | b350 continue/watch | Local CPU-rollout/MPS-update resume reached b350 and saved checkpoint. Eval: random 0.814, greedy 0.637, smart 0.445, G+S 1.082. This is strike 1 after b300; technical health is clean, so continue to b375 before cutting or branching. |
| local | b375 cut/branch | Local CPU-rollout/MPS-update resume reached b375 and saved checkpoint. Eval: random 0.817, greedy 0.635, smart 0.444, G+S 1.079. This is strike 2; keep b300 as best history-only and shift to card/action attention cold starts. |
