# Belief/Card/Action Experiment Queue

Purpose: runnable queue for the legal public-history, card-set, and action-set
experiments. Try Modal L4 first; use the local fallback only if app creation is
still blocked.

Global gate: wait for two consecutive disappointing evals before stopping a run.
A disappointing eval means smart or greedy+smart materially retreats from the
local best without a compensating gain elsewhere, or technical metrics degrade.
One noisy eval is a watch item.

Reference to beat: `dynamic_action_winloss_table_profiles_seed2442` b550:
random `0.887`, greedy `0.680`, smart `0.499`, greedy+smart `1.179`.

## Priority Matrix

| priority | run | state | params | command/read |
| ---: | --- | --- | ---: | --- |
| 1 | `modal_belief_cardattn_seed9501` | cold start next | 4,253,185 | History-only cut at b375; test whether card-set attention pooling fixes the summary bottleneck without action-set cost. |
| 2 | `modal_belief_actionattn_seed9502` | cold start | 4,646,401 | Tests whether legal-action-set interactions improve move ranking. |
| 3 | `modal_belief_card_action_attn_seed9503` | cold start | 4,780,289 | Combined card/action attention; run only if budget can support a longer read. |
| 4 | `modal_belief_history_attn_seed9504` | cold start | 3,982,977 | Public-history attention instead of GRU; lower priority now that GRU history has plateaued. |
| 5 | `modal_belief_history_seed9401` | cut at local b375 | 4,119,297 | Best checkpoint b300; b350/b375 are two material strikes, so do not resume unless explicitly retesting. |

Validate recipe flags and parameter counts before launching:

```bash
uv run python runs/big2_v2/autoresearch_belief_cardset/validate_modal_recipes.py --markdown
```

## Recipe Commands

Stopped history-only resume:

```bash
# Best checkpoint is b300; do not continue this branch without a new hypothesis.
uvx modal run modal_big2_v2_train.py --gpu l4 --recipe history_resume
```

Local fallback if Modal app creation is blocked:

```bash
uv run python local_big2_v2_train.py --recipe card_attn --batches 75 \
  --device cpu --extra-args "--update-device mps"
```

PyTorch calls the Apple GPU backend `mps`; `local_big2_v2_train.py` also accepts
`mips` as an alias. Keep rollout on CPU and use `--update-device mps`; all-MPS
was not materially faster because Rust env tensors cross CPU/GPU every step.

Cold-start history + card attention pooling:

```bash
uvx modal run modal_big2_v2_train.py --gpu l4 --recipe card_attn
```

Cold-start history + action attention:

```bash
uvx modal run modal_big2_v2_train.py --gpu l4 --recipe action_attn
```

Cold-start history + card attention pooling + action attention:

```bash
uvx modal run modal_big2_v2_train.py --gpu l4 --recipe card_action_attn
```

Cold-start public-history attention:

```bash
uvx modal run modal_big2_v2_train.py --gpu l4 --recipe history_attn
```

T4 fallback: change `--gpu l4` to `--gpu t4` for any command if L4 capacity is
blocked but T4 app creation works. Recipe defaults live in
`modal_big2_v2_train.py`; explicit `--run-name`, `--batches`, `--seed`, and
`--extra-args` still override or extend a recipe when needed.

## Read Rules

- Do not evaluate cold starts before b75 except for technical failure.
- Do not cut before two consecutive disappointing evals.
- Use `gate_metrics.mjs` to compute the strike count from metrics JSONL instead
  of eyeballing noisy eval rows.
- If a run is still improving at b300, continue toward b550 rather than
switching architectures.
- Preserve current-run checkpoint opponents only unless explicitly testing
cross-run checkpoint pools.
