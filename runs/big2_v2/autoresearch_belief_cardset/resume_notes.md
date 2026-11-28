# Belief/Card-Set Resume Notes

Current state: local fallback continued the lead history-only run to b375.
Best history-only checkpoint remains b300; it is ahead of the combined branch on
greedy+smart but still below the reference. b350 and b375 are two consecutive
material retreats, so the gate says cut/branch. Next priority is the prepared
card/action attention cold-start queue.

Latest recheck: 2026-10-07, `uvx modal app list` succeeds and shows no active
apps/tasks. The old app-creation spend-limit failure from 2026-06-01 has not
yet been re-tested, so try the Modal L4 launch first and fall back locally only
if app creation is still blocked.

Runnable queued commands live in `experiment_queue.md`.
Gate decisions can be regenerated with `gate_metrics.mjs --compact`; latest
compact output is in `gate_snapshot.md`.

Local checkpoint mirror: b25, b50, b75, b100, and b125 for
`modal_belief_history_seed9401` were downloaded from the Modal volume and
verified with `torch.load` on 2026-06-02. Local continuation saved b150 at
`runs/big2_v2/modal_belief_history_seed9401_checkpoints/batch_000150.pt` and
b175 at
`runs/big2_v2/modal_belief_history_seed9401_checkpoints/batch_000175.pt`, then
b200 at
`runs/big2_v2/modal_belief_history_seed9401_checkpoints/batch_000200.pt`, then
b225 at
`runs/big2_v2/modal_belief_history_seed9401_checkpoints/batch_000225.pt`, then
b250 at
`runs/big2_v2/modal_belief_history_seed9401_checkpoints/batch_000250.pt`, then
b275 at
`runs/big2_v2/modal_belief_history_seed9401_checkpoints/batch_000275.pt`, then
b300 at
`runs/big2_v2/modal_belief_history_seed9401_checkpoints/batch_000300.pt`, then
b325 at
`runs/big2_v2/modal_belief_history_seed9401_checkpoints/batch_000325.pt`, then
b350 at
`runs/big2_v2/modal_belief_history_seed9401_checkpoints/batch_000350.pt`, then
b375 at
`runs/big2_v2/modal_belief_history_seed9401_checkpoints/batch_000375.pt`.

Best durable ablation checkpoint:

| run | checkpoint | random | greedy | smart | greedy+smart | read |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `modal_belief_history_seed9401` | b300 local | 0.858 | 0.651 | 0.451 | 1.102 | Lead branch; new smart/G+S best, 0 strikes, still below reference. |
| `modal_cardset_seed9402` | b125 | 0.809 | 0.555 | 0.396 | 0.952 | Improving but behind history-only. |

Resume priority:

1. Start `modal_belief_cardattn_seed9501`; card attention is the next lowest-cost legal architecture branch.
2. Start `modal_belief_actionattn_seed9502` if card attention does not show a stronger read by b75/b125.
3. Run the combined card/action attention branch only if budget can support a longer read.

Run cutoff rule: require two consecutive disappointing evals before stopping or
branching. One noisy eval should be logged as a watch item, not treated as a
decision by itself.

Card-attention launch command:

```bash
uvx modal run modal_big2_v2_train.py --gpu l4 --recipe card_attn
```

If L4 is blocked but T4 capacity is available, use `--gpu t4` with the same command.

Local fallback command:

```bash
uv run python local_big2_v2_train.py --recipe card_attn --batches 75 \
  --device cpu --extra-args "--update-device mps"
```

Local timing probe, one resumed b126 batch with eval/checkpoint disabled:
CPU `115.8s`, all-MPS `114.6s`, CPU rollout plus MPS update `93.0s`. Use the
hybrid local command above. Post-probe b126-b149 batches were usually
`~89-100s`; b150 eval/checkpoint batch took `296.98s`; b175
eval/checkpoint batch took `315.31s`; b200 eval/checkpoint batch took
`308.35s`; b225 eval/checkpoint batch took `320.27s`; b250
eval/checkpoint batch took `322.45s`; b275 eval/checkpoint batch took
`324.54s`; b300 eval/checkpoint batch took `325.09s`; b325
eval/checkpoint batch took `313.39s`; b350 eval/checkpoint batch took
`445.54s`; b375 eval/checkpoint batch took `433.73s`.

Untrained legal architecture candidate: cold-start history-only attention encoder
after the lead GRU history branch gets more evals, using the same flags plus
`--public-history-encoder attention`. Do not use this flag when resuming the
existing GRU checkpoint.

Untrained legal action-set candidate: cold-start history-only with candidate
self-attention after the lead GRU branch gets more evals, using the same history
flags plus `--candidate-set-encoder attention`. Expected size is 4,646,401
trainable params with `--history-hidden 192`; history + card-summary + action
attention is 4,767,617 params. Keep existing resumes on the default `summary`
encoder.

Untrained legal card-set candidate: cold-start history + card attention pooling
after the lead GRU branch gets more evals, using the same history flags plus
`--card-set-context --card-set-encoder attention --card-emb-dim 64`. Expected
size is 4,253,185 trainable params with `--history-hidden 192`; adding action
self-attention too is 4,780,289 params. Keep existing resumes on the default
card `summary` encoder.
