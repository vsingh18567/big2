# Best-550 Checkpoint Note

This note captures the key facts for the current best Big2 v2 policy so future
iterations have a stable reference point.

## Checkpoint

Best checkpoint:

`runs/big2_v2/dynamic_action_winloss_table_profiles_seed2442_checkpoints/batch_000550.pt`

Reference eval:

| random | greedy | smart | greedy+smart |
| ---: | ---: | ---: | ---: |
| 0.887 | 0.680 | 0.499 | 1.179 |

Run metrics:

`runs/big2_v2/dynamic_action_winloss_table_profiles_seed2442_metrics.jsonl`

The run was warm-started from:

`runs/big2_v2/candidate_context_single_learner_seed1442_checkpoints/batch_000100.pt`

## Model Size

From the batch-550 checkpoint state dict:

| item | count |
| --- | ---: |
| trainable params | 3,862,785 |
| non-trainable buffer values | 1,733,233 |
| total state dict values | 5,596,018 |

Approximate raw fp32 sizes:

| item | size |
| --- | ---: |
| trainable weights | 14.7 MiB |
| full model state including buffers | 21.3 MiB |
| checkpoint file on disk | 51 MiB |

The main non-trainable buffer is `move_features`, which stores the legal-move
feature table. The checkpoint file is larger than raw model state because it
also includes optimizer state, config, and metrics.

## Training Time

Timing was computed from per-batch `timing.batch_seconds` fields in:

`runs/big2_v2/dynamic_action_winloss_table_profiles_seed2442_metrics.jsonl`

| span | seconds | wall time | samples |
| --- | ---: | ---: | ---: |
| run start through best batch 550 | 35,720 | 9h 55m | 23,775,680 |
| full run through batch 650 | 42,215 | 11h 44m | 28,085,682 |

Timing breakdown through batch 550:

| category | hours |
| --- | ---: |
| rollout | 4.25 |
| PPO update | 4.71 |
| eval | 0.96 |
| checkpoint writes | ~0.00 |

The warm-start parent run
`candidate_context_single_learner_seed1442` took about 3,677 seconds
(`1h 01m`) through batch 100. Counting that direct parent, the warm-start
lineage to best-550 is about `10h 56m`, not including earlier ancestors.

The best run config used `device: "cpu"`, so these are CPU training timings.

## Machine Specs At Capture Time

Captured on 2026-05-31.

| item | value |
| --- | --- |
| machine | MacBook Pro |
| model identifier | Mac17,9 |
| chip | Apple M5 Pro |
| CPU cores | 15 total, reported as 5 Super + 10 Performance |
| GPU | Apple M5 Pro, 16 cores, Metal supported |
| memory | 24 GB |
| architecture | arm64 |
| macOS | 26.4.1, build 25E253 |
| Darwin kernel | 25.4.0 |
| root disk | 1.8 TiB total, about 1.6 TiB available |
| Python | 3.13.0 |
| PyTorch | 2.9.0 |
| PyTorch MPS | available and built |

## Practical Baseline

Use this checkpoint as the reference model unless a later run clearly exceeds
it over multiple eval checkpoints. Treat small eval differences below roughly
2-3 percentage points as noise unless they persist.
