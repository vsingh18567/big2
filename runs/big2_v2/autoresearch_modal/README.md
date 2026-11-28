# Big2 v2 Modal Autoresearch

This folder tracks the Modal-based architecture search that starts from the
best known Big2 v2 recipe but tests model-capacity and scoring-head changes.

Budget:

- Modal credits available: `$50`
- Operational stop point: `$45` reported spend
- Wall-clock window: 24 hours
- Default GPU: T4
- L4 is enabled for models that exceed T4 memory or are too slow with reduced
  minibatches.

Reference to beat:

| checkpoint | random | greedy | smart | greedy+smart |
| --- | ---: | ---: | ---: | ---: |
| `dynamic_action_winloss_table_profiles_seed2442` batch 550 | 0.887 | 0.680 | 0.499 | 1.179 |

Primary target is greedy+smart. Random, greedy, and smart are all tracked, but
small eval differences under roughly 0.02-0.03 should be treated as noise
unless they repeat across checkpoints.

## Current Experiment Set

Stage 0 uses short no-eval/no-checkpoint probes to validate speed, memory, and
metric shape. Stage 1 promotes only healthy candidates to 100-batch runs with
eval/checkpoint every 25 batches.

| run | architecture | stage | status |
| --- | --- | --- | --- |
| `modal_arch_probe_control_dot_512_seed9001` | baseline dot, 512/128/128/256 | stage 0 | complete |
| `modal_arch_probe_action_heavy_dot_seed9002` | dot, 512/256/256/512 | stage 0 | complete |
| `modal_arch_probe_wide_residual_mlp_seed9003` | residual MLP, 768/192/192/384, hidden 384 | stage 0 | complete |
| `modal_arch_probe_lead_response_seed9004` | lead/response dot, 768/192/192/384 | stage 0 | complete |
| `modal_arch_s1_control_dot_512_seed9101` | baseline dot, 512/128/128/256 | stage 1 | planned |
| `modal_arch_s1_action_heavy_dot_seed9102` | dot, 512/256/256/512 | stage 1 | planned |
| `modal_arch_s1_lead_response_seed9104` | lead/response dot, 768/192/192/384 | stage 1 | planned |

## Stage 0 Result

| run | params | avg batch sec | avg rollout sec | avg update sec | read |
| --- | ---: | ---: | ---: | ---: | --- |
| `modal_arch_probe_control_dot_512_seed9001` | 3,865,089 | 39.67 | 17.53 | 22.09 | healthy control |
| `modal_arch_probe_action_heavy_dot_seed9002` | 7,458,305 | 52.57 | 18.25 | 34.27 | healthy, action capacity costs ~33% batch time |
| `modal_arch_probe_wide_residual_mlp_seed9003` | 7,347,458 | 68.89 | 19.79 | 49.05 | healthy but expensive on T4 |
| `modal_arch_probe_lead_response_seed9004` | 7,494,145 | 46.37 | 17.66 | 28.67 | healthy and cheaper than action-heavy |

Stage 1 promotes control, action-heavy, and lead-response. Residual MLP is
deferred because it is much slower and Stage 0 does not provide eval evidence.

## Stage 1 First Eval

All Stage 1 runs are cold-start T4 jobs with eval/checkpoint every 25 batches
and `--eval-games 256`.

| run | batch | random | greedy | smart | greedy+smart | read |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_control_dot_512_seed9101` | 25 | 0.774 | 0.421 | 0.260 | 0.681 | baseline cold-start control |
| `modal_arch_s1_action_heavy_dot_seed9102` | 25 | 0.788 | 0.449 | 0.289 | 0.738 | early leader |
| `modal_arch_s1_lead_response_seed9104` | 25 | 0.733 | 0.419 | 0.269 | 0.688 | close to control, below action-heavy |

Billing after first Stage 1 evals: about `$1.12` reported spend today.

Batch 50:

| run | batch | random | greedy | smart | greedy+smart | read |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_control_dot_512_seed9101` | 50 | 0.803 | 0.519 | 0.304 | 0.822 | improving but behind |
| `modal_arch_s1_action_heavy_dot_seed9102` | 50 | 0.828 | 0.541 | 0.363 | 0.904 | still clear leader |
| `modal_arch_s1_lead_response_seed9104` | 50 | 0.794 | 0.539 | 0.347 | 0.886 | second, close on greedy |

Billing after batch 50 reads: about `$1.87` reported spend today. Keep all
three running to batch 100 because spend is low and the batch-75/100 curve is
more informative than a hard early stop.

Batch 100:

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_control_dot_512_seed9101` | 100 | 0.828 | 0.558 | 0.390 | 0.947 | stop as control |
| `modal_arch_s1_action_heavy_dot_seed9102` | 100 | 0.827 | 0.546 | 0.419 | 0.965 | promote as smart-oriented second |
| `modal_arch_s1_lead_response_seed9104` | 100 | 0.830 | 0.603 | 0.404 | 1.007 | promote as combined leader |

Billing after Stage 1 completion: about `$2.97` reported spend today.

## Stage 2 Result

Stage 2 resumed the two promoted model-change runs from batch 100 to batch 150
with `--eval-games 512`.

| run | best batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_action_heavy_dot_seed9102` | 150 | 0.841 | 0.592 | 0.419 | 1.011 | continue; best current architecture |
| `modal_arch_s1_lead_response_seed9104` | 100 | 0.830 | 0.603 | 0.404 | 1.007 | stop/deprioritize; regressed after 100 |

Batch 150 read:

| run | random | greedy | smart | greedy+smart |
| --- | ---: | ---: | ---: | ---: |
| `modal_arch_s1_action_heavy_dot_seed9102` | 0.841 | 0.592 | 0.419 | 1.011 |
| `modal_arch_s1_lead_response_seed9104` | 0.830 | 0.580 | 0.419 | 1.000 |

Billing after Stage 2: about `$3.99` reported spend today. The action-heavy
dot model is improving monotonically on greedy+smart through batch 150, so it
is the next continuation candidate.

## Stage 3 In Progress

Stage 3 continues only `modal_arch_s1_action_heavy_dot_seed9102` toward batch
300.

| batch | random | greedy | smart | greedy+smart |
| ---: | ---: | ---: | ---: | ---: |
| 150 | 0.841 | 0.592 | 0.419 | 1.011 |
| 175 | 0.848 | 0.591 | 0.442 | 1.033 |

Batch 175 improved mostly through smart-opponent strength. Billing after this
read is about `$4.27` reported spend today.

Batch 200:

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_action_heavy_dot_seed9102` | 200 | 0.838 | 0.594 | 0.436 | 1.029 | stop; flat versus 175 |

## Legal Architecture Follow-Ups

Rejected opponent-identity conditioning and hand-engineered public-pressure
candidate features. Current model-change search should preserve a single
opponent-agnostic policy and only use legal/public/current-player-relative
state already available to the policy.

| run | gpu | architecture | params | avg batch sec | read |
| --- | --- | --- | ---: | ---: | --- |
| `modal_arch_probe_wide_dot_seed9007` | T4 | dot, 768/192/192/384 | 6,903,553 | 45.75 | efficient state-width control |
| `modal_arch_probe_action_plus_dot_mb1024_seed9006` | T4 | dot, 512/320/320/640 | 9,476,097 | 67.55 | viable but slower |
| `modal_arch_probe_very_action_heavy_dot_seed9005` | T4 | dot, 512/384/384/768 | 11,641,345 | n/a | OOM at minibatch 2048 |
| `modal_arch_probe_very_action_heavy_dot_mb512_seed9005` | T4 | dot, 512/384/384/768 | 11,641,345 | 75.96 | fits with smaller minibatch; too slow |
| `modal_arch_probe_very_action_heavy_dot_l4_seed9008` | L4 | dot, 512/384/384/768 | 11,641,345 | 53.25 | fits at minibatch 2048; promote |

Wide-dot T4 Stage 1 reached batch 25 with random `0.773`, greedy `0.452`,
smart `0.296`, greedy+smart `0.749`, but repeated Modal preemptions before
batch 50 made the 25-batch checkpoint cadence visible as a risk. We are keeping
checkpoint/eval cadence at 25 for now because batch-5 checkpointing burns time
on frequent snapshots. Revisit only if preemption loss dominates again.

Current reported spend after L4 probe and interrupted wide-dot work: about
`$5.71`.

## L4 Very-Action-Heavy Stage 1

Cold-start L4 run:
`modal_arch_s1_very_action_heavy_dot_l4_seed9106`, dot head,
`512/384/384/768`, `11,641,345` trainable params.

| batch | random | greedy | smart | greedy+smart | decision |
| ---: | ---: | ---: | ---: | ---: | --- |
| 25 | 0.788 | 0.469 | 0.318 | 0.787 | early, behind |
| 50 | 0.824 | 0.558 | 0.370 | 0.928 | stopped after checkpoint |

Non-eval L4 batches after checkpoint 50 are about `50s` total. The batch-50
split was `14.51s` rollout, `35.89s` PPO update, `121.57s` eval, and `0.35s`
checkpoint.

Operational correction: avoid `modal run -d` for supervised research runs
unless the app id is tracked and stopped explicitly. Detached apps kept running
after local clients were killed, which caused unnecessary spend. All active
detached `big2-v2` apps were stopped after this read.

Final metric downloads showed two extra side effects from those detached apps:
`modal_arch_s1_action_heavy_dot_seed9102` reached batch 216 without another
eval, and `modal_arch_s1_wide_dot_seed9105` reached batch 75 with greedy+smart
`0.886` at batch 50 and `0.935` at batch 75.

Current reported spend after the cleanup: about `$9.47`.

## Long-Horizon Capacity Pivot

The old training runs generally flatten around batch `300`, so early evals are
now treated as sanity checks rather than promotion proof. The current plan is to
use parallel T4 runs for hypotheses that can run long enough to test the plateau
region, while reserving L4 for architectures that do not fit T4.

Current runs:

| run | app id | gpu | status | latest read |
| --- | --- | --- | --- | --- |
| `modal_arch_s1_wide_dot_seed9105` | `ap-SH8OqiHovC6DQwAGWBIjQ9` | T4 | running attached to 300 | last downloaded batch 118; best eval batch 75 greedy+smart `0.935` |
| `modal_arch_s1_action_heavy_mlp_l4_seed9108` | `ap-A7P45N5H7OC09YsOJ59XLW` | L4 | running attached to 25 | last downloaded batch 19; no eval yet |
| `modal_arch_s1_action_heavy_mlp_seed9107` | `ap-tl9zWSoJllLdM8vA2l8Ete` | T4 | stopped | OOM before first batch |
| `modal_arch_s1_wide_residual_mlp_seed9109` | `ap-713xKe90kjknEAiSKXTcqZ` | T4 | stopped | OOM after batch 2 |

Timing snapshot:

| run | params | recent batch sec | rollout sec | update sec |
| --- | ---: | ---: | ---: | ---: |
| `modal_arch_s1_wide_dot_seed9105` | 6,903,553 | 45.94 | 20.97 | 24.92 |
| `modal_arch_s1_action_heavy_mlp_l4_seed9108` | 8,246,786 | 53.84 | 15.19 | 38.62 |
| `modal_arch_s1_wide_residual_mlp_seed9109` | 7,347,458 | 67.02 | 19.85 | 47.13 |

Decision: keep the wide-dot T4 run moving toward 300. Let the L4 MLP run reach
its batch-25 sanity eval, then stop or promote based on actual score. Do not
spend more on the residual-MLP T4 shape at minibatch 2048.

Current reported spend at this snapshot: about `$9.94`.

## Latest Decisions

`modal_arch_s1_action_heavy_mlp_l4_seed9108` completed batch 25 with random
`0.800`, greedy `0.492`, smart `0.317`, greedy+smart `0.809`. It is not strong
enough to justify a long L4 continuation while cheaper T4 plateau tests remain
open.

`modal_arch_s1_wide_dot_seed9105` was preempted before batch 125 and restarted
from the batch-100 checkpoint. The old app `ap-SH8OqiHovC6DQwAGWBIjQ9` was
stopped, and the run was relaunched attached as `ap-Z3kPHFZEqUVMVsH1zhjb9T`
with checkpoint interval `10` and eval interval `25`. This avoids the wasteful
batch-5 cadence while limiting preemption loss for the long-horizon T4 run.

Current reported spend after the relaunch: about `$10.18`.

## Wide-Dot Batch 125 Read

`modal_arch_s1_wide_dot_seed9105` reached batch 125 after the checkpoint-10
relaunch.

| batch | random | greedy | smart | greedy+smart |
| ---: | ---: | ---: | ---: | ---: |
| 75 | 0.819 | 0.554 | 0.381 | 0.935 |
| 125 | 0.830 | 0.590 | 0.408 | 0.998 |

Decision: keep wide-dot running on T4 toward the plateau region. It is improving
again and is cheap enough to test the batch-250 to batch-300 flattening
hypothesis. Batch-10 checkpointing is acceptable for this long run because
observed checkpoint writes are around `0.3s`, and it limits Modal preemption
loss without using the rejected batch-5 cadence.

Current reported spend after this read: about `$10.46`.

## Wide-Dot Batch 150 Read

| batch | random | greedy | smart | greedy+smart |
| ---: | ---: | ---: | ---: | ---: |
| 125 | 0.830 | 0.590 | 0.408 | 0.998 |
| 150 | 0.812 | 0.584 | 0.385 | 0.969 |

Batch 150 dipped from batch 125, but the run remains competitive and should
continue to at least batch 175. The plateau hypothesis cannot be answered by a
single noisy mid-run eval.

Current reported spend after this read: about `$10.74`.

## Wide-Dot Batch 175 Read

| batch | random | greedy | smart | greedy+smart |
| ---: | ---: | ---: | ---: | ---: |
| 125 | 0.830 | 0.590 | 0.408 | 0.998 |
| 150 | 0.812 | 0.584 | 0.385 | 0.969 |
| 175 | 0.815 | 0.575 | 0.416 | 0.991 |

Batch 175 recovered on smart but remains below the previous action-heavy
batch-200 combined score of `1.029`. Continue to batch 200 because the run is
still cheap and the goal is to observe behavior closer to the historical
flattening region.

Current reported spend after this read: about `$10.98`.

## Wide-Dot Batch 200 Read

| batch | random | greedy | smart | greedy+smart |
| ---: | ---: | ---: | ---: | ---: |
| 125 | 0.830 | 0.590 | 0.408 | 0.998 |
| 150 | 0.812 | 0.584 | 0.385 | 0.969 |
| 175 | 0.815 | 0.575 | 0.416 | 0.991 |
| 200 | 0.823 | 0.585 | 0.416 | 1.001 |

Batch 200 is behind the previous action-heavy dot batch-200 score
(`0.838/0.594/0.436`, greedy+smart `1.029`), but it is close enough to keep
running because the experiment is primarily about behavior near and beyond the
old batch-300 plateau.

Timing at batch 200: `227.7s` total, with `22.6s` rollout, `26.9s` update,
`173.6s` eval, and `0.35s` checkpoint. Checkpointing every 10 batches is cheap;
eval cadence is the expensive part on eval batches.

Current reported spend after this read: about `$11.23`.

## Overnight Plan

At local `2026-05-31 23:28 PDT`, the user gave the run until
`2026-06-01 12:00 PDT`, with a rough `$50` budget and permission to go slightly
over only to finish a promising run.

Plan:

- continue `modal_arch_s1_wide_dot_seed9105` toward batch 300;
- launch one parallel T4 `lead_response_dot` bet because it uses only legal
  game-state information, not opponent identity;
- choose final run settings around `04:00-05:00 PDT`;
- keep eval and billing checkpoints summarized here and in `live_log.md`.

Launched `modal_arch_s1_lead_response_dot_seed9110` on T4. It has `4,127,745`
trainable parameters and uses separate lead/response state projections based
only on public game state. Initial ordinary batch timing was `38.2s`, faster
than wide-dot's roughly `48-51s`.

## Wide-Dot Batch 225 Read

| batch | random | greedy | smart | greedy+smart |
| ---: | ---: | ---: | ---: | ---: |
| 175 | 0.815 | 0.575 | 0.416 | 0.991 |
| 200 | 0.823 | 0.585 | 0.416 | 1.001 |
| 225 | 0.830 | 0.589 | 0.416 | 1.005 |

Wide-dot is still behind the previous action-heavy dot batch-200 combined score
of `1.029`, but it is inching upward and should continue to batch 250 before a
hard decision. Current reported spend after this read, with two T4 apps active:
about `$11.60`.

## Lead/Response Dot Batch 25 Read

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_lead_response_dot_seed9110` | 25 | 0.772 | 0.401 | 0.280 | 0.681 | stopped |

The smaller legal lead/response routing model is fast but not competitive.
Stopped its Modal app and preserved metrics locally.

Best Modal evidence remains `modal_arch_s1_action_heavy_dot_seed9102`, with
greedy+smart `1.033` at batch 175 and `1.029` at batch 200.

Current reported spend after stopping lead/response: about `$11.84`.

## Action-Heavy Dot Resume

Resumed the strongest observed Modal candidate,
`modal_arch_s1_action_heavy_dot_seed9102`, from its remote checkpoint:

- params: `7,458,305`
- prior best: batch 175 `0.848/0.591/0.442`, greedy+smart `1.033`
- prior latest: batch 200 `0.838/0.594/0.436`, greedy+smart `1.029`
- resumed target: batch 650
- changed ops knobs: checkpoint interval `10`, eval interval `25`, eval games
  `512`

This is the current final-family bet unless wide-dot overtakes it by batch
250/300.

## Wide-Dot Batch 250 Read

| batch | random | greedy | smart | greedy+smart |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 0.823 | 0.585 | 0.416 | 1.001 |
| 225 | 0.830 | 0.589 | 0.416 | 1.005 |
| 250 | 0.834 | 0.612 | 0.438 | 1.050 |

Wide-dot is now the leading Modal architecture, beating the prior action-heavy
best combined score of `1.033`. Continue it toward batch 300 and use the
resumed action-heavy eval as a control.

Billing note: local midnight reset `modal billing report --for today`; June 1
spend was about `$0.03` immediately after midnight, with about `$11.84` carried
from May 31, so cumulative experiment spend is about `$11.87` plus active
runtime.

## Action-Heavy Dot Batch 225 Read

| run | batch | random | greedy | smart | greedy+smart |
| --- | ---: | ---: | ---: | ---: | ---: |
| `modal_arch_s1_wide_dot_seed9105` | 250 | 0.834 | 0.612 | 0.438 | 1.050 |
| `modal_arch_s1_action_heavy_dot_seed9102` | 225 | 0.842 | 0.646 | 0.460 | 1.106 |

Action-heavy is now the leading final-family run again. Keep it running toward
and past batch 300; keep wide-dot alive to at least the next eval because it is
still improving and comparatively cheaper.

June 1 reported spend after this read: about `$0.52`; cumulative experiment
spend is about `$12.35` before active runtime after the report.

## Wide-Dot Batch 275 Read

| batch | random | greedy | smart | greedy+smart |
| ---: | ---: | ---: | ---: | ---: |
| 250 | 0.834 | 0.612 | 0.438 | 1.050 |
| 275 | 0.814 | 0.605 | 0.460 | 1.065 |

Wide-dot improved combined score but remains behind action-heavy batch 225
(`1.106`). Continue to batch 300; action-heavy remains the primary final
candidate.

June 1 reported spend after this read: about `$0.65`; cumulative experiment
spend is about `$12.49` before active runtime after the report.

## Action-Heavy Batch 250 + Wide-Dot Completion

| run | batch | random | greedy | smart | greedy+smart |
| --- | ---: | ---: | ---: | ---: | ---: |
| `modal_arch_s1_action_heavy_dot_seed9102` | 225 | 0.842 | 0.646 | 0.460 | 1.106 |
| `modal_arch_s1_action_heavy_dot_seed9102` | 250 | 0.835 | 0.607 | 0.434 | 1.041 |
| `modal_arch_s1_wide_dot_seed9105` | 275 | 0.814 | 0.605 | 0.460 | 1.065 |
| `modal_arch_s1_wide_dot_seed9105` | 300 | 0.838 | 0.604 | 0.461 | 1.064 |

Wide-dot completed its planned 300 batches and is not being extended. The best
checkpoint remains action-heavy batch 225, but the active action-heavy run
should continue through batch 275/300 to test whether the peak returns.

Active app after this read: `ap-hGApXZ9NDTvCmRlDq4LzFe` only. June 1 reported
spend: about `$1.11`; cumulative experiment spend: about `$12.95`.

## Action-Heavy Batch 275 Read

| batch | random | greedy | smart | greedy+smart |
| ---: | ---: | ---: | ---: | ---: |
| 225 | 0.842 | 0.646 | 0.460 | 1.106 |
| 250 | 0.835 | 0.607 | 0.434 | 1.041 |
| 275 | 0.841 | 0.609 | 0.436 | 1.045 |

Batch 225 remains the best checkpoint. Batch 275 recovered only slightly from
the batch-250 dip, so continue to batch 300 before deciding whether to let this
run continue or redirect budget to a fresh action-heavy seed / optimization
variant.

June 1 reported spend after this read: about `$1.41`; cumulative experiment
spend: about `$13.25`.

## Action-Heavy Batch 300 Stop Decision

| batch | random | greedy | smart | greedy+smart |
| ---: | ---: | ---: | ---: | ---: |
| 225 | 0.842 | 0.646 | 0.460 | 1.106 |
| 250 | 0.835 | 0.607 | 0.434 | 1.041 |
| 275 | 0.841 | 0.609 | 0.436 | 1.045 |
| 300 | 0.863 | 0.589 | 0.464 | 1.053 |

The resumed action-heavy run was stopped after batch 303. Batch 225 remains the
best checkpoint, but the later evaluations make it look like a spike, not a
stable improvement. Next budget should go to cold-start T4 runs that change
legal model capacity: residual MLP scoring on the action-heavy trunk, and a
hybrid wider state/action-heavy dot model.

June 1 reported spend after this read: about `$1.70`; cumulative experiment
spend: about `$13.54`. All Modal apps were stopped before the next launch.

## S2 Parallel T4 Launches

Cold-start T4 runs launched around `2026-06-01 01:48 PDT`:

| run | app | params | status |
| --- | --- | ---: | --- |
| `modal_arch_s2_hybrid_wide_action_dot_seed9203` | `ap-WfXucjIpBSwEeVqjESH6Gj` | 8,872,193 | running |
| `modal_arch_s2_residual_mlp_action_heavy_seed9201` | `ap-duhLqKWKQI2s6tLOUtgGS2` | 8,246,786 | OOM on first backward |
| `modal_arch_s2_residual_mlp_action_heavy_mb1024_seed9201` | `ap-sAOgbw8pl2Yrns8BsnAbNf` | 7,852,546 | running |

The residual MLP scorer exceeded T4 memory with `mini_batch_size=2048`, so it
was relaunched with `mini_batch_size=1024` and `logit_hidden=256`. The hybrid
wide/action-heavy dot run started normally. Early timing: hybrid is about
`53-54s` per batch, residual MLP is about `72-74s` per batch.

## S2 Batch 25 Read

| run | random | greedy | smart | greedy+smart |
| --- | ---: | ---: | ---: | ---: |
| `s1_action_heavy_dot` b25 baseline | 0.788 | 0.449 | 0.289 | 0.738 |
| `s2_hybrid_wide_action_dot` | 0.762 | 0.460 | 0.292 | 0.752 |
| `s2_residual_mlp_action_heavy_mb1024` | 0.757 | 0.414 | 0.299 | 0.712 |

Keep both S2 jobs to batch 50. Hybrid is slightly ahead of the old action-heavy
b25 baseline; residual MLP is behind but gets one more checkpoint because b25 is
early. June 1 reported spend after this read: about `$2.54`; cumulative
experiment spend: about `$14.38`.

## S2 Hybrid Batch 50 Read

| run | batch | random | greedy | smart | greedy+smart |
| --- | ---: | ---: | ---: | ---: | ---: |
| `s1_action_heavy_dot` baseline | 50 | 0.828 | 0.541 | 0.363 | 0.904 |
| `s2_hybrid_wide_action_dot` | 25 | 0.762 | 0.460 | 0.292 | 0.752 |
| `s2_hybrid_wide_action_dot` | 50 | 0.809 | 0.547 | 0.372 | 0.919 |

Hybrid is slightly ahead of the old action-heavy b50 reference. Keep it running
to b75/b100. Residual MLP is still pending b50.

## S2 Residual Batch 50 Stop Decision

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot` baseline | 50 | 0.828 | 0.541 | 0.363 | 0.904 | old reference |
| `s2_hybrid_wide_action_dot` | 50 | 0.809 | 0.547 | 0.372 | 0.919 | keep |
| `s2_residual_mlp_action_heavy_mb1024` | 50 | 0.779 | 0.507 | 0.358 | 0.865 | stopped |

Residual MLP was stopped after b50. It was slower and weaker than hybrid. Only
`modal_arch_s2_hybrid_wide_action_dot_seed9203` remains active. June 1 reported
spend after this read: about `$3.19`; cumulative experiment spend: about
`$15.03`.

## S2 Action-Heavy Fresh Seed Launch

Launched `modal_arch_s2_action_heavy_dot_seed9205` on T4 around
`2026-06-01 03:00 PDT`.

| run | app | params | status |
| --- | --- | ---: | --- |
| `modal_arch_s2_hybrid_wide_action_dot_seed9203` | `ap-WfXucjIpBSwEeVqjESH6Gj` | 8,872,193 | running |
| `modal_arch_s2_action_heavy_dot_seed9205` | `ap-H8JyAcbiu9FGihMhVtTc7u` | 7,458,305 | running |

This is the exploitation/final-family bet because action-heavy dot still owns
the best checkpoint so far; hybrid remains the capacity bet.

## S2 Hybrid Batch 75 Read

| run | batch | random | greedy | smart | greedy+smart |
| --- | ---: | ---: | ---: | ---: | ---: |
| `s1_action_heavy_dot` baseline | 75 | 0.809 | 0.549 | 0.408 | 0.957 |
| `s2_hybrid_wide_action_dot` | 50 | 0.809 | 0.547 | 0.372 | 0.919 |
| `s2_hybrid_wide_action_dot` | 75 | 0.814 | 0.556 | 0.417 | 0.973 |

Hybrid remains viable and is slightly ahead of the old action-heavy b75
reference. June 1 reported spend after this read: about `$3.50`; cumulative
experiment spend: about `$15.34`.

## S2 03:30 PDT Decision Point

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_action_heavy_dot_seed9205` | 25 | 0.777 | 0.468 | 0.293 | 0.761 | keep to b50/b75 |
| `s2_hybrid_wide_action_dot` | 100 | 0.814 | 0.575 | 0.387 | 0.962 | keep to b125 |

Fresh action-heavy seed 9205 is ahead of the original action-heavy b25 combined
score (`0.738`) and remains the exploitation/final-family run. Hybrid b100 is
close to but not above the original action-heavy b100 combined score (`0.965`);
it remains alive as the capacity bet until b125.

June 1 reported spend after this read: about `$3.94`; cumulative experiment
spend: about `$15.78`.

## S2 Control Long-Horizon Launch

Launched `modal_arch_s2_control_dot_long_seed9206` on T4 around
`2026-06-01 03:40 PDT` as a faster long-horizon control/final candidate.

| run | app | config | status |
| --- | --- | --- | --- |
| `modal_arch_s2_control_dot_long_seed9206` | `ap-Qz0tVMgiZGnlZmZRwwdR3n` | control dot, generated checkpoints only, eval every 50 | running |

Reason: the larger action-heavy/hybrid bets are still active, but the smaller
control-dot model may get substantially more training horizon before noon. This
uses no warm-start or external opponent checkpoints.

## S2 04:00 PDT Decision

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_action_heavy_dot_seed9205` | 50 | 0.791 | 0.518 | 0.336 | 0.854 | stopped |
| `s2_hybrid_wide_action_dot` | 125 | 0.829 | 0.559 | 0.404 | 0.963 | keep to b150 |

Fresh action-heavy seed 9205 was stopped because b50 was weaker than both the
old action-heavy b50 reference (`0.904`) and hybrid b50 (`0.919`). Hybrid is
flat but remains the only active capacity bet for one more read. Control-long
continues because it is much faster per batch.

June 1 reported spend after this read: about `$5.03`; cumulative experiment
spend: about `$16.87`.

## S2 04:15 PDT Final-Bet Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_control_dot_long_seed9206` | 50 | 0.809 | 0.503 | 0.371 | 0.875 | keep |
| `s2_hybrid_wide_action_dot` | 150 | 0.830 | 0.594 | 0.417 | 1.011 | keep |

Hybrid recovered at b150 and is now effectively tied with the old action-heavy
b150 reference. Keep hybrid as the capacity bet to at least b225. Control-long
is weaker at b50 but much faster per batch, so it remains the long-horizon
hedge.

Active apps: hybrid `ap-WfXucjIpBSwEeVqjESH6Gj` and control-long
`ap-Qz0tVMgiZGnlZmZRwwdR3n`.

June 1 reported spend after downloads: about `$5.39`; cumulative experiment
spend: about `$17.23`.

## S2 04:55 PDT Progress Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_hybrid_wide_action_dot_seed9203` | 175 | 0.841 | 0.592 | 0.424 | 1.017 | keep |
| `s2_control_dot_long_seed9206` | 100 | 0.810 | 0.544 | 0.376 | 0.921 | keep |

Hybrid remains the active capacity bet after a new local best at b175.
Control-long remains the long-horizon hedge: weaker so far, but substantially
faster per non-eval batch.

Observed non-eval timing split: hybrid b185 used about `21.4s` rollout and
`31.9s` update; control b119 used about `19.6s` rollout and `18.1s` update.

Active apps: hybrid `ap-WfXucjIpBSwEeVqjESH6Gj` and control-long
`ap-Qz0tVMgiZGnlZmZRwwdR3n`.

June 1 reported spend after this read: about `$6.09`; cumulative experiment
spend: about `$17.93`; remaining target budget: about `$32.07`.

## S2 05:17 PDT Progress Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_hybrid_wide_action_dot_seed9203` | 200 | 0.840 | 0.605 | 0.438 | 1.044 | keep |
| `s2_control_dot_long_seed9206` | 150 | 0.833 | 0.575 | 0.400 | 0.975 | keep |

Hybrid b200 is the new best Modal cold-start checkpoint so far for the active
capacity run. Control-long b150 also improved, so it remains worth running as a
cheap late-horizon hedge.

Eval-batch timing: hybrid b200 took `20.9s` rollout, `31.6s` update, `165.1s`
eval, `222.3s` total; control b150 took `20.4s` rollout, `17.8s` update,
`155.1s` eval, `198.7s` total.

June 1 reported spend after this read: about `$6.61`; cumulative experiment
spend: about `$18.45`; remaining target budget: about `$31.55`.

## S2 05:32 PDT Preemption Fix

Control-long was preempted after b162 and initially restarted from batch 1,
which is not a valid continuation for long-horizon analysis. I stopped that app,
patched `modal_big2_v2_train.py` to auto-resume when a run's own generated
checkpoint directory already has `batch_*.pt`, verified the file compiles, and
relaunched control with explicit `--resume`.

The relaunched control app is `ap-DVaHdoUNbdGGCP8btOYQgv`; it resumed at batch
151 from the b150 checkpoint. Ignore the short accidental post-preemption
batch-1 segment in the metrics when comparing run quality.

Billing after the stop/fix/relaunch read: about `$6.84` for June 1 and `$18.68`
cumulative.

## S2 05:39 PDT Hybrid b225 Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_hybrid_wide_action_dot_seed9203` | 200 | 0.840 | 0.605 | 0.438 | 1.044 | best hybrid so far |
| `s2_hybrid_wide_action_dot_seed9203` | 225 | 0.799 | 0.589 | 0.413 | 1.002 | keep to b250 |
| `s2_control_dot_long_seed9206` | 150 | 0.833 | 0.575 | 0.400 | 0.975 | running resumed |

Hybrid b225 was a regression, but not enough by itself to stop the capacity bet.
The plan is to continue to b250, after relaunching hybrid from its next
generated checkpoint so it gets the same preemption-safe behavior as control.

June 1 reported spend after this read: about `$7.17`; cumulative experiment
spend: about `$19.01`; remaining target budget: about `$30.99`.

## S2 05:52 PDT Hybrid Relaunch

Hybrid checkpoint b240 was committed, then the old hybrid app was stopped and
relaunched with explicit `--resume` using the patched preemption-safe wrapper.
The new hybrid app is `ap-sCqwu6d3oqRt0ylecrIuyj`, and it resumed at batch 241.

Active apps now:

| run | app | next eval |
| --- | --- | --- |
| `s2_hybrid_wide_action_dot_seed9203` | `ap-sCqwu6d3oqRt0ylecrIuyj` | b250 |
| `s2_control_dot_long_seed9206` | `ap-DVaHdoUNbdGGCP8btOYQgv` | b200 |

June 1 reported spend after this read: about `$7.38`; cumulative experiment
spend: about `$19.22`; remaining target budget: about `$30.78`.

## S2 06:13 PDT b250/b200 Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_hybrid_wide_action_dot_seed9203` | 200 | 0.840 | 0.605 | 0.438 | 1.044 | best hybrid |
| `s2_hybrid_wide_action_dot_seed9203` | 250 | 0.838 | 0.604 | 0.440 | 1.044 | keep only to b275 |
| `s2_control_dot_long_seed9206` | 200 | 0.831 | 0.605 | 0.436 | 1.041 | prioritize |

Hybrid b250 tied its b200 best; control b200 nearly matched it while running
faster. Current plan: continue hybrid to b275 as a final capacity check, but
favor the control long run unless hybrid breaks out.

June 1 reported spend after this read: about `$7.82`; cumulative experiment
spend: about `$19.66`; remaining target budget: about `$30.34`.

## S2 06:27 PDT Hybrid b275 Decision

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_hybrid_wide_action_dot_seed9203` | 275 | 0.822 | 0.609 | 0.444 | 1.053 | stopped |
| `s2_control_dot_long_seed9206` | 236 | - | - | - | - | active |

Hybrid improved slightly at b275 but did not break out enough to justify its
slower training speed. It was stopped after b275. The smaller control long run
is now the primary budget-adjusted bet and should be carried past b300 if the
b250 read is at least competitive.

## S3 06:30 PDT Action-Heavy Entropy Launch

Launched `modal_arch_s3_action_heavy_entropy_decay_seed9301` on T4 as a
cold-start generated-checkpoint-only run.

| setting | value |
| --- | --- |
| app | `ap-JFIrRA402qzBZIHM9nEjTz` |
| architecture | action-heavy dot (`action_emb_dim=256`, `action_feature_hidden=256`, `action_hidden=512`) |
| entropy | linear `0.04 -> 0.02` over `250` batches |
| eval/checkpoint cadence | every `25` batches |
| target | `450` batches |

This tests the best-performing architecture family with more early exploration,
not any opponent-identity feature. Continue it only if the b25/b50 curve is
competitive with prior action-heavy and control reads.

## S2/S3 06:40 PDT Control b250 Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_control_dot_long_seed9206` | 200 | 0.831 | 0.605 | 0.436 | 1.041 | best control |
| `s2_control_dot_long_seed9206` | 250 | 0.851 | 0.596 | 0.422 | 1.018 | continue to b300 |
| `s3_action_heavy_entropy_decay_seed9301` | 14 | - | - | - | - | active |

Control dipped at b250, so it is no longer the strongest final candidate unless
it recovers by b300. S3 action-heavy entropy is the primary model-change bet.
Billing: June 1 `$8.458321`, cumulative `$20.298321`, remaining target budget
`$29.701679`.

## S3 06:51 PDT Action-Heavy Entropy b25 Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s3_action_heavy_entropy_decay_seed9301` | 25 | 0.785 | 0.461 | 0.299 | 0.761 | continue to b50 |

S3 is slightly ahead of the comparable b25 action-heavy and hybrid references,
so the higher entropy schedule has not killed early learning. Continue to b50
before deciding whether to keep spending on it.

## S2/S3 07:03 PDT Control b300 Stop, S3 b50 Continue

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_control_dot_long_seed9206` | 300 | 0.834 | 0.597 | 0.437 | 1.034 | stopped |
| `s3_action_heavy_entropy_decay_seed9301` | 50 | 0.804 | 0.543 | 0.364 | 0.908 | continue to b75 |

Control reached the historical flattening zone without breaking out, so it was
stopped. S3 remains competitive with the original action-heavy early curve and
is now the only active model-change run. Billing: June 1 `$9.231090`,
cumulative `$21.071090`, remaining target budget `$28.928910`.

## S3/S4 07:17 PDT S3 Stop, Final T4 Bets Launch

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s3_action_heavy_entropy_decay_seed9301` | 75 | 0.829 | 0.544 | 0.376 | 0.920 | stopped |

S3 was stopped because b75 stayed too close to b50 and lagged the original
action-heavy curve. Two final cold-start T4 bets are active:

| run | app | config | target |
| --- | --- | --- | --- |
| `s4_action_heavy_cold_seed9302` | `ap-IfV0jxIzVXQM5fBRPrEgwu` | original action-heavy dot, constant entropy `0.02` | b300 |
| `s4_action_heavy_mild_entropy_seed9303` | `ap-WaZzTB4vTvBipg4VREbaZx` | action-heavy dot, entropy `0.03 -> 0.02` over 200 batches | b300 |

Billing before the final pair: June 1 `$9.547997`, cumulative `$21.387997`,
remaining target budget `$28.612003`.

## S4 07:31 PDT b25 Early Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s4_action_heavy_cold_seed9302` | 25 | 0.761 | 0.459 | 0.316 | 0.776 | active to b50 |
| `s4_action_heavy_mild_entropy_seed9303` | 25 | 0.782 | 0.467 | 0.292 | 0.759 | active to b50 |

Constant entropy is the better early S4 signal and is ahead of the older b25
action-heavy/hybrid references on greedy+smart. Mild entropy is close enough to
carry to b50 before deciding. Billing after the b25 read: June 1 `$10.179525`,
cumulative `$22.019525`, remaining target budget `$27.980475`.

## S4 08:18 PDT b50 Stop, Final Continuation Bets

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s4_action_heavy_cold_seed9302` | 50 | 0.782 | 0.499 | 0.333 | 0.832 | stopped |
| `s4_action_heavy_mild_entropy_seed9303` | 50 | 0.808 | 0.521 | 0.343 | 0.864 | stopped |

S4 b50 is behind the known good early curves, so the final budget moves to two
generated-only continuations: `s1_action_heavy_dot_seed9102` from its own b300
checkpoint to b550, and `s1_action_heavy_mlp_l4_seed9108` from its own b25
checkpoint to b300. Billing after stopping S4: June 1 `$10.793100`,
cumulative `$22.633100`, remaining target budget `$27.366900`.

Launched T4 apps: dot continuation `ap-KmW0wMxeaE6uhMURbSxjJA`; MLP
continuation `ap-NGgQ5J5CsYniwyNxZPpkqn`. The first dot app failed immediately
because the resume config omitted the historical action-heavy dimensions; it
was relaunched as `ap-xH3i5GqfxtI5PH9f7rCWY4` with matching dimensions.
The first MLP app OOMed on T4 at mini-batch `2048`; it was relaunched as
`ap-KjG1e8lVfHBJGBJusI6bch` with mini-batch `1024`.

## Final Continuations 08:47 PDT Dot b325 Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 325 | 0.833 | 0.621 | 0.444 | 1.065 | active |
| `s1_action_heavy_mlp_l4_seed9108` | 48 | - | - | - | - | active; b50 pending |

Dot b325 improves over b300 but does not beat the b225 high-water mark.
Continue dot to at least b350/b375. MLP is slower on T4 and remains gated on
its b50 eval. Billing: June 1 `$11.526749`, cumulative `$23.366749`, remaining
target budget `$26.633251`.

## MLP 09:01 PDT b50 Stop

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_mlp_l4_seed9108` | 50 | 0.803 | 0.503 | 0.352 | 0.855 | stopped |

The MLP head did not convert its strong b25 into a competitive b50 and is much
slower on T4, so it was stopped. Billing: June 1 `$11.740478`, cumulative
`$23.580478`, remaining target budget `$26.419522`.

## Back-In-Seat 09:10 PDT Status

Only active app: `ap-xH3i5GqfxtI5PH9f7rCWY4`
(`s1_action_heavy_dot_seed9102` continuation), currently past b345 with b350
pending. Billing: June 1 `$11.745950`, cumulative `$23.585950`, remaining
target budget `$26.414050`.

Current best Modal/generated-only checkpoint remains b225 of
`s1_action_heavy_dot_seed9102`: random `0.842`, greedy `0.646`, smart `0.460`,
greedy+smart `1.106`.

Decision update: continue the dot run toward b550 despite the apparent plateau.
The original local best reached greedy+smart `1.179` around b550, so stopping
at b350/b375 would risk missing the same late-zone improvement pattern.

## Dot Continuation 09:19 PDT b350 Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 350 | 0.845 | 0.618 | 0.443 | 1.061 | active |

b350 is still below the b225 Modal high-water mark (`1.106`) and close to
b325 (`1.065`). Continue toward the late-zone comparison because the original
local best reached `1.179` around b550. Billing: June 1 `$11.833403`,
cumulative `$23.673403`, remaining target budget `$26.326597`.

## Dot Continuation 10:04 PDT b375 Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 375 | 0.842 | 0.631 | 0.438 | 1.069 | active |

b375 recovers slightly versus b350 but remains below the generated-only b225
high-water mark (`1.106`) and below the original local b550 reference
(`1.179`). Continue the run toward b550; the old result makes b400-b550 the
real test window. Latest billing read before b375: June 1 `$11.972762`,
cumulative `$23.812762`, remaining target budget `$26.187238`.

## Dot Continuation 10:28 PDT b400 Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 400 | 0.830 | 0.623 | 0.446 | 1.069 | active |

b400 is flat with b375 and still below the generated-only b225 high-water mark
(`1.106`). Continue anyway: the original local best reached `1.179` around
b550, so b425-b550 remains the useful comparison window. Billing: June 1
`$12.366619`, cumulative `$24.206619`, remaining target budget `$25.793381`.

## Dot Continuation 10:54 PDT b425 Breakout

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 425 | 0.842 | 0.644 | 0.478 | 1.122 | active |

b425 is the first late-zone breakout: it beats the Modal/generated-only b225
high-water mark (`1.106`) and confirms that stopping at b350/b400 would have
been premature. It still trails the original local b550 reference (`1.179`), so
continue toward b450/b475/b500/b550. Billing: June 1 `$12.629061`, cumulative
`$24.469061`, remaining target budget `$25.530939`.

## Dot Continuation 11:18 PDT b450 Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 450 | 0.855 | 0.643 | 0.460 | 1.104 | active |

b450 dips from the b425 breakout, so b425 remains the current best checkpoint.
The dip is not decisive because eval noise is visible and random improved to
the best value seen in this run. Continue toward b475/b500. Billing: June 1
`$12.891188`, cumulative `$24.731188`, remaining target budget `$25.268812`.

## Dot Continuation 11:45 PDT b475 Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 475 | 0.859 | 0.652 | 0.442 | 1.094 | active |

b475 improves random and greedy but loses smart, so b425 remains the best
combined checkpoint. Continue through b500 because that eval should land only
slightly after noon and the budget still has room. Billing: June 1
`$13.206677`, cumulative `$25.046677`, remaining target budget `$24.953323`.

## Dot Continuation 12:12 PDT b500 New Best

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 500 | 0.870 | 0.667 | 0.471 | 1.138 | active |

b500 is the current best combined checkpoint, beating b425 and confirming the
late-zone improvement. It still trails the original local b550 reference
(`1.179`), so continue to b550 for the direct comparison. Billing: June 1
`$13.501968`, cumulative `$25.341968`, remaining target budget `$24.658032`.

## Dot Continuation 12:39 PDT b525 Read

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 525 | 0.845 | 0.661 | 0.466 | 1.126 | active |

b525 dips from b500 but remains above b425. b500 is still the best checkpoint.
Continue to b550 for the direct comparison with the original local b550
reference, then stop unless b550 creates a clear reason to extend. Billing:
June 1 `$13.797007`, cumulative `$25.637007`, remaining target budget
`$24.362993`.

## Final Result 13:06 PDT

Modal app `ap-xH3i5GqfxtI5PH9f7rCWY4` completed normally at b550.

| run | best batch | params | random | greedy | smart | greedy+smart | local checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 500 | 7,458,305 | 0.870 | 0.667 | 0.471 | 1.138 | `runs/big2_v2/modal_arch_s1_action_heavy_dot_seed9102_checkpoints/batch_000500.pt` |

b550 finished at random `0.842`, greedy `0.637`, smart `0.461`,
greedy+smart `1.098`, so b500 remains the best checkpoint. Final billing read:
June 1 `$14.061650`, cumulative `$25.901650`, remaining target budget
`$24.098350`.

## Tracking Commands

Billing:

```bash
uvx modal billing report --for today --resolution h --tz local
uvx modal billing report --for today --resolution h --tz local --json
```

List remote metrics/checkpoints:

```bash
uvx modal volume ls big2-v2-training /big2_v2
```

Download one metrics file:

```bash
uvx modal volume get \
  big2-v2-training \
  /big2_v2/RUN_NAME_metrics.jsonl \
  runs/big2_v2/RUN_NAME_metrics.jsonl
```

Summarize downloaded eval rows:

```bash
uv run python - <<'PY'
import json
from pathlib import Path

for path in sorted(Path("runs/big2_v2").glob("modal_arch_*_metrics.jsonl")):
    config = None
    best = None
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("event") == "config":
            config = row
        evals = row.get("eval")
        if not evals:
            continue
        random_wr = evals["random"]["aggregate"]["win_rate"]
        greedy_wr = evals["greedy"]["aggregate"]["win_rate"]
        smart_wr = evals["smart"]["aggregate"]["win_rate"]
        combined = greedy_wr + smart_wr
        item = (combined, row["batch"], random_wr, greedy_wr, smart_wr)
        if best is None or item > best:
            best = item
    if best is None:
        continue
    combined, batch, random_wr, greedy_wr, smart_wr = best
    params = config.get("model", {}).get("trainable_params") if config else None
    print(path.name, "params", params, "best_batch", batch, "random", random_wr, "greedy", greedy_wr, "smart", smart_wr, "g+s", combined)
PY
```
