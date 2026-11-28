# Modal Autoresearch Live Log

## 2026-05-31 Setup

Goal: test whether larger Big2 v2 policies or different action-scoring heads
can improve win rate against random, greedy, and smart opponents while keeping
self-play central.

Starting budget evidence:

- Earlier Modal probes today cost about `$0.1314`.
- Hard experiment budget is `$50`.
- Operational stop point is `$45`.

Default training recipe:

- Cold start, no local checkpoint upload.
- `gpu="T4"`.
- `512` envs, `128` rollout steps, `256` max candidates.
- PPO epochs `2`, minibatch `2048`, LR `3e-4`, entropy `0.02`.
- Candidate-set context and dynamic action features on.
- Win-loss terminal reward.
- Table-profile assignment with weights:
  - learner/self-play `0.55`
  - greedy `0.20`
  - smart `0.20`
  - current-run checkpoint league `0.05`

Architecture hypotheses to test first:

1. More action capacity helps response-state precision.
2. Residual MLP scoring can learn corrections beyond the dot-product scorer.
3. Lead-vs-response routed dot heads help because diagnostics show response
   states are the weak bucket.

Promotion rule:

- Stage 0 probes must be stable, non-OOM, non-NaN, and not extremely slower.
- Stage 1 candidates must show credible greedy+smart trajectory versus the
  reference curve before spending on long runs.

## Stage 0 Probe Results

Completed four 3-batch T4 probes with eval/checkpoint disabled.

| run | params | avg batch sec | avg rollout sec | avg update sec | decision |
| --- | ---: | ---: | ---: | ---: | --- |
| `modal_arch_probe_control_dot_512_seed9001` | 3,865,089 | 39.67 | 17.53 | 22.09 | promote as control |
| `modal_arch_probe_action_heavy_dot_seed9002` | 7,458,305 | 52.57 | 18.25 | 34.27 | promote |
| `modal_arch_probe_wide_residual_mlp_seed9003` | 7,347,458 | 68.89 | 19.79 | 49.05 | defer; too slow for first tranche |
| `modal_arch_probe_lead_response_seed9004` | 7,494,145 | 46.37 | 17.66 | 28.67 | promote |

Billing after Stage 0: about `$0.26` total reported for today.

Stage 1 launches:

- `modal_arch_s1_control_dot_512_seed9101`
- `modal_arch_s1_action_heavy_dot_seed9102`
- `modal_arch_s1_lead_response_seed9104`

## Stage 1 Batch 25 Read

| run | random | greedy | smart | greedy+smart | read |
| --- | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_control_dot_512_seed9101` | 0.774 | 0.421 | 0.260 | 0.681 | control |
| `modal_arch_s1_action_heavy_dot_seed9102` | 0.788 | 0.449 | 0.289 | 0.738 | early leader |
| `modal_arch_s1_lead_response_seed9104` | 0.733 | 0.419 | 0.269 | 0.688 | close to control |

Interpretation: batch 25 is too early to promote to a long run, but the
action-heavy dot model is clearly ahead of both the baseline control and the
lead/response routed head at the same checkpoint.

Billing after this read: about `$1.12` reported spend today.

## Stage 1 Batch 50 Read

| run | random | greedy | smart | greedy+smart | read |
| --- | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_control_dot_512_seed9101` | 0.803 | 0.519 | 0.304 | 0.822 | improving but behind |
| `modal_arch_s1_action_heavy_dot_seed9102` | 0.828 | 0.541 | 0.363 | 0.904 | still clear leader |
| `modal_arch_s1_lead_response_seed9104` | 0.794 | 0.539 | 0.347 | 0.886 | second, close on greedy |

Interpretation: action-heavy is the strongest early architecture. Lead/response
is competitive with action-heavy on greedy but behind on smart. Control is
meaningfully behind both wider variants.

Billing after this read: about `$1.87` reported spend today. Let all three run
to batch 100 because the cost remains far below budget.

## Stage 1 Batch 100 Read

| run | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_control_dot_512_seed9101` | 0.828 | 0.558 | 0.390 | 0.947 | stop as control |
| `modal_arch_s1_action_heavy_dot_seed9102` | 0.827 | 0.546 | 0.419 | 0.965 | promote as smart-oriented second |
| `modal_arch_s1_lead_response_seed9104` | 0.830 | 0.603 | 0.404 | 1.007 | promote as combined leader |

Interpretation: lead/response routed dot head is the best combined model by
batch 100. Action-heavy has the best smart score, so it remains worth a longer
run. Control is behind both model changes and should not receive more budget.

Billing after Stage 1 completion: about `$2.97` reported spend today.

## Stage 2 Launch Note

Tried adding a Modal `.spawn()` background local entrypoint for continuations,
but ephemeral app logs only showed the local entrypoint ending and no remote
training logs. Do not use that path for this research loop yet. Continue with
attached Modal CLI runs in parallel and sleep between checks.

## Stage 2 Batch 150 Read

Stage 2 resumed action-heavy and lead/response from batch 100 to batch 150 with
`--eval-games 512`.

| run | best batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_action_heavy_dot_seed9102` | 150 | 0.841 | 0.592 | 0.419 | 1.011 | continue |
| `modal_arch_s1_lead_response_seed9104` | 100 | 0.830 | 0.603 | 0.404 | 1.007 | stop/deprioritize |

Interpretation: action-heavy dot is the best current model-change run and is
still improving on combined score. Lead/response peaked at 100 and then
regressed, though it matched action-heavy on smart at 150.

Billing after this read: about `$3.99` reported spend today.

## Stage 3 Batch 175 Read

Stage 3 continues only `modal_arch_s1_action_heavy_dot_seed9102` toward batch
300.

| batch | random | greedy | smart | greedy+smart | read |
| ---: | ---: | ---: | ---: | ---: | --- |
| 150 | 0.841 | 0.592 | 0.419 | 1.011 | previous best |
| 175 | 0.848 | 0.591 | 0.442 | 1.033 | improving, mostly smart lift |

Interpretation: still below the historical best checkpoint, but the run is
healthy and the combined score is still climbing. Continue to at least batch
225 unless the next reads regress hard.

Billing after this read: about `$4.27` reported spend today.

## Stage 3 Batch 200 Read

`modal_arch_s1_action_heavy_dot_seed9102` reached batch 200 and was stopped
there to avoid spending further on a flat segment.

| batch | random | greedy | smart | greedy+smart | read |
| ---: | ---: | ---: | ---: | ---: | --- |
| 175 | 0.848 | 0.591 | 0.442 | 1.033 | previous best |
| 200 | 0.838 | 0.594 | 0.436 | 1.029 | flat/slightly down |

Decision: do not continue this exact run until better architecture options are
tested.

## Legal Architecture Follow-Ups

Rejected opponent-identity conditioning and hand-engineered public-pressure
candidate features. Those are not aligned with a single GTO-ish policy target.
Keep experiments limited to legal game state already present in the observation
and model-capacity/scoring changes that do not reveal opponent controller type
or hidden cards.

Additional probes:

| run | gpu | params | avg batch sec | result |
| --- | --- | ---: | ---: | --- |
| `modal_arch_probe_wide_dot_seed9007` | T4 | 6,903,553 | 45.75 | efficient state-width control |
| `modal_arch_probe_action_plus_dot_mb1024_seed9006` | T4 | 9,476,097 | 67.55 | viable but slow |
| `modal_arch_probe_very_action_heavy_dot_seed9005` | T4 | 11,641,345 | n/a | OOM at minibatch 2048 |
| `modal_arch_probe_very_action_heavy_dot_mb512_seed9005` | T4 | 11,641,345 | 75.96 | fits only with smaller minibatch; too slow |
| `modal_arch_probe_very_action_heavy_dot_l4_seed9008` | L4 | 11,641,345 | 53.25 | fits at minibatch 2048; promote |

Wide-dot Stage 1 note:

- `modal_arch_s1_wide_dot_seed9105` on T4 reached batch 25:
  - random `0.773`, greedy `0.452`, smart `0.296`, greedy+smart `0.749`
- It was slightly ahead of action-heavy at batch 25 and faster per batch, but
  repeated Modal preemptions between batch 25 and 50 caused wasted compute
  because checkpoints were every 25 batches.
- Operational fix after review: keep eval/checkpoint every 25 for now. Batch-5
  checkpoints reduce preemption loss, but the extra checkpointing is wasteful
  relative to the current exploration budget unless preemptions become the
  dominant failure mode again.

Billing after these probes and interrupted wide-dot work: about `$5.71`
reported spend today.

Next promoted run: very-action-heavy dot on L4, with checkpoints and evals
every 25 batches.

## L4 Very-Action-Heavy Batch 50 Read

`modal_arch_s1_very_action_heavy_dot_l4_seed9106` ran cold-start on an L4 with
the 11.64M-param very-action-heavy dot architecture:

`--obs-hidden 512 --action-emb-dim 384 --action-feature-hidden 384 --action-hidden 768 --logit-head dot`

| batch | random | greedy | smart | greedy+smart | timing |
| ---: | ---: | ---: | ---: | ---: | --- |
| 25 | 0.788 | 0.469 | 0.318 | 0.787 | eval/checkpoint batch took 177.0s |
| 50 | 0.824 | 0.558 | 0.370 | 0.928 | eval/checkpoint batch took 174.9s |

The non-eval batches after checkpoint 50 are about `50s`; the clean batch-50
timing split is `14.51s` rollout and `35.89s` PPO update, with `121.57s` eval
and `0.35s` checkpoint. The remote app continued after the local client was
killed because the Modal command used detached mode, then was explicitly
stopped at batch 57.

Decision: do not continue this exact L4 run yet. Its batch-50 combined score is
strong, but it is still behind the cheaper action-heavy T4 trajectory at later
checkpoints. Use L4 when probing larger action-side capacity that cannot fit on
T4, not as the default for every run.

Important operational correction: avoid `modal run -d` for these supervised
experiments unless the app id is tracked and stopped explicitly. Detached apps
kept running after local clients were killed, which caused unnecessary spend.
All active detached `big2-v2` apps were stopped after this read. Final metric
downloads showed extra non-planned work before cleanup:

- `modal_arch_s1_action_heavy_dot_seed9102` advanced from batch 200 to 216, with
  no new eval after batch 200.
- `modal_arch_s1_wide_dot_seed9105` advanced to batch 75; eval rows now show
  batch 50 at `0.831/0.538/0.348` and batch 75 at `0.819/0.554/0.381`
  random/greedy/smart.

Billing after this cleanup: about `$9.47` reported spend today.

## Long-Horizon Capacity Pivot

Key hypothesis update: the old runs usually flatten around batch `300`, so
batch-25 and batch-50 reads are only sanity screens. The model-change search
now needs cheap early rejection plus longer continuations for viable
capacity-increasing candidates.

Operational pivot: favor parallel T4 runs for long-horizon hypotheses and
reserve L4 for candidates that genuinely do not fit T4. Keep runs attached
instead of detached unless the app id is tracked and stopped explicitly.

Current app/run state:

| run | app id | gpu | status | note |
| --- | --- | --- | --- | --- |
| `modal_arch_s1_action_heavy_mlp_seed9107` | `ap-tl9zWSoJllLdM8vA2l8Ete` | T4 | stopped | OOM before first batch at minibatch 2048 |
| `modal_arch_s1_action_heavy_mlp_l4_seed9108` | `ap-A7P45N5H7OC09YsOJ59XLW` | L4 | running attached | capped at 25 for first sanity eval |
| `modal_arch_s1_wide_dot_seed9105` | `ap-SH8OqiHovC6DQwAGWBIjQ9` | T4 | running attached | resumed from checkpoint, target 300 |
| `modal_arch_s1_wide_residual_mlp_seed9109` | `ap-713xKe90kjknEAiSKXTcqZ` | T4 | stopped | OOM after batch 2 at minibatch 2048 |

Snapshot after downloading metrics:

| run | params | last batch | evals | recent timing |
| --- | ---: | ---: | --- | --- |
| `modal_arch_s1_action_heavy_mlp_l4_seed9108` | 8,246,786 | 19 | none yet | `53.84s` batch, `15.19s` rollout, `38.62s` update |
| `modal_arch_s1_wide_dot_seed9105` | 6,903,553 | 118 | batch 75: random `0.819`, greedy `0.554`, smart `0.381`, greedy+smart `0.935` | `45.94s` batch, `20.97s` rollout, `24.92s` update |
| `modal_arch_s1_wide_residual_mlp_seed9109` | 7,347,458 | 2 | none | `67.02s` batch, `19.85s` rollout, `47.13s` update before OOM |

Interpretation:

- Wide-dot is the best active T4 long-horizon candidate because it is cheap
  enough to run toward the old plateau region.
- Action-heavy MLP is a legal nonlinear state-action scorer but is memory-bound
  on T4; the L4 batch-25 read will decide whether it is worth more budget.
- Residual-MLP at this width is not viable on T4 with minibatch 2048. A smaller
  minibatch would likely run slower and should not be prioritized over T4
  long-horizon dot variants unless the dot candidates flatten again.

Billing at this snapshot: about `$9.94` reported spend today.

## MLP Sanity Eval And Wide-Dot Relaunch

`modal_arch_s1_action_heavy_mlp_l4_seed9108` completed its capped L4 sanity run
at batch 25.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_action_heavy_mlp_l4_seed9108` | 25 | 0.800 | 0.492 | 0.317 | 0.809 | do not promote yet |

Read: the MLP scorer is legal and fits L4, but its batch-25 score does not
justify spending L4 budget on a long run while cheaper T4 candidates are still
unanswered near the plateau region.

Wide-dot T4 was preempted before reaching batch 125. Because the last checkpoint
was batch 100, the run lost roughly 24 batches of work and restarted from batch
100. The restarted metrics file currently only has rows through batch 104 after
the forced download, though the streamed logs had shown progress through batch
124 before preemption.

Operational adjustment: stopped the old app `ap-SH8OqiHovC6DQwAGWBIjQ9` and
relaunched `modal_arch_s1_wide_dot_seed9105` attached as
`ap-Z3kPHFZEqUVMVsH1zhjb9T` with checkpoint interval `10` and eval interval
`25`. This is a compromise between the rejected batch-5 cadence and losing a
full 25-batch segment to Modal preemption.

Billing after stopping/relaunching: about `$10.18` reported spend today.

## Wide-Dot Batch 125 Read

`modal_arch_s1_wide_dot_seed9105` reached batch 125 after the checkpoint-10
relaunch.

| batch | random | greedy | smart | greedy+smart | note |
| ---: | ---: | ---: | ---: | ---: | --- |
| 75 | 0.819 | 0.554 | 0.381 | 0.935 | previous best for this run |
| 125 | 0.830 | 0.590 | 0.408 | 0.998 | improving again |

Batch 125 timing: `229.0s` total, including `179.8s` eval. Recent 10-batch
average including the eval batch is `67.88s`; ordinary non-eval batches are
still roughly `49-51s`. Checkpoints at 110 and 120 took about `0.3s`, so
checkpoint interval 10 is not a material time cost.

Decision: keep the wide-dot T4 run going to at least batch 175, and preferably
toward 250-300 if the curve remains positive. This candidate is now close to
the action-heavy batch-150/200 trajectory while running cheaper than the L4
capacity probes.

Billing after this read: about `$10.46` reported spend today.

## Wide-Dot Batch 150 Read

`modal_arch_s1_wide_dot_seed9105` continued to batch 150 on T4.

| batch | random | greedy | smart | greedy+smart | read |
| ---: | ---: | ---: | ---: | ---: | --- |
| 125 | 0.830 | 0.590 | 0.408 | 0.998 | best so far |
| 150 | 0.812 | 0.584 | 0.385 | 0.969 | down from 125, still competitive |

Batch 150 timing: `230.4s` total, including `178.1s` eval and `0.27s`
checkpoint. This is a dip, but not enough to stop because the central question
is whether larger/wider capacity avoids the old flattening after roughly batch
300. Continue to at least batch 175 unless there is another hard regression or
Modal preemption causes excessive waste.

Billing after this read: about `$10.74` reported spend today.

## Wide-Dot Batch 175 Read

`modal_arch_s1_wide_dot_seed9105` reached batch 175.

| batch | random | greedy | smart | greedy+smart | read |
| ---: | ---: | ---: | ---: | ---: | --- |
| 125 | 0.830 | 0.590 | 0.408 | 0.998 | best so far |
| 150 | 0.812 | 0.584 | 0.385 | 0.969 | dip |
| 175 | 0.815 | 0.575 | 0.416 | 0.991 | recovered on smart |

Batch 175 timing: `224.8s` total, including `175.6s` eval. This run is not
beating the historical best, but it remains close to the earlier action-heavy
trajectory while being cheap enough to continue. The plateau question is still
unanswered because the run has not reached the old flattening region.

Decision: continue to batch 200, then reassess against the previous
action-heavy batch-200 score (`0.838/0.594/0.436`, greedy+smart `1.029`).

Billing after this read: about `$10.98` reported spend today.

## Wide-Dot Batch 200 Read

`modal_arch_s1_wide_dot_seed9105` reached batch 200.

| batch | random | greedy | smart | greedy+smart | read |
| ---: | ---: | ---: | ---: | ---: | --- |
| 125 | 0.830 | 0.590 | 0.408 | 0.998 | best early combined |
| 150 | 0.812 | 0.584 | 0.385 | 0.969 | dip |
| 175 | 0.815 | 0.575 | 0.416 | 0.991 | smart recovered |
| 200 | 0.823 | 0.585 | 0.416 | 1.001 | modest combined recovery |

Comparison point: the previous action-heavy dot run at batch 200 was
`0.838/0.594/0.436`, greedy+smart `1.029`. Wide-dot is behind that curve, but
not enough to kill the run given the broader plateau hypothesis and remaining
budget.

Batch 200 timing: `227.7s` total, including `22.6s` rollout, `26.9s` update,
`173.6s` eval, and `0.35s` checkpoint. The checkpoint interval-10 change is not
the runtime problem; eval remains the dominant cost on eval batches.

Decision: continue to at least batch 225/250. The key question is whether the
wider model can keep improving closer to the old batch-300 flattening region,
not whether it wins a noisy mid-run eval by batch 200.

Billing after this read: about `$11.23` reported spend today.

## Overnight Mandate

User signed off at local `2026-05-31 23:28 PDT` with a hard target of a good
model by `2026-06-01 12:00 PDT`, permission to run through the night inside the
rough `$50` Modal budget, and permission to go slightly over only to finish a
run. Operational plan:

- keep the current wide-dot T4 run moving toward batch 300 to test the old
  batch-300 flattening concern;
- launch one parallel T4 architecture bet if it is legal and cheap enough;
- around `04:00-05:00 PDT`, choose the best observed bet(s) and start final
  longer training run(s);
- keep this log compressed but current at eval and billing checkpoints.

Parallel bet selected: `lead_response_dot`. This is not opponent conditioning:
it uses only public game-state information already present in the observation,
specifically whether the learner is free-leading or responding to a live trick.
It gives the model separate state-to-action projections for lead and response
positions while preserving the same legal candidate set interface.

Launched attached T4 run:

```bash
uvx modal run modal_big2_v2_train.py --gpu t4 \
  --run-name modal_arch_s1_lead_response_dot_seed9110 \
  --batches 300 --seed 9110 --resume \
  --extra-args "--logit-head lead-response-dot --checkpoint-interval 10 --eval-interval 25 --eval-games 512 --logging-mode medium"
```

Initial config: `4,127,745` trainable params, default `512/128/128/256`
hidden widths, legal `lead_response_dot` logit head. Batch 1 timing was
`38.2s` (`17.9s` rollout, `20.3s` update), faster than the wide-dot run's
roughly `48-51s` ordinary batches.

## Wide-Dot Batch 225 Read

| batch | random | greedy | smart | greedy+smart | read |
| ---: | ---: | ---: | ---: | ---: | --- |
| 175 | 0.815 | 0.575 | 0.416 | 0.991 | smart recovered |
| 200 | 0.823 | 0.585 | 0.416 | 1.001 | modest recovery |
| 225 | 0.830 | 0.589 | 0.416 | 1.005 | still inching up |

Wide-dot remains behind the previous action-heavy dot batch-200 score
(`0.838/0.594/0.436`, greedy+smart `1.029`), but it is not flat yet. Continue
to batch 250 while the parallel lead/response run gets its first eval.

Batch 225 timing: `224.0s` total, including `175.0s` eval. Billing after this
read with both T4 apps active: about `$11.60`.

## Lead/Response Dot Batch 25 Read

`modal_arch_s1_lead_response_dot_seed9110` first eval:

| batch | random | greedy | smart | greedy+smart | decision |
| ---: | ---: | ---: | ---: | ---: | --- |
| 25 | 0.772 | 0.401 | 0.280 | 0.681 | stop |

This run is much faster (`~36-38s` ordinary batches) but badly behind every
viable dot trajectory. The split lead/response projection appears to make the
policy overconfident early without improving play. Stopped app
`ap-LPQYkpcXiVDfjuyxLhQ027`.

Current best Modal architecture evidence remains
`modal_arch_s1_action_heavy_dot_seed9102`: best observed greedy+smart `1.033`
at batch 175, last batch 200 greedy+smart `1.029`.

Billing after stopping lead/response and downloading metrics: about `$11.84`.

## Action-Heavy Dot Resume

Because the stopped lead/response bet was clearly noncompetitive and the
wide-dot run remains behind the existing best curve, resumed the best known
Modal candidate from its remote checkpoint:

```bash
uvx modal run modal_big2_v2_train.py --gpu t4 \
  --run-name modal_arch_s1_action_heavy_dot_seed9102 \
  --batches 650 --seed 9102 --resume \
  --extra-args "--action-emb-dim 256 --action-feature-hidden 256 --action-hidden 512 --checkpoint-interval 10 --eval-interval 25 --eval-games 512 --logging-mode medium"
```

This run has `7,458,305` trainable params. Prior evidence before resume:
batch 175 `0.848/0.591/0.442`, greedy+smart `1.033`; batch 200
`0.838/0.594/0.436`, greedy+smart `1.029`. The point of resuming it now is to
answer the plateau question past batch 300 with the strongest observed family,
not to wait until 04:00 with idle budget.

## Wide-Dot Batch 250 Read

`modal_arch_s1_wide_dot_seed9105` made the first clear improvement over the
prior best Modal curve.

| batch | random | greedy | smart | greedy+smart | read |
| ---: | ---: | ---: | ---: | ---: | --- |
| 200 | 0.823 | 0.585 | 0.416 | 1.001 | behind action-heavy |
| 225 | 0.830 | 0.589 | 0.416 | 1.005 | inching up |
| 250 | 0.834 | 0.612 | 0.438 | 1.050 | new Modal best |

This beats the prior action-heavy best observed combined score (`1.033` at
batch 175) and is now the leading architecture. Continue wide-dot toward batch
300, and let the resumed action-heavy run reach its next eval as a control.

Batch 250 timing: `232.1s` total, including `177.7s` eval and `0.29s`
checkpoint. Modal billing crossed local midnight; June 1 `today` reports only
`$0.03`, but carried-forward experiment spend before midnight was about
`$11.84`, so cumulative spend is about `$11.87` plus active runtime.

## Action-Heavy Dot Batch 225 Read

The resumed action-heavy run overtook wide-dot decisively at its first resumed
eval.

| run | batch | random | greedy | smart | greedy+smart | read |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_wide_dot_seed9105` | 250 | 0.834 | 0.612 | 0.438 | 1.050 | strong improvement |
| `modal_arch_s1_action_heavy_dot_seed9102` | 225 | 0.842 | 0.646 | 0.460 | 1.106 | new best |

Action-heavy is now the leading final-family run. Keep it running toward and
past batch 300. Keep wide-dot alive until at least batch 275/300 because it had
just improved and is cheaper/faster, but prioritize action-heavy for final
checkpoint selection unless wide-dot catches up again.

Batch 225 action-heavy timing: `244.7s` total, including `187.1s` eval.
June 1 billing after this read: about `$0.52`; cumulative experiment spend is
about `$12.35` before ongoing active runtime.

## Wide-Dot Batch 275 Read

| batch | random | greedy | smart | greedy+smart | read |
| ---: | ---: | ---: | ---: | ---: | --- |
| 250 | 0.834 | 0.612 | 0.438 | 1.050 | new wide-dot best |
| 275 | 0.814 | 0.605 | 0.460 | 1.065 | smart up, random/greedy down |

Wide-dot is still improving on greedy+smart but trails action-heavy batch 225
(`1.106`). Continue to its planned batch 300 because it is not flat and still
answers the longer-horizon capacity question, but action-heavy remains the
primary final-family candidate.

June 1 billing after this read: about `$0.65`; cumulative experiment spend is
about `$12.49` before active runtime after the report.

## Action-Heavy Batch 250 + Wide-Dot Completion

Action-heavy batch 250 regressed from its batch-225 peak:

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `modal_arch_s1_action_heavy_dot_seed9102` | 225 | 0.842 | 0.646 | 0.460 | 1.106 | current best checkpoint |
| `modal_arch_s1_action_heavy_dot_seed9102` | 250 | 0.835 | 0.607 | 0.434 | 1.041 | noisy dip |
| `modal_arch_s1_wide_dot_seed9105` | 275 | 0.814 | 0.605 | 0.460 | 1.065 | wide-dot best |
| `modal_arch_s1_wide_dot_seed9105` | 300 | 0.838 | 0.604 | 0.461 | 1.064 | completed |

Decision: do not extend wide-dot now. It improved beyond the old action-heavy
batch-200 score, but it flattened around `1.064-1.065` and did not approach the
action-heavy batch-225 result. Keep the action-heavy run alive to batch 275/300
because batch 225 may be noisy but is the best checkpoint so far.

Active apps after this read: only `ap-hGApXZ9NDTvCmRlDq4LzFe`
(`modal_arch_s1_action_heavy_dot_seed9102`). June 1 billing: about `$1.11`;
cumulative experiment spend about `$12.95`.

## Action-Heavy Batch 275 Read

Action-heavy partially recovered from batch 250 but did not reproduce its
batch-225 peak.

| batch | random | greedy | smart | greedy+smart | read |
| ---: | ---: | ---: | ---: | ---: | --- |
| 225 | 0.842 | 0.646 | 0.460 | 1.106 | current best checkpoint |
| 250 | 0.835 | 0.607 | 0.434 | 1.041 | noisy dip |
| 275 | 0.841 | 0.609 | 0.436 | 1.045 | slight recovery, still below peak |

Decision: keep action-heavy running to batch 300. If batch 300 also stays near
`1.04-1.05`, treat batch 225 as likely the best checkpoint from this resumed
run and consider spending the next budget block on either a fresh action-heavy
seed or a variant that changes optimization/model capacity without adding
illegal opponent identity features.

June 1 billing after this read: about `$1.41`; cumulative experiment spend is
about `$13.25` before active runtime after the report.

## Action-Heavy Batch 300 Stop Decision

`modal_arch_s1_action_heavy_dot_seed9102` reached batch 300 and did not recover
the batch-225 peak.

| batch | random | greedy | smart | greedy+smart | read |
| ---: | ---: | ---: | ---: | ---: | --- |
| 225 | 0.842 | 0.646 | 0.460 | 1.106 | current best checkpoint |
| 250 | 0.835 | 0.607 | 0.434 | 1.041 | noisy dip |
| 275 | 0.841 | 0.609 | 0.436 | 1.045 | slight recovery |
| 300 | 0.863 | 0.589 | 0.464 | 1.053 | random/smart up, greedy down |

Decision: stopped app `ap-hGApXZ9NDTvCmRlDq4LzFe` after batch 303 to avoid
spending toward batch 650 on a curve that still looks flat around `1.04-1.05`.
Batch 225 remains the best checkpoint overall, but it now looks like a spike
rather than sustained learning.

Next experiments should be cold-start T4 runs, with checkpoints in the opponent
mix, that change legal model capacity rather than opponent identity features:

- `s2_residual_mlp_action_heavy`: same action-heavy trunk, residual MLP logit
  head. Hypothesis: dot product scoring is too restrictive after the easy
  policy gains.
- `s2_hybrid_wide_action_dot`: wider state trunk plus action-heavy action
  tower. Hypothesis: action-heavy helped more than wide state alone, but the
  state encoder may still bottleneck long-horizon card context.

June 1 billing after stop/download: about `$1.70`; cumulative experiment spend
is about `$13.54`. All Modal apps were stopped before launching the next bets.

## S2 Parallel T4 Launches

Launched two cold-start T4 bets at about `2026-06-01 01:48 PDT`, both with
checkpoint opponents enabled (`checkpoint_interval=10`,
`checkpoint_opponent_weight=0.05`) and no opponent identity inputs.

| run | app | params | key change | status |
| --- | --- | ---: | --- | --- |
| `modal_arch_s2_hybrid_wide_action_dot_seed9203` | `ap-WfXucjIpBSwEeVqjESH6Gj` | 8,872,193 | `obs_hidden=768`, action-heavy tower, dot head | running |
| `modal_arch_s2_residual_mlp_action_heavy_seed9201` | `ap-duhLqKWKQI2s6tLOUtgGS2` | 8,246,786 | action-heavy trunk, residual MLP scorer | OOM on first backward |
| `modal_arch_s2_residual_mlp_action_heavy_mb1024_seed9201` | `ap-sAOgbw8pl2Yrns8BsnAbNf` | 7,852,546 | same residual MLP scorer, `mini_batch_size=1024`, `logit_hidden=256` | running |

The first residual run exceeded T4 memory: PyTorch reported `13.31 GiB` in use
and failed a `3.00 GiB` allocation during backward. Relaunched the same
architecture with a smaller minibatch rather than dropping the scorer
hypothesis. Early timing: hybrid wide/action dot is about `53-54s` per batch;
residual MLP is about `72-74s` per batch because the smaller minibatch doubles
the number of PPO update chunks.

## S2 Batch 25 Read

| run | random | greedy | smart | greedy+smart | read |
| --- | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot` b25 baseline | 0.788 | 0.449 | 0.289 | 0.738 | old reference |
| `s2_hybrid_wide_action_dot` | 0.762 | 0.460 | 0.292 | 0.752 | slightly ahead of old b25 |
| `s2_residual_mlp_action_heavy_mb1024` | 0.757 | 0.414 | 0.299 | 0.712 | behind early |

Decision: keep both S2 jobs to batch 50. Hybrid is the better S2 bet so far,
but b25 is too early to kill residual because the previous strong run also only
separated clearly by b50/b75. Watch entropy/action probability: both S2 runs
are already getting more deterministic than the original action-heavy curve, so
if b50 is weak this points toward an entropy/optimization issue rather than
pure capacity.

June 1 billing after the b25 downloads: about `$2.54`; cumulative experiment
spend is about `$14.38`.

## S2 Hybrid Batch 50 Read

`modal_arch_s2_hybrid_wide_action_dot_seed9203` is still viable.

| run | batch | random | greedy | smart | greedy+smart |
| --- | ---: | ---: | ---: | ---: | ---: |
| `s1_action_heavy_dot` baseline | 50 | 0.828 | 0.541 | 0.363 | 0.904 |
| `s2_hybrid_wide_action_dot` | 25 | 0.762 | 0.460 | 0.292 | 0.752 |
| `s2_hybrid_wide_action_dot` | 50 | 0.809 | 0.547 | 0.372 | 0.919 |

Hybrid is slightly ahead of the old action-heavy b50 reference, though not by a
large margin. Keep it running to b75/b100. It is also now using its b50
checkpoint as a checkpoint opponent.

Residual MLP is still pending its b50 read. If residual b50 remains below the
old action-heavy curve, stop it and keep budget focused on hybrid plus a later
entropy/optimization final bet if needed.

## S2 Residual Batch 50 Stop Decision

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot` baseline | 50 | 0.828 | 0.541 | 0.363 | 0.904 | old reference |
| `s2_hybrid_wide_action_dot` | 50 | 0.809 | 0.547 | 0.372 | 0.919 | keep |
| `s2_residual_mlp_action_heavy_mb1024` | 50 | 0.779 | 0.507 | 0.358 | 0.865 | stopped |

Decision: stopped residual app `ap-sAOgbw8pl2Yrns8BsnAbNf`. It was slower and
below both the old action-heavy baseline and the active hybrid branch at b50.
The residual scorer hypothesis is not worth more T4-hours tonight unless later
evidence points back toward logit-head expressiveness.

Active app after stop: `ap-WfXucjIpBSwEeVqjESH6Gj`
(`modal_arch_s2_hybrid_wide_action_dot_seed9203`) only. June 1 billing after
this read: about `$3.19`; cumulative experiment spend is about `$15.03`.

## S2 Action-Heavy Fresh Seed Launch

Launched `modal_arch_s2_action_heavy_dot_seed9205` on T4 at about
`2026-06-01 03:00 PDT` as an exploitation/final-family run.

| run | app | params | config | status |
| --- | --- | ---: | --- | --- |
| `modal_arch_s2_hybrid_wide_action_dot_seed9203` | `ap-WfXucjIpBSwEeVqjESH6Gj` | 8,872,193 | wider state + action-heavy dot | running |
| `modal_arch_s2_action_heavy_dot_seed9205` | `ap-H8JyAcbiu9FGihMhVtTc7u` | 7,458,305 | fresh seed of current best family | running |

Reason: the original action-heavy family still owns the best checkpoint
(`1.106` greedy+smart at b225), while hybrid is the live capacity bet. Running
both on T4s keeps the final window covered within budget.

## S2 Hybrid Batch 75 Read

| run | batch | random | greedy | smart | greedy+smart |
| --- | ---: | ---: | ---: | ---: | ---: |
| `s1_action_heavy_dot` baseline | 75 | 0.809 | 0.549 | 0.408 | 0.957 |
| `s2_hybrid_wide_action_dot` | 50 | 0.809 | 0.547 | 0.372 | 0.919 |
| `s2_hybrid_wide_action_dot` | 75 | 0.814 | 0.556 | 0.417 | 0.973 |

Hybrid remains viable and is slightly ahead of the old action-heavy b75
reference. Keep it running to b100/b125. Fresh action-heavy seed 9205 is still
warming up, around b12 at this read.

June 1 billing after the b75 hybrid download: about `$3.50`; cumulative
experiment spend is about `$15.34`.

## S2 03:30 PDT Decision Point

Downloaded metrics after fresh action-heavy b25 and hybrid b100.

| run | batch | random | greedy | smart | greedy+smart | read |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot` baseline | 25 | 0.788 | 0.449 | 0.289 | 0.738 | old reference |
| `s2_action_heavy_dot_seed9205` | 25 | 0.777 | 0.468 | 0.293 | 0.761 | fresh seed viable |
| `s1_action_heavy_dot` baseline | 100 | 0.827 | 0.546 | 0.419 | 0.965 | old reference |
| `s2_hybrid_wide_action_dot` | 100 | 0.814 | 0.575 | 0.387 | 0.962 | close but slipped from b75 |

Decision: keep both active runs for the next reads. Fresh action-heavy seed 9205
is ahead of the original action-heavy b25 combined score and deserves b50/b75.
Hybrid b100 is not clearly better than the old action-heavy curve, but it is
close enough and still the only live capacity bet; keep it to b125 before
deciding whether to stop or let it become a final run.

Timing remains dominated by update time plus evals: hybrid b100 used about
`21.5s` rollout, `31.4s` update, and `181.2s` eval. Normal non-eval batches are
still roughly `52-58s`.

June 1 billing after these downloads: about `$3.94`; cumulative experiment
spend is about `$15.78`.

## S2 Control Long-Horizon Launch

Launched `modal_arch_s2_control_dot_long_seed9206` on T4 at about
`2026-06-01 03:40 PDT`.

| run | app | params | config | reason |
| --- | --- | ---: | --- | --- |
| `modal_arch_s2_control_dot_long_seed9206` | `ap-Qz0tVMgiZGnlZmZRwwdR3n` | 3,865,089 | control dot, generated checkpoints only, eval every 50 | faster long-horizon control/final candidate |

Reason: the bigger action-heavy/hybrid models are plausible capacity bets, but
their per-batch update cost is high. The old clean cold-start replication used
the smaller control-dot architecture and only separated late; this run tests
whether many more batches with the simpler architecture are more valuable than
the extra action-side capacity under the remaining overnight budget. It remains
legal: no opponent identity features and no warm-start checkpoint.

## S2 04:00 PDT Stop/Keep Decision

Fresh action-heavy seed 9205 underperformed at b50 and was stopped.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot` baseline | 50 | 0.828 | 0.541 | 0.363 | 0.904 | old reference |
| `s2_hybrid_wide_action_dot` | 50 | 0.809 | 0.547 | 0.372 | 0.919 | stronger S2 capacity bet |
| `s2_action_heavy_dot_seed9205` | 50 | 0.791 | 0.518 | 0.336 | 0.854 | stopped |

Hybrid b125 was close but flat:

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot` baseline | 125 | 0.840 | 0.564 | 0.416 | 0.980 | old reference |
| `s2_hybrid_wide_action_dot` | 125 | 0.829 | 0.559 | 0.404 | 0.963 | keep one more read to b150 |

Decision: stop action-heavy app `ap-H8JyAcbiu9FGihMhVtTc7u`; keep hybrid to
b150 only because it is the active capacity hypothesis, and keep control-long
running because it is materially cheaper per batch and can reach a much longer
horizon before noon.

June 1 billing after this read: about `$5.03`; cumulative experiment spend is
about `$16.87`.

## S2 04:15 PDT Final-Bet Read

Control-long reached its first eval; hybrid reached b150 and improved.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_control_dot_long_seed9206` | 50 | 0.809 | 0.503 | 0.371 | 0.875 | keep for long horizon |
| `s1_action_heavy_dot` baseline | 150 | 0.841 | 0.592 | 0.419 | 1.011 | old reference |
| `s2_hybrid_wide_action_dot` | 150 | 0.830 | 0.594 | 0.417 | 1.011 | keep as capacity bet |

Decision: hybrid is no longer a stop candidate; b150 tied the old action-heavy
b150 combined score and now has b50/b100/b150 checkpoints in its opponent pool.
Keep it to at least b225 unless it clearly regresses at consecutive reads.
Control-long remains the horizon-efficiency hedge; b50 is not strong yet, but
its batch speed is about `35-37s` non-eval versus `51-56s` for hybrid, so it can
reach the late-batch regime much earlier.

Active apps after this read:

| run | app | status |
| --- | --- | --- |
| `modal_arch_s2_hybrid_wide_action_dot_seed9203` | `ap-WfXucjIpBSwEeVqjESH6Gj` | running |
| `modal_arch_s2_control_dot_long_seed9206` | `ap-Qz0tVMgiZGnlZmZRwwdR3n` | running |

June 1 billing after downloads: about `$5.39`; cumulative experiment spend is
about `$17.23`.

## S2 04:55 PDT Progress Read

Downloaded metrics for the two active final bets and refreshed billing.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_hybrid_wide_action_dot_seed9203` | 175 | 0.841 | 0.592 | 0.424 | 1.017 | keep |
| `s2_control_dot_long_seed9206` | 100 | 0.810 | 0.544 | 0.376 | 0.921 | keep |

Hybrid is the active capacity bet: b175 is its best combined score so far and
slightly improves over b150. It remains below the earlier S1 action-heavy b225
reference (`1.106`), so the key question is whether b200/b225 continues the
late improvement. Control-long is weaker, but b100 improved over b50 and its
non-eval batches are still much cheaper, so it remains the long-horizon hedge.

Latest observed non-eval timing split:

| run | batch | rollout/Rust | update/GPU+Python | batch |
| --- | ---: | ---: | ---: | ---: |
| `s2_hybrid_wide_action_dot_seed9203` | 185 | 21.4s | 31.9s | 53.3s |
| `s2_control_dot_long_seed9206` | 119 | 19.6s | 18.1s | 37.8s |

Active apps:

| run | app | status |
| --- | --- | --- |
| `modal_arch_s2_hybrid_wide_action_dot_seed9203` | `ap-WfXucjIpBSwEeVqjESH6Gj` | running |
| `modal_arch_s2_control_dot_long_seed9206` | `ap-Qz0tVMgiZGnlZmZRwwdR3n` | running |

June 1 billing after this read: `$6.09`; cumulative experiment spend is about
`$17.93`, leaving about `$32.07` of the `$50` target budget.

## S2 05:17 PDT Progress Read

Downloaded metrics after hybrid b200 and control-long b150.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_hybrid_wide_action_dot_seed9203` | 200 | 0.840 | 0.605 | 0.438 | 1.044 | keep |
| `s2_control_dot_long_seed9206` | 150 | 0.833 | 0.575 | 0.400 | 0.975 | keep |

Hybrid b200 is a new best for that run and improves over b175 by `+0.027`
greedy+smart, mostly from stronger greedy and smart evals. It still trails the
earlier S1 action-heavy b225 reference (`1.106`), but it has not flattened yet,
so it should continue to at least b225 and likely b250 unless b225 regresses
hard.

Control-long b150 also improved materially over b100 (`+0.054` greedy+smart).
It remains behind hybrid at the same broad horizon, but the cheaper timing keeps
it useful as the long-horizon hedge.

Latest observed eval-batch timing:

| run | eval batch | rollout/Rust | update/GPU+Python | eval | total batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| `s2_hybrid_wide_action_dot_seed9203` | 200 | 20.9s | 31.6s | 165.1s | 222.3s |
| `s2_control_dot_long_seed9206` | 150 | 20.4s | 17.8s | 155.1s | 198.7s |

June 1 billing after this read: `$6.61`; cumulative experiment spend is about
`$18.45`, leaving about `$31.55` of the `$50` target budget.

## S2 05:32 PDT Preemption Fix

Control-long was preempted after b162. Modal restarted the function with the
same input, but because the launch did not include resume behavior, the process
started again from batch 1 instead of continuing model weights. That makes the
short post-preemption segment in
`modal_arch_s2_control_dot_long_seed9206_metrics.jsonl` invalid for long-horizon
comparison.

Actions taken:

| action | result |
| --- | --- |
| stopped control app `ap-Qz0tVMgiZGnlZmZRwwdR3n` | avoided wasting more budget on the accidental fresh restart |
| patched `modal_big2_v2_train.py` | Modal wrapper now auto-resumes if the run's generated checkpoint directory already contains `batch_*.pt` |
| verified patch | `uv run python -m py_compile modal_big2_v2_train.py` passed |
| relaunched control | new app `ap-DVaHdoUNbdGGCP8btOYQgv`, explicit `--resume`, resumed at batch 151 from its own b150 checkpoint |

This preserves the intended cold-start property for new run names: if the
checkpoint directory is empty, training still starts from scratch. It only
turns preemption/relaunch into a continuation when the run has already generated
its own checkpoints.

Billing after the stop/fix/relaunch read: about `$6.84` for June 1 and `$18.68`
cumulative.

## S2 05:39 PDT Hybrid b225 Read

Downloaded metrics after hybrid b225.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_hybrid_wide_action_dot_seed9203` | 200 | 0.840 | 0.605 | 0.438 | 1.044 | best hybrid so far |
| `s2_hybrid_wide_action_dot_seed9203` | 225 | 0.799 | 0.589 | 0.413 | 1.002 | keep one more read |
| `s2_control_dot_long_seed9206` | 150 | 0.833 | 0.575 | 0.400 | 0.975 | running resumed |

Hybrid b225 regressed from b200 and is still below the old S1 action-heavy b225
reference (`1.106`). This is one bad read rather than a confirmed plateau, so
the plan is to continue hybrid to b250. Because the original hybrid process was
launched before the preemption fix, relaunch it from its next generated
checkpoint after b230 so later progress is preemption-safe.

June 1 billing after this read: about `$7.17`; cumulative experiment spend is
about `$19.01`, leaving about `$30.99` of the `$50` target budget.

## S2 05:52 PDT Hybrid Relaunch

Hybrid produced and committed checkpoint
`modal_arch_s2_hybrid_wide_action_dot_seed9203_checkpoints/batch_000240.pt`.
The original hybrid app `ap-WfXucjIpBSwEeVqjESH6Gj` was stopped and relaunched
under the patched preemption-safe wrapper with explicit `--resume`.

| run | old app | new app | resume evidence |
| --- | --- | --- | --- |
| `s2_hybrid_wide_action_dot_seed9203` | `ap-WfXucjIpBSwEeVqjESH6Gj` | `ap-sCqwu6d3oqRt0ylecrIuyj` | new process emitted batch 241 |

Both active jobs now have preemption-safe resume behavior:

| run | app | next meaningful eval |
| --- | --- | --- |
| `s2_hybrid_wide_action_dot_seed9203` | `ap-sCqwu6d3oqRt0ylecrIuyj` | b250 |
| `s2_control_dot_long_seed9206` | `ap-DVaHdoUNbdGGCP8btOYQgv` | b200 |

June 1 billing after this read: about `$7.38`; cumulative experiment spend is
about `$19.22`, leaving about `$30.78` of the `$50` target budget.

## S2 06:13 PDT b250/b200 Read

Downloaded metrics after hybrid b250 and control-long b200.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_hybrid_wide_action_dot_seed9203` | 200 | 0.840 | 0.605 | 0.438 | 1.044 | best hybrid, still best active |
| `s2_hybrid_wide_action_dot_seed9203` | 250 | 0.838 | 0.604 | 0.440 | 1.044 | keep only to b275 |
| `s2_control_dot_long_seed9206` | 200 | 0.831 | 0.605 | 0.436 | 1.041 | prioritize long run |

Interpretation: the larger hybrid model has not improved beyond b200; b250 tied
the earlier best within eval noise. The smaller control model has caught up to
within `0.003` greedy+smart while running materially faster, so the rest of the
morning should favor long-horizon control unless hybrid b275 clearly breaks out.

Decision: keep both active for one more hybrid eval. Stop hybrid after b275 if
it does not beat roughly `1.06` greedy+smart; continue control because it is now
the best budget-adjusted bet and can reach the historical flattening zone much
earlier.

June 1 billing after this read: about `$7.82`; cumulative experiment spend is
about `$19.66`, leaving about `$30.34` of the `$50` target budget.

## S2 06:27 PDT Hybrid b275 Decision

Hybrid reached the planned final capacity-check eval and was stopped afterward.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_hybrid_wide_action_dot_seed9203` | 275 | 0.822 | 0.609 | 0.444 | 1.053 | stopped |
| `s2_control_dot_long_seed9206` | 236 | - | - | - | - | keep running |

Interpretation: hybrid b275 improved over b250 but only to `1.053`
greedy+smart, still below the S1 action-heavy b225 reference (`1.106`) and
only marginally ahead of control b200 (`1.041`). Because hybrid is materially
slower per batch, the better use of remaining budget is to let the smaller
control model push through the historical flattening region around batch 300.

Active apps after this decision:

| run | app | next meaningful eval |
| --- | --- | --- |
| `s2_control_dot_long_seed9206` | `ap-DVaHdoUNbdGGCP8btOYQgv` | b250 |

## S3 06:30 PDT Action-Heavy Entropy Launch

Launched a new cold-start T4 run:
`modal_arch_s3_action_heavy_entropy_decay_seed9301`, app
`ap-JFIrRA402qzBZIHM9nEjTz`.

Config:

| setting | value |
| --- | --- |
| architecture | action-heavy dot (`action_emb_dim=256`, `action_feature_hidden=256`, `action_hidden=512`) |
| entropy | linear `0.04 -> 0.02` over first `250` batches |
| eval/checkpoint cadence | every `25` batches |
| target | `450` batches |
| checkpoint policy | generated checkpoints only; cold start for this new run name |

Hypothesis: the best observed Modal family is still action-heavy dot, but the
S2 runs appeared to become too deterministic early. This run tests whether
higher early entropy keeps useful exploration alive through the batch-300
flattening region without adding any illegal opponent-identity feature.

Active apps:

| run | app | next meaningful eval |
| --- | --- | --- |
| `s2_control_dot_long_seed9206` | `ap-DVaHdoUNbdGGCP8btOYQgv` | b250 |
| `s3_action_heavy_entropy_decay_seed9301` | `ap-JFIrRA402qzBZIHM9nEjTz` | b25 |

## S2/S3 06:40 PDT Control b250 Read

Downloaded control metrics after b250. Billing read:
June 1 `$8.458321`, cumulative `$20.298321`, remaining target budget
`$29.701679`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_control_dot_long_seed9206` | 200 | 0.831 | 0.605 | 0.436 | 1.041 | best control so far |
| `s2_control_dot_long_seed9206` | 250 | 0.851 | 0.596 | 0.422 | 1.018 | continue to b300 |
| `s3_action_heavy_entropy_decay_seed9301` | 14 | - | - | - | - | active; first eval at b25 |

Interpretation: control b250 dipped, especially on smart, so it is weaker as a
final candidate. It is still cheap enough to carry to b300, which directly
tests the user's concern that earlier runs only reveal flattening after many
batches. S3 entropy-action-heavy is now the main model-change bet.

S3 health note: early entropy is much higher than prior active runs
(`~0.66-0.80` through batch 14), with no candidate truncation. The first eval
will decide whether the extra exploration is merely slowing early learning or
worth continuing.

## S3 06:51 PDT Action-Heavy Entropy b25 Read

Downloaded S3 metrics after b25.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s3_action_heavy_entropy_decay_seed9301` | 25 | 0.785 | 0.461 | 0.299 | 0.761 | continue to b50 |

Comparison points:

| prior run | batch | greedy+smart |
| --- | ---: | ---: |
| `s1_action_heavy_dot_seed9102` | 25 | 0.738 |
| `s2_hybrid_wide_action_dot_seed9203` | 25 | 0.752 |

Interpretation: higher early entropy is not obviously damaging the early curve;
S3 is slightly ahead of the comparable b25 action-heavy/hybrid references.
Continue at least to b50. It remains slower than control (`~50-52s` non-eval
batches), but it is now the primary architecture/training bet.

## S2/S3 07:03 PDT Control b300 Stop, S3 b50 Continue

Downloaded control and S3 metrics. Billing read: June 1 `$9.231090`,
cumulative `$21.071090`, remaining target budget `$28.928910`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s2_control_dot_long_seed9206` | 300 | 0.834 | 0.597 | 0.437 | 1.034 | stopped |
| `s3_action_heavy_entropy_decay_seed9301` | 50 | 0.804 | 0.543 | 0.364 | 0.908 | continue to b75 |

Control b300 recovered from b250 but did not exceed its b200 result (`1.041`)
and remains below the better action-heavy/wide reference curves. Stopped
control app `ap-DVaHdoUNbdGGCP8btOYQgv` to focus budget on the S3
action-heavy entropy bet.

S3 b50 is competitive with the original action-heavy b50 read (`0.904`
greedy+smart) and below S2 hybrid b50 (`0.919`) by only `0.011`. Continue to
b75; if it fails to separate by b75/b100, consider
stopping because the high-entropy schedule may only be delaying the usual
learning curve.

## S3/S4 07:17 PDT S3 Stop, Final T4 Bets Launch

Downloaded S3 metrics after b75 and stopped app
`ap-JFIrRA402qzBZIHM9nEjTz`. Billing read before launching the final pair:
June 1 `$9.547997`, cumulative `$21.387997`, remaining target budget
`$28.612003`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s3_action_heavy_entropy_decay_seed9301` | 75 | 0.829 | 0.544 | 0.376 | 0.920 | stopped |

Interpretation: S3 was healthy but too slow in learning quality. The b75 score
was basically flat from b50 and behind the older action-heavy/hybrid curves.
High early entropy (`0.04 -> 0.02`) looks like too much drag.

Launched two cold-start final T4 bets:

| run | app | config | target |
| --- | --- | --- | --- |
| `s4_action_heavy_cold_seed9302` | `ap-IfV0jxIzVXQM5fBRPrEgwu` | original action-heavy dot, constant entropy `0.02` | b300 |
| `s4_action_heavy_mild_entropy_seed9303` | `ap-WaZzTB4vTvBipg4VREbaZx` | action-heavy dot, entropy `0.03 -> 0.02` over 200 batches | b300 |

Rationale: the best observed Modal checkpoint remains action-heavy dot b225
(`1.106` greedy+smart). S3 suggests large entropy hurts, but a milder entropy
schedule may still preserve useful exploration without giving up the early
curve. Both runs are cold starts with generated checkpoints only.

## S4 07:31 PDT b25 Early Read

Downloaded both S4 metrics after the first eval. Billing read: June 1
`$10.179525`, cumulative `$22.019525`, remaining target budget `$27.980475`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s4_action_heavy_cold_seed9302` | 25 | 0.761 | 0.459 | 0.316 | 0.776 | continue to b50 |
| `s4_action_heavy_mild_entropy_seed9303` | 25 | 0.782 | 0.467 | 0.292 | 0.759 | continue to b50 |

Comparison points:

| prior run | batch | greedy+smart |
| --- | ---: | ---: |
| `s1_action_heavy_dot_seed9102` | 25 | 0.738 |
| `s2_hybrid_wide_action_dot_seed9203` | 25 | 0.752 |
| `s3_action_heavy_entropy_decay_seed9301` | 25 | 0.761 |

Interpretation: the constant-entropy cold action-heavy run is the stronger
early S4 bet and is ahead of the other b25 action-heavy/hybrid references on
the greedy+smart target. The mild entropy run is not clearly better than S3,
but it is close enough to keep through b50 before cutting. Both remain cold
starts and now only use checkpoints generated within their own runs.

## S4 08:18 PDT b50 Stop, Final Continuation Bets

Stopped both S4 apps after b50. Billing read: June 1 `$10.793100`,
cumulative `$22.633100`, remaining target budget `$27.366900`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s4_action_heavy_cold_seed9302` | 50 | 0.782 | 0.499 | 0.333 | 0.832 | stopped |
| `s4_action_heavy_mild_entropy_seed9303` | 50 | 0.808 | 0.521 | 0.343 | 0.864 | stopped |

Comparison points:

| prior run | batch | greedy+smart |
| --- | ---: | ---: |
| `s1_action_heavy_dot_seed9102` | 50 | 0.904 |
| `s2_hybrid_wide_action_dot_seed9203` | 50 | 0.919 |
| `s3_action_heavy_entropy_decay_seed9301` | 50 | 0.908 |

Interpretation: the S4 rerolls are materially behind the known good early
curves. Continuing them would mostly pay to re-learn a weaker trajectory.

Next bets to launch:

| run | resume source | reason | target |
| --- | --- | --- | --- |
| `s1_action_heavy_dot_seed9102` | own generated b300 checkpoint | current best Modal cold/generated-only run; b225 reached `1.106` greedy+smart | b550 |
| `s1_action_heavy_mlp_l4_seed9108` | own generated b25 checkpoint | strongest early architecture signal (`0.809` greedy+smart at b25); tests whether MLP scorer has more late capacity | b300 |

Both continuations use only checkpoints generated by their own runs, not any
external or opponent-labeled information.

Launched:

| run | app |
| --- | --- |
| `s1_action_heavy_dot_seed9102` | `ap-KmW0wMxeaE6uhMURbSxjJA` failed immediately: relaunched as `ap-xH3i5GqfxtI5PH9f7rCWY4` with matching action-heavy dimensions |
| `s1_action_heavy_mlp_l4_seed9108` | `ap-NGgQ5J5CsYniwyNxZPpkqn` OOMed on T4 at mini-batch `2048`; relaunched as `ap-KjG1e8lVfHBJGBJusI6bch` with mini-batch `1024` |

## Final Continuations 08:47 PDT Dot b325 Read

Downloaded active metrics. Billing read: June 1 `$11.526749`,
cumulative `$23.366749`, remaining target budget `$26.633251`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 325 | 0.833 | 0.621 | 0.444 | 1.065 | continue |
| `s1_action_heavy_mlp_l4_seed9108` | 48 | - | - | - | - | active; b50 pending |

Dot b325 does not beat the b225 spike (`1.106`) but it improves over b300
(`1.053`) and keeps the run viable. Continue through at least b350/b375 unless
budget changes sharply. MLP remains much slower on T4 (`~80-84s` per non-eval
batch with mini-batch `1024`); b50 is the kill/continue gate.

## MLP 09:01 PDT b50 Stop

Downloaded MLP metrics and stopped app `ap-KjG1e8lVfHBJGBJusI6bch`. Billing
read: June 1 `$11.740478`, cumulative `$23.580478`, remaining target budget
`$26.419522`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_mlp_l4_seed9108` | 50 | 0.803 | 0.503 | 0.352 | 0.855 | stopped |

Interpretation: the MLP head had the best b25 architecture signal but failed to
convert by b50, trails the good b50 references by `~0.05-0.06`, and is
`~1.55x` slower than dot on T4. Budget should go to the dot continuation.

## Back-In-Seat 09:10 PDT Status

Billing read: June 1 `$11.745950`, cumulative `$23.585950`, remaining target
budget `$26.414050`.

Only active app: `ap-xH3i5GqfxtI5PH9f7rCWY4`
(`s1_action_heavy_dot_seed9102` continuation). Latest printed batch is b345;
next eval is b350.

Current best Modal/generated-only checkpoint is still b225 of
`s1_action_heavy_dot_seed9102`: random `0.842`, greedy `0.646`, smart `0.460`,
greedy+smart `1.106`. The b325 continuation recovered to greedy+smart `1.065`
but has not yet beaten b225.

Decision update after user check-in: do not stop merely because the b325
continuation looks flat. The original local best reached greedy+smart `1.179`
only around b550, so the live hypothesis is that the model may need the late
zone to show another improvement. Continue the dot run toward b550 unless cost
or evals make it clearly wasteful.

## Dot Continuation 09:19 PDT b350 Read

Downloaded dot metrics after b350. Billing read: June 1 `$11.833403`,
cumulative `$23.673403`, remaining target budget `$26.326597`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 350 | 0.845 | 0.618 | 0.443 | 1.061 | continue to late zone |

Interpretation: b350 is another non-breakout eval and is slightly below b325
(`1.065`) and below the b225 high-water mark (`1.106`). However, the original
local best did not appear until around b550 (`1.179`), so continue rather than
prematurely killing the only viable long-run hypothesis.

## Dot Continuation 10:04 PDT b375 Read

Downloaded dot metrics after b375. Latest billing read before this eval: June 1
`$11.972762`, cumulative `$23.812762`, remaining target budget `$26.187238`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 375 | 0.842 | 0.631 | 0.438 | 1.069 | continue to late zone |

Interpretation: b375 modestly recovers from b350 (`1.061`) and b325 (`1.065`)
but still trails the b225 generated-only high-water mark (`1.106`) and the
original local b550 reference (`1.179`). The run is technically healthy
(no candidate truncation, checkpoint generated, batch timing stable), so keep
letting it run toward b550 rather than using the shallow plateau as a kill
signal.

## Dot Continuation 10:28 PDT b400 Read

Downloaded dot metrics after b400. Billing read: June 1 `$12.366619`,
cumulative `$24.206619`, remaining target budget `$25.793381`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 400 | 0.830 | 0.623 | 0.446 | 1.069 | continue to late zone |

Interpretation: b400 is essentially flat with b375 (`1.069`) and still below
the b225 Modal high-water mark (`1.106`). It does show smart improving versus
b375 (`0.446` vs `0.438`) while random weakens. Continue: the old local best
was only visible at b550, budget remains adequate, and the run is still
technically clean.

## Dot Continuation 10:54 PDT b425 Breakout

Downloaded dot metrics after b425. Billing read: June 1 `$12.629061`,
cumulative `$24.469061`, remaining target budget `$25.530939`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 425 | 0.842 | 0.644 | 0.478 | 1.122 | continue to b450+ |

Interpretation: this is the first meaningful late-zone breakout. b425 beats the
Modal/generated-only b225 high-water mark (`1.106`) and validates not killing
the run at b350/b400. It still trails the original local b550 reference
(`1.179`), so keep running toward b450/b475/b500/b550 while budget remains
comfortable.

## Dot Continuation 11:18 PDT b450 Read

Downloaded dot metrics after b450. Billing read: June 1 `$12.891188`,
cumulative `$24.731188`, remaining target budget `$25.268812`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 450 | 0.855 | 0.643 | 0.460 | 1.104 | continue; b425 still best |

Interpretation: b450 dips below b425 (`1.122`) and narrowly below the old
Modal b225 high-water mark (`1.106`), while random improves to the best run
value so far (`0.855`). Treat this as noisy late-zone movement, not a kill
signal. b425 remains the current best checkpoint; continue toward b475/b500.

## Dot Continuation 11:45 PDT b475 Read

Downloaded dot metrics after b475. Billing read: June 1 `$13.206677`,
cumulative `$25.046677`, remaining target budget `$24.953323`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 475 | 0.859 | 0.652 | 0.442 | 1.094 | continue to b500 |

Interpretation: b475 improves random and greedy but smart regresses sharply, so
b425 remains the best combined checkpoint (`1.122`). Since b500 should land
only slightly after noon and budget remains comfortable, continue through b500
before making the next stop/continue decision.

## Dot Continuation 12:12 PDT b500 New Best

Downloaded dot metrics after b500. Billing read: June 1 `$13.501968`,
cumulative `$25.341968`, remaining target budget `$24.658032`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 500 | 0.870 | 0.667 | 0.471 | 1.138 | continue to b550 |

Interpretation: b500 is a new best checkpoint and confirms the late-zone
improvement. It beats b425 (`1.122`) and the prior Modal/generated-only high,
but still trails the original local b550 reference (`1.179`). Since the run is
healthy and the marginal T4 cost to b550 is small, continue to the direct b550
comparison before stopping.

## Dot Continuation 12:39 PDT b525 Read

Downloaded dot metrics after b525. Billing read: June 1 `$13.797007`,
cumulative `$25.637007`, remaining target budget `$24.362993`.

| run | batch | random | greedy | smart | greedy+smart | decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 525 | 0.845 | 0.661 | 0.466 | 1.126 | continue to b550 |

Interpretation: b525 dips below b500 (`1.138`) but remains above b425
(`1.122`). b500 remains the best checkpoint. Continue to b550 for the direct
comparison to the original local reference, then stop unless b550 creates a
clear reason to extend.

## Dot Continuation 13:06 PDT Final b550 / Stop

Final metrics and b500 checkpoint downloaded locally. Modal app
`ap-xH3i5GqfxtI5PH9f7rCWY4` completed normally. Final billing read: June 1
`$14.061650`, cumulative `$25.901650`, remaining target budget `$24.098350`.

| run | batch | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 550 | 0.842 | 0.637 | 0.461 | 1.098 | completed |

Winner:

| run | batch | params | random | greedy | smart | greedy+smart | local checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `s1_action_heavy_dot_seed9102` | 500 | 7,458,305 | 0.870 | 0.667 | 0.471 | 1.138 | `runs/big2_v2/modal_arch_s1_action_heavy_dot_seed9102_checkpoints/batch_000500.pt` |

Interpretation: b550 did not beat b500 and did not match the original local
b550 reference (`1.179`). The best Modal-generated-only checkpoint is b500,
which materially improves over the previous Modal high-water mark but remains
below the original local best. Stop this run and preserve b500 as the current
candidate model.

## Code Cleanup 13:30 PDT Architecture Revert

Reverted the executable architecture-search plumbing after confirming the Modal
best did not beat the original deep-dive reference. Removed the alternate logit
head variants and CLI/config fields from the working code, and cleaned the Modal
launcher back to the baseline dynamic-action/table-profile recipe. Kept the
runtime rollout transfer improvements, model parameter metadata logging,
checkpoint callback used for Modal volume commits, Modal launcher, downloaded
metrics, checkpoints, and live logs.

Validation: `uv run pytest big2/training/big2_v2/tests/test_big2_v2.py` passed
with `30 passed`.
