# Belief/Card-Set Trajectory Analysis

Generated from mirrored Modal JSONL metrics on 2026-06-01.

## Reference

| checkpoint | random | greedy | smart | greedy+smart |
| --- | ---: | ---: | ---: | ---: |
| `dynamic_action_winloss_table_profiles_seed2442` b550 | 0.887 | 0.680 | 0.499 | 1.179 |

## Current Evidence

| run | last eval | random | greedy | smart | greedy+smart | status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| history + card-set | b300 | 0.833 | 0.619 | 0.453 | 1.072 | complete; best G+S was b250 at 1.083 |
| history-only | b125 | 0.817 | 0.599 | 0.412 | 1.010 | stopped by budget; still improving |
| card-set-only | b125 | 0.809 | 0.555 | 0.396 | 0.952 | stopped by budget; improving but behind |

History-only is the lead ablation. At b125 it is ahead of the combined run's
b125 (`1.010` vs `0.955`) and slightly ahead of combined b150 (`1.000`). It is
not yet ahead of combined b175+ or the original reference, so it needs more
training before judging the idea.

Card-set-only is not dead, but its b125 G+S is `0.058` behind history-only and
its greedy gap is large. It should be lower priority under a fixed budget.

## Trajectory

| run | b25 | b50 | b75 | b100 | b125 | b150 | b175 | b200 | b225 | b250 | b275 | b300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| history + card-set G+S | 0.736 | 0.867 | 0.919 | 0.970 | 0.955 | 1.000 | 1.017 | 1.022 | 1.078 | 1.083 | 1.069 | 1.072 |
| history-only G+S | 0.740 | 0.845 | 0.938 | 0.985 | 1.010 |  |  |  |  |  |  |  |
| card-set-only G+S | 0.665 | 0.796 | 0.891 | 0.917 | 0.952 |  |  |  |  |  |  |  |

History-only deltas: `+0.104`, `+0.094`, `+0.047`, `+0.025`.
Card-set-only deltas: `+0.131`, `+0.095`, `+0.025`, `+0.035`.

The history-only curve is decelerating but not flat. The b100 to b125 gain came
mostly from smart (`+0.024`) while greedy was flat (`+0.001`), which is exactly
the part of the benchmark that the public-history hypothesis was meant to help.

## Next Runs

1. Resume `modal_belief_history_seed9401` first.
   - Continue to at least b200 unless two consecutive evals disappoint.
   - A single b150 dip is not enough to stop.
   - A good b150 target is G+S >= `0.99` with smart >= `0.40`; a strong target
     is G+S >= `1.03` or smart >= `0.43`.

2. If history-only keeps improving, continue to b300 before any new architecture.
   - This isolates whether public history alone is the useful change.
   - It avoids confounding the result with card-set architecture changes.

3. Only resume card-set-only after history-only either stalls or completes.
   - Card-set-only is legal and improving, but current evidence says it is not
     the lead branch.

4. If budget allows a fresh architecture after the history-only continuation,
   test public-history with a stronger but still legal sequence encoder:
   - Increase history hidden size or use attention over public actions.
   - Keep opponent identities out.
   - Keep benchmark-opponent features out.
   - Preserve the raw/dynamic action features; card-set pooling should be
     residual or auxiliary, not a replacement for rank/action-structure cues.

## Blocker

Modal currently rejects new runs with:

```text
App creation failed: workspace billing cycle spend limit reached
```

When budget is restored, use `resume_notes.md` and resume history-only from b125.
