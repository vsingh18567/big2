# Latest Eval Gate Snapshot

Generated with:

```bash
node runs/big2_v2/autoresearch_belief_cardset/gate_metrics.mjs --compact
```

Rule: cut only after two consecutive disappointing evals. Defaults:
`material_delta=0.02`, `near_best_delta=0.005`, `kl_warn=0.03`,
`clip_warn=0.20`.

| run | evals | best G+S | best smart | last eval | strikes | gate if active |
| --- | ---: | --- | --- | --- | ---: | --- |
| history+card-summary | 12 | b250 1.083 | b300 0.453 | b300 G+S 1.072 smart 0.453 | 0 | continue |
| history-only | 15 | b300 1.102 | b300 0.451 | b375 G+S 1.079 smart 0.444 | 2 | cut/branch |
| card-summary-only | 5 | b125 0.952 | b125 0.396 | b125 G+S 0.952 smart 0.396 | 0 | continue |

Interpretation: history-only has two consecutive disappointing evals after the
b300 best. Cut the history-only resume, keep b300 as its best checkpoint, and
shift to the prepared card/action attention cold starts.
