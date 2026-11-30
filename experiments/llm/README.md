# LLMs and decision models at Big 2 (2026-11-29)

One model seat vs three copies of a fixed opponent, on our Rust engine. Every configuration plays the same deals
(deal *i* four times, model in each seat), and our own bots played the same games, so all numbers are paired.
Main opponent: our fast network (`models/policy.bin`), where parity is 0.25. Add-on: three copies of `smart`.
Spend: $56.25 on OpenRouter (actual account usage, including probes and re-played games).

## How each move is asked
- **Chat models**: system prompt = full rules, no strategy hints. User message = hand, card counts, current trick,
  full history by trick, unseen cards, numbered list of every legal move. Reply `{"choice_id": n}` via strict
  structured output. One call per decision, no memory; forced moves skipped. Invalid reply → one retry with the
  error, then the greedy move (counted as a fallback).
- **Decision models** (OpenRouter Decisions API): the same text as `state`, one `choice` question whose options
  are the legal moves; we play the most probable option and log the whole distribution.
- **Per-move review**: every decision is rebuilt from the deal and history and judged by our search engine
  (256 rollouts over deals of the unseen cards; opponents modelled as the real opponents) for the model's move
  and our net's top 12 moves. *Agree* = picked the judge's best; *regret* = win probability given up vs the best
  move found; *blunder* = regret > 0.10.

## Results vs 3x our network (parity 0.25)
| player | games | win | 95% CI | $/game | s/move | agree | regret | blunder |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| our network (reference) | 1000 | 0.250 | 0.224–0.278 | — | — | 0.631 | 0.018 | 0.045 |
| gemini-4-neon, medium | 80 | 0.212 | 0.137–0.314 | 0.148 | 15.8 | 0.508 | 0.029 | 0.090 |
| gemini-4-neon, low | 200 | 0.185 | 0.137–0.245 | 0.059 | 6.7 | 0.482 | 0.034 | 0.116 |
| gpt-6.2-sol, medium | 80 | 0.175 | 0.107–0.273 | 0.028 | 7.0 | 0.520 | 0.028 | 0.089 |
| smart_v2 (our rule bot) | 1000 | 0.152 | 0.131–0.176 | — | — | 0.498 | 0.031 | 0.094 |
| claude-opus-5.5, low | 200 | 0.150 | 0.107–0.206 | 0.041 | 1.5 | 0.440 | 0.037 | 0.119 |
| gpt-6.2-sol, low | 400 | 0.142 | 0.112–0.180 | 0.012 | 1.3 | 0.475 | 0.033 | 0.101 |
| claude-opus-5.5, medium | 80 | 0.113 | 0.060–0.200 | 0.066 | 5.8 | 0.462 | 0.035 | 0.102 |
| smart (benchmark heuristic) | 1000 | 0.090 | 0.074–0.109 | — | — | 0.394 | 0.039 | 0.126 |
| gpt-6-luna, high | 1000 | 0.066 | 0.052–0.083 | 0.002 | 6.9 | 0.352 | 0.053 | 0.171 |
| gpt-6-luna, low | 1000 | 0.063 | 0.050–0.080 | 0.001 | 3.9 | 0.346 | 0.054 | 0.174 |
| Perplexity Decider 1.3 (decision) | 1000 | 0.061 | 0.048–0.078 | free | 0.3 | 0.343 | 0.048 | 0.155 |
| greedy | 1000 | 0.041 | 0.030–0.055 | — | — | 0.340 | 0.052 | 0.158 |
| claude-haiku-5.5, none | 1000 | 0.041 | 0.030–0.055 | 0.0006 | 0.8 | 0.307 | 0.059 | 0.197 |
| claude-haiku-5.5, high | 1000 | 0.039 | 0.029–0.053 | 0.0016 | 3.2 | 0.338 | 0.057 | 0.185 |
| claude-haiku-5.5, low | 1000 | 0.037 | 0.027–0.051 | 0.0009 | 1.8 | 0.324 | 0.057 | 0.189 |
| gpt-6-luna, none | 1000 | 0.033 | 0.024–0.046 | 0.0005 | 0.9 | 0.324 | 0.055 | 0.182 |
| GPT-6 Luna Decisions (decision) | 1000 | 0.027 | 0.019–0.039 | 0.0005 | 0.4 | 0.256 | 0.064 | 0.219 |
| Gemini Decision 1 (decision) | 1000 | 0.019 | 0.012–0.029 | 0.0005 | 0.4 | 0.299 | 0.059 | 0.198 |
| Jev 1.14 (decision) | 1000 | 0.018 | 0.011–0.028 | 0.0002 | 0.3 | 0.203 | 0.074 | 0.258 |
| random | 1000 | 0.010 | 0.005–0.018 | — | — | 0.284 | 0.059 | 0.199 |
Regret standard errors: about ±0.001–0.002 at 1000 games, ±0.002–0.003 at 80–200 games.

## Add-on: vs 3x smart (400 games each)
| player | win | 95% CI | agree | regret |
|---|---:|---|---:|---:|
| our network | 0.578 | 0.529–0.625 | 0.655 | 0.025 |
| smart_v2 | 0.438 | 0.390–0.486 | 0.481 | 0.045 |
| smart (mirror) | 0.250 | 0.210–0.295 | 0.439 | 0.055 |
| claude-haiku-5.5, high | 0.195 | 0.159–0.237 | 0.412 | 0.071 |
| Perplexity Decider 1.3 | 0.195 | 0.159–0.237 | 0.372 | 0.068 |
| greedy | 0.163 | 0.130–0.202 | 0.380 | 0.070 |
| random | 0.040 | 0.025–0.064 | 0.281 | 0.089 |

## Findings
1. **The best LLMs play about as well as our hand-written smart_v2, not as well as our network.** Neon and Sol at
   medium effort give up 2.8–2.9 points of win probability per decision (smart_v2 3.1, our net 1.8) and win 17–21%
   against three copies of our net (parity 25%). Neon medium's interval reaches 0.31, but its per-move regret is
   clearly worse than the network's.
2. **Small models play like greedy.** Haiku 5.5 and Luna sit at greedy's level on both win rate and per-move
   quality, with or without reasoning.
3. **Reasoning effort helps the mid-size models a little and the small ones barely.** Sol low → medium: regret
   0.033 → 0.028, win 14% → 18%. Neon low → medium: 0.034 → 0.029. Opus low → medium: flat (0.037 → 0.035). Luna
   none → low: 3.3% → 6.3%, then flat to high; Haiku flat across none/low/high.
4. **Leading is where weak players lose.** Small models' regret when leading (0.08–0.10) is about double their
   regret when responding and matches greedy's (0.097): they dump their lowest cards instead of planning the hand.
   The strong models and smart_v2 narrow that gap.
5. **Decision models are weak at this.** Perplexity Decider is the best of them (about greedy-to-smart level, and
   level with Haiku vs smart); Jev, Gemini Decision 1 and Luna Decisions pick the judge's best move less often
   than random play does when leading, and Jev's average regret is worse than random's.
6. **Value:** Sol at medium is the best quality per dollar ($0.028/game); Neon medium is best overall but 5x the
   price ($0.148/game) and slowest (16 s/move).

## Caveats
- Medium-effort runs have 80 games (win-rate CI about ±9 points); rely on the per-move columns for those.
- The judge's rollouts use our distilled rollout net for all seats in games vs our net (an approximation of the
  real opponents); vs smart they use smart itself.
- An OpenRouter in-flight credit-reservation limit (HTTP 402) hit some calls during the run; every game touched by
  it was removed and re-played (`purge.py`), so no reported game contains an infrastructure fallback.
- High effort was dropped for the big models at the user's request; DeepSeek v4.1 Flash was dropped (45 s/move).

## Files
`big2/llm_evals/ladder.py` (runner), `experiments/llm/judge.py` (per-move review), `analyze.py`, `status.py`,
`purge.py`, plan JSONs, `results/*_summary.json`. Full logs (every prompt, reply, reasoning text, token count,
cost, latency, judged move) are in `runs/llm_ladder/` (232 MB, not committed).
