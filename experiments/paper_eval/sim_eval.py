"""Reproduce the evaluation of Patwa 2026 (arXiv:2605.28863, built on this repo's `main` branch):
`big2/train_helpers.py::play_evaluation_game` — the agent is player 0 in `big2.simulator.env.Big2Env`
(random deal, so the starting seat is random) vs 3 copies of the simulator's random / greedy / smart strategy;
1000 games per opponent; metrics = win rate and average score (winner: cards left in the other three hands;
loser: minus own cards). The `big2/simulator` package here is identical to `main`.

Our agents are Rust specs run through the `big2_bot` binding; simulator combos are mapped to the Rust move IDs
by card mask (same card numbering: id = 4*rank + suit, suits D<C<H<S).
Usage: .venv/bin/python experiments/paper_eval/sim_eval.py SPEC [--games N] [--seed S] [--opps random,greedy,smart]
"""
import argparse, json, math, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import big2_bot, big2_rust
from big2.bot.harness import resolve_spec
from big2.simulator.cards import PASS
from big2.simulator.env import Big2Env
from big2.simulator.greedy_strategy import greedy_strategy
from big2.simulator.smart_strategy import smart_strategy

_meta = big2_rust.Big2VecEnv(1, 0, 256, True, False, False, True, False).move_metadata()
MASK_TO_ID = {row[1]: row[0] for row in _meta}

def to_id(combo) -> int:
    if combo.type == PASS:
        return 0
    m = 0
    for c in combo.cards:
        m |= 1 << c
    return MASK_TO_ID[m]

OPPS = {
    "random": lambda env, p, cands: random.choice(cands),
    "greedy": lambda env, p, cands: greedy_strategy(cands),
    "smart": lambda env, p, cands: smart_strategy(cands, env.hands[p], env.trick_pile),
}

def play(bot, opp) -> tuple[bool, int]:
    env = Big2Env(4)
    env.reset()
    hist: list[tuple[int, int]] = []
    while not env.done:
        p = env.current_player
        cands = env.legal_candidates(p)
        if p == 0:
            ids = [to_id(c) for c in cands]
            if len(cands) == 1:
                action = cands[0]
            else:
                hand = 0
                for c in env.hands[0]:
                    hand |= 1 << c
                mv = bot.choose(hand, hist, ids)
                action = cands[ids.index(mv)]
        else:
            action = OPPS[opp](env, p, cands)
        hist.append((p, to_id(action)))
        env.step(action)
    if env.winner == 0:
        return True, sum(len(env.hands[q]) for q in range(1, 4))
    return False, -len(env.hands[0])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2605)
    ap.add_argument("--opps", default="random,greedy,smart")
    a = ap.parse_args()
    spec = resolve_spec(a.spec)
    for opp in a.opps.split(","):
        random.seed(a.seed)
        bot = big2_bot.Bot(spec, a.seed)
        t0 = time.time()
        wins, scores = 0, []
        for _ in range(a.games):
            w, s = play(bot, opp)
            wins += w
            scores.append(s)
        n = len(scores)
        m = sum(scores) / n
        se = math.sqrt(sum((x - m) ** 2 for x in scores) / (n - 1) / n)
        p = wins / n
        print(json.dumps({"spec": a.spec, "opponent": opp, "games": n, "win_rate": round(p, 4),
                          "win_rate_se": round(math.sqrt(p * (1 - p) / n), 4), "avg_score": round(m, 3),
                          "score_se": round(se, 3), "seconds": round(time.time() - t0, 1)}), flush=True)

if __name__ == "__main__":
    main()
