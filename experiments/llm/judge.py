"""Per-move review of ladder games with our search engine.

For every decision the evaluated seat faced (more than one legal move), rebuild the position from the deal seed and
the move history, then estimate the win probability of the policy net's top-k moves plus the move actually played,
by rollouts over uniform deals of the unseen cards. Opponents in the rollouts play smart (games vs smart) or our
rollout net (games vs our net).

Output per config: runs/llm_ladder/<tag>/<config>/judged.jsonl, one line per decision:
  deal, seat, hist_len, n_legal, move, q_move, best_move, q_best, regret, agree, prior_move, prior_rank.
Usage: .venv/bin/python experiments/llm/judge.py TAG [--configs a,b] [--max-games N] [--procs 12] [--worlds 256]
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

_judge = None


def init(opponent, worlds):
    global _judge
    import big2_bot
    _judge = big2_bot.Judge("models/rollout.bin", "models/policy.bin", opponent, worlds, 12, 1)


def judge_game(g):
    import big2_bot
    game = big2_bot.Game(g["deal_seed"])
    out = []
    for i, (actor, mv) in enumerate(g["history"]):
        if actor == g["seat"] and len(game.legal()) > 1:
            res = _judge.evaluate(g["deal_seed"], [tuple(h) for h in g["history"][:i]], [mv], 1_000_003 * g["deal_seed"] + i)
            q = {m: v for m, _, v in res}
            pr = {m: p for m, p, _ in res}
            best = max(res, key=lambda r: r[2])
            ranked = sorted(res, key=lambda r: -r[1])
            out.append({"deal": g["deal"], "seat": g["seat"], "hist_len": i, "n_legal": len(game.legal()),
                        "leading": game.last_move is None, "cards_left": game.counts()[g["seat"]],
                        "move": mv, "q_move": q[mv], "best_move": best[0], "q_best": best[2],
                        "regret": best[2] - q[mv], "agree": best[0] == mv, "prior_move": pr[mv],
                        "prior_rank": [r[0] for r in ranked].index(mv) if mv in [r[0] for r in ranked] else None})
        game.step(mv)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--configs", default="")
    ap.add_argument("--max-games", type=int, default=10**9)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--worlds", type=int, default=256)
    a = ap.parse_args()
    opponent = "smart" if a.tag.startswith("smart") else "net"
    only = set(filter(None, a.configs.split(",")))
    dirs = sorted(d for d in glob.glob(f"runs/llm_ladder/{a.tag}/*/") if os.path.exists(d + "games.jsonl"))
    with Pool(a.procs, initializer=init, initargs=(opponent, a.worlds)) as pool:
        for d in dirs:
            name = os.path.basename(d.rstrip("/"))
            if only and name not in only:
                continue
            games = [json.loads(l) for l in open(d + "games.jsonl")]
            games = sorted(games, key=lambda g: (g["deal"], g["seat"]))[: a.max_games]
            out_f = d + "judged.jsonl"
            done = {(r["deal"], r["seat"]) for r in map(json.loads, open(out_f))} if os.path.exists(out_f) else set()
            todo = [g for g in games if (g["deal"], g["seat"]) not in done]
            with open(out_f, "a") as f:
                for rows in pool.imap_unordered(judge_game, todo, chunksize=4):
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
            rs = [json.loads(l) for l in open(out_f)]
            n = len(rs) or 1
            print(f"{name:20} decisions {len(rs):6}  agree {sum(r['agree'] for r in rs) / n:.3f}  "
                  f"mean regret {sum(r['regret'] for r in rs) / n:.4f}", flush=True)


if __name__ == "__main__":
    main()
