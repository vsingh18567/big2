"""Progress of LLM ladder runs: games, wins, spend, fallbacks per config."""
import glob, json, os, sys
for tag in sys.argv[1:] or ["net", "smart"]:
    tot = 0.0
    print(f"== {tag}")
    for f in sorted(glob.glob(f"runs/llm_ladder/{tag}/*/games.jsonl")):
        gs = [json.loads(l) for l in open(f)]
        n = len(gs); w = sum(g["won"] for g in gs); c = sum(g["cost"] for g in gs); tot += c
        fb = sum(g["fallbacks"] for g in gs); dec = sum(g["decisions"] for g in gs) or 1
        print(f"  {os.path.basename(os.path.dirname(f)):18} {n:5} games  win {w / max(n, 1):.3f}  ${c:7.3f}  fallback {fb / dec:.1%}")
    print(f"  spent ${tot:.2f}")
