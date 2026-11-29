"""Round-robin league of network bots: each bot plays one seat vs three copies of each other bot
(duplicate deals). Score = mean win rate vs the other bots (25% = parity). Usage:
    python3 experiments/league.py NAME=PATH ... [--deals N --seed S]"""
import itertools, json, subprocess, sys

args = [a for a in sys.argv[1:] if "=" in a and not a.startswith("--")]
deals = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--deals=")), 1000)
seed = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--seed=")), 31337)
bots = [a.split("=", 1) for a in args]
res = {}
for (na, pa), (nb, pb) in itertools.permutations(bots, 2):
    out = subprocess.run(["big2-bot/target/release/eval", "--bot", f"net:{pa}", "--opp", f"net:{pb}",
                          "--deals", str(deals), "--seed", str(seed), "--threads", "14"],
                         capture_output=True, text=True, check=True).stdout
    res[(na, nb)] = json.loads(out)["win_rate"]
names = [n for n, _ in bots]
w = max(len(n) for n in names)
print(" " * w + " | " + " ".join(f"{n[:9]:>9}" for n in names) + " |   mean")
for a in names:
    row = [res.get((a, b)) for b in names]
    vals = [v for v in row if v is not None]
    print(f"{a:{w}} | " + " ".join("        -" if v is None else f"{v:9.3f}" for v in row) + f" | {sum(vals)/len(vals):6.3f}")
print(json.dumps({f"{a}>{b}": v for (a, b), v in res.items()}))
