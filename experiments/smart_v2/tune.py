"""Coordinate-descent tuning of smart_v2 weights.
Objective = mean win rate (one seat vs 3 copies) over the tuning opponents; duplicate deals on a fixed tuning seed,
so every candidate sees the same games. Usage: python3 experiments/smart_v2/tune.py [--deals N] [--seed S]
Writes progress to experiments/smart_v2/tune.jsonl."""
import json, subprocess, sys, time

EVAL = "big2-bot/target/release/eval"
OPPS = ["net:models/policy_small.bin", "smart", "greedy"]
deals = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--deals=")), 1000))
seed = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--seed=")), 202))
start = json.loads(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--start=")), "{}"))
out = open("experiments/smart_v2/tune.jsonl", "a")
WNET = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--wnet=")), 1.0))

def spec(p):
    return "smart_v2:" + "+".join(f"{k}={v:g}" for k, v in sorted(p.items())) if p else "smart_v2"

cache = {}
def evaluate(p):
    s = spec(p)
    if s in cache:
        return cache[s]
    r = subprocess.run([EVAL, "--bot", s, "--opp", ",".join(OPPS), "--deals", str(deals), "--seed", str(seed),
                        "--threads", "14"], capture_output=True, text=True, check=True).stdout
    wr = [json.loads(l)["win_rate"] for l in r.strip().splitlines()]
    wts = [WNET] + [1.0] * (len(wr) - 1)
    obj = sum(w * x for w, x in zip(wts, wr)) / sum(wts)
    cache[s] = (obj, wr)
    out.write(json.dumps({"t": time.strftime("%H:%M:%S"), "spec": s, "obj": obj, "wr": wr}) + "\n"); out.flush()
    return obj, wr

DEFAULTS = dict(lambda_=1.5, mu=1.2, tau1=5.0, tau2=3.0, tau3=2.0, tau5=30.0, v_lead=0.2, v_danger=1.0, hold=0.3,
                early=6.0, d_lead=1.3333, d_pass=0.5, w1=1.0, w2=0.5, w3=0.2, e_cards=0.02, e_low=0.01)
names = [k.rstrip("_") for k in DEFAULTS]
cur = {k.rstrip("_"): v for k, v in DEFAULTS.items()}
cur.update(start)
best, wr = evaluate(cur)
print(f"start obj={best:.4f} wr={wr}", flush=True)
step = {k: 0.5 for k in names}
for sweep in range(int(next((a.split("=")[1] for a in sys.argv if a.startswith("--sweeps=")), 4))):
    improved = False
    for k in names:
        for direction in (1, -1):
            v = cur[k]
            nv = v * (1 + step[k]) if direction > 0 else v * (1 - step[k] / (1 + step[k]))
            if v == 0:
                nv = 0.1 * direction if direction > 0 else 0.0
            cand = dict(cur, **{k: round(nv, 4)})
            obj, w = evaluate(cand)
            if obj > best + 0.002:
                best, cur, wr = obj, cand, w
                improved = True
                print(f"sweep {sweep} {k}={cand[k]:g} obj={best:.4f} wr={[round(x,4) for x in w]}", flush=True)
                break
    if not improved:
        for k in names:
            step[k] *= 0.5
        print(f"sweep {sweep}: no improvement, step halved", flush=True)
print("FINAL", json.dumps(cur), f"obj={best:.4f}", wr, flush=True)
