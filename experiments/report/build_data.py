"""Collect the numbers behind experiments/report/index.html into data.json.
Sources: experiments/runs/*/metrics.jsonl (PPO in-training evals), experiments/dumps/*.csv (every eval run, timed
by file mtime), experiments/smart_v2/tune.jsonl. Times are hours since the start (2026-11-28 17:54 EST)."""
import glob, json, os, re
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T0 = datetime(2026, 11, 28, 17, 54).timestamp()
hours = lambda ts: round((ts - T0) / 3600, 3)

def run_rows(name):
    p = f"{ROOT}/experiments/runs/{name}/metrics.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

def parent(cfg):
    init = cfg.get("init") or ""
    m = re.search(r"runs/(ppo_\w+)/snapshots/it(\d+)", init)
    if m:
        return m.group(1), int(m.group(2))
    if "s200_wn" in init:
        return "ppo_s", 200
    return None, 0

runs, offset = {}, {}
order = ["ppo_a", "ppo_b", "ppo_c", "ppo_d", "ppo_e", "ppo_f", "ppo_g", "ppo_h", "ppo_i", "ppo_k", "ppo_s", "ppo_t", "ppo_w"]
for name in order:
    d = f"{ROOT}/experiments/runs/{name}"
    cfg = json.load(open(f"{d}/config.json"))
    rows = run_rows(name)
    par, it0 = parent(cfg)
    base = 0
    if par:
        pg = runs[par]["cum"]
        base = offset[par] + (pg[it0 - 1] if it0 - 1 < len(pg) else pg[-1])
    offset[name] = base
    start = os.stat(f"{d}/config.json").st_birthtime
    end = os.stat(f"{d}/metrics.jsonl").st_mtime
    cum, g = [], 0
    for r in rows:
        g += r["selfplay"]["games"]
        cum.append(g)
    pts = []
    for i, r in enumerate(rows):
        e = r.get("eval")
        if not e:
            continue
        def wr(k):
            for kk, v in e.items():
                if kk == k:
                    return v["wr"]
            return None
        nets = {kk: v["wr"] for kk, v in e.items() if kk.startswith("net:")}
        pts.append({"it": i + 1, "games": base + cum[i], "h": hours(start + (end - start) * (i + 1) / len(rows)),
                    "smart": wr("smart"), "greedy": wr("greedy"), "random": wr("random"),
                    "net": next(iter(nets.values()), None)})
    runs[name] = {"cum": cum, "parent": par, "parent_it": it0, "start_h": hours(start), "end_h": hours(end),
                  "games": cum[-1] if cum else 0, "pool": cfg.get("pool"), "hidden": cfg.get("hidden"),
                  "depth": cfg.get("depth"), "points": pts}
for r in runs.values():
    del r["cum"]

dumps = []
for f in glob.glob(f"{ROOT}/experiments/dumps/*.csv"):
    base = os.path.basename(f)[:-4]
    tag, rest = base.split("__", 1)
    opp = next((o for o in ("smart", "greedy", "random") if rest.endswith("." + o)), None)
    if opp is None:
        opp = "net" if ".net_" in rest else None
    if opp is None:
        continue
    w = [int(l.split(",")[2]) for l in open(f) if l.strip()]
    if not w:
        continue
    dumps.append({"h": hours(os.stat(f).st_mtime), "tag": tag, "kind": "search" if rest.startswith("search") else "net",
                  "opp": opp, "n": len(w), "wr": round(sum(w) / len(w), 4)})
dumps.sort(key=lambda d: d["h"])

tune = [json.loads(l) for l in open(f"{ROOT}/experiments/smart_v2/tune.jsonl")]
# tune.jsonl holds round 1 (equal weights, 3000 deals) then round 2 (net x2, 2000 deals): keep round 1.
cut = next(i for i, t in enumerate(tune) if i and t["wr"] == [0.1695, 0.4263, 0.5961])
tune = [{"i": i, "obj": round(t["obj"], 4), "wr": t["wr"]} for i, t in enumerate(tune[:cut])]

out = {"runs": runs, "dumps": dumps, "tune": tune}
json.dump(out, open(f"{ROOT}/experiments/report/data.json", "w"), separators=(",", ":"))
tpl = open(f"{ROOT}/experiments/report/template.html").read()
open(f"{ROOT}/experiments/report/index.html", "w").write(tpl.replace("__DATA__", json.dumps(out, separators=(",", ":"))))
print("runs", {k: (len(v["points"]), v["games"]) for k, v in runs.items()})
print("dumps", len(dumps), "tune", len(tune), "bytes", os.path.getsize(f"{ROOT}/experiments/report/data.json"))
