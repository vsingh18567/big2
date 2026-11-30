"""Summarise the LLM ladder: win rates, cost, speed and per-move review for every configuration.
Usage: python3 experiments/llm/analyze.py [TAG ...]  -> prints a table and writes runs/llm_ladder/<tag>/summary.json"""
import glob, json, math, os, statistics as st, sys

GROUP = {"bot": "our bots", "chat": "LLM", "decision": "decision model"}


def wilson(w, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - m), min(1.0, c + m))


def summarise(tag):
    rows = []
    for d in sorted(glob.glob(f"runs/llm_ladder/{tag}/*/")):
        name = os.path.basename(d.rstrip("/"))
        if not os.path.exists(d + "games.jsonl"):
            continue
        games = [json.loads(l) for l in open(d + "games.jsonl")]
        if not games:
            continue
        n, w = len(games), sum(g["won"] for g in games)
        kind = "bot" if name.startswith("bot_") else None
        decs = [json.loads(l) for l in open(d + "decisions.jsonl")] if os.path.exists(d + "decisions.jsonl") else []
        if decs:
            kind = decs[0]["kind"]
        tries = [t for r in decs for t in r["tries"]]
        judged = [json.loads(l) for l in open(d + "judged.jsonl")] if os.path.exists(d + "judged.jsonl") else []
        lo, hi = wilson(w, n)
        r = {"name": name, "kind": kind or "bot", "model": games[0].get("model"), "effort": games[0].get("effort"),
             "games": n, "wins": w, "win_rate": w / n, "ci95": [round(lo, 4), round(hi, 4)],
             "cost": sum(g["cost"] for g in games), "cost_per_game": sum(g["cost"] for g in games) / n,
             "decisions": sum(g["decisions"] for g in games), "fallbacks": sum(g["fallbacks"] for g in games),
             "invalid": sum(g["invalid"] for g in games)}
        if tries:
            r["sec_per_move"] = st.median(t["latency"] for t in tries if t.get("latency") is not None)
            r["prompt_tokens"] = st.mean(t.get("prompt_tokens") or 0 for t in tries)
            r["reasoning_tokens"] = st.mean(t.get("reasoning_tokens") or 0 for t in tries)
        if judged:
            k = len(judged)
            r["judged"] = k
            r["agree"] = sum(j["agree"] for j in judged) / k
            r["regret"] = sum(j["regret"] for j in judged) / k
            r["regret_se"] = st.pstdev(j["regret"] for j in judged) / math.sqrt(k)
            for lab, sel in (("lead", True), ("respond", False)):
                js = [j for j in judged if j["leading"] == sel]
                if js:
                    r[f"regret_{lab}"] = sum(j["regret"] for j in js) / len(js)
                    r[f"agree_{lab}"] = sum(j["agree"] for j in js) / len(js)
            r["net_top1"] = sum(j["prior_rank"] == 0 for j in judged) / k
            r["blunder_rate"] = sum(j["regret"] > 0.10 for j in judged) / k
        rows.append(r)
    rows.sort(key=lambda r: -r["win_rate"])
    json.dump(rows, open(f"runs/llm_ladder/{tag}/summary.json", "w"), indent=1)
    print(f"\n== {tag}: one seat vs 3x {'our net' if tag == 'net' else 'smart'}")
    print(f"{'config':18} {'games':>5} {'win':>6} {'95% CI':>13} {'$/game':>8} {'s/move':>6} {'agree':>6} {'regret':>7} {'blunder':>7} {'net top1':>8}")
    for r in rows:
        print(f"{r['name']:18} {r['games']:5} {r['win_rate']:6.3f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] "
              f"{r['cost_per_game']:8.4f} {r.get('sec_per_move', 0):6.1f} {r.get('agree', float('nan')):6.3f} "
              f"{r.get('regret', float('nan')):7.4f} {r.get('blunder_rate', float('nan')):7.3f} {r.get('net_top1', float('nan')):8.3f}")


for tag in sys.argv[1:] or ["net", "smart"]:
    summarise(tag)
