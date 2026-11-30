"""Remove games touched by infrastructure errors (OpenRouter 402 in-flight cap, network / 5xx / 429 exhaustion), so the
ladder resume re-plays them. Model errors (unparseable or out-of-range replies, refusals) are kept: they count.
Usage: python3 experiments/llm/purge.py TAG CONFIG [CONFIG ...]"""
import json, os, sys

INFRA = ('"code": 402', '"code": -1', '"code": 429', '"code": 500', '"code": 502', '"code": 503', '"code": 504', '"code": 408')
tag, configs = sys.argv[1], sys.argv[2:]
for c in configs:
    d = f"runs/llm_ladder/{tag}/{c}/"
    decs = [json.loads(l) for l in open(d + "decisions.jsonl")] if os.path.exists(d + "decisions.jsonl") else []
    bad = {(r["deal"], r["seat"]) for r in decs if any(any(x in t.get("error", "")[:40] for x in INFRA) for t in r["tries"])}
    for f in ("games.jsonl", "decisions.jsonl", "judged.jsonl"):
        if not os.path.exists(d + f):
            continue
        rows = [json.loads(l) for l in open(d + f)]
        keep = [r for r in rows if (r["deal"], r["seat"]) not in bad]
        with open(d + f, "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in keep)
        if f == "games.jsonl":
            print(f"{c:18} removed {len(rows) - len(keep):4} of {len(rows)} games")
