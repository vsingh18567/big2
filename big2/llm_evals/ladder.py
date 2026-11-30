"""LLM and decision-model ladder on the Rust engine.

One model seat vs three copies of a fixed bot (default `smart`). Every configuration plays the same deals: deal i is
played four times with the model in each seat, so results are paired across models and with our own bots.
Chat models get the rules as a system prompt and the public state plus a numbered list of every legal move, and
reply {"choice_id": n}. Decision models (OpenRouter Decisions API) get the same text as `state` and one `choice`
question whose options are the legal moves. Invalid or refused answers get one retry, then fall back to the greedy
move; fallbacks are counted. Spend is tracked from OpenRouter's reported cost and capped per run and in total.

Usage:
  .venv/bin/python -m big2.llm_evals.ladder --plan experiments/llm/plan.json [--smoke] [--only NAME,...]
  .venv/bin/python -m big2.llm_evals.ladder --bots smart,greedy,smart_v2,fast --deals 125   # our bots, same deals
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import big2_bot

from big2.bot.harness import resolve_spec
from big2.llm_evals.openrouter_player import _openrouter_api_key, parse_move_response

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "llm_ladder"
DEAL_SEED0 = 77_000
RANKS, SUITS = "3456789TJQKA2", "DCHS"
KINDS = {1: "Single", 2: "Pair", 3: "Triple", 4: "Straight", 5: "Flush", 6: "Full house", 7: "Four of a kind",
         8: "Straight flush"}
NAMES = ["You", "Left", "Across", "Right"]  # relative to the model's seat; Left plays right after you
EFFORT_MAX_TOKENS = {"none": 2000, "minimal": 4000, "low": 8000, "medium": 8000, "high": 16000}

RULES = """You are playing Big 2, a 4-player card game. The first player to get rid of all their cards wins; only winning counts.

Cards: ranks low to high 3 4 5 6 7 8 9 T J Q K A 2; suits low to high D C H S (diamonds, clubs, hearts, spades). A card is rank then suit, e.g. TH = ten of hearts. 3D is the lowest card and 2S the highest.
Combinations: single, pair, triple, or a five-card hand. Five-card hands rank Straight < Flush < Full house < Four of a kind (with any fifth card) < Straight flush; a higher category beats any lower one.
Straights are five consecutive ranks; 2s cannot be in a straight and ranks do not wrap (lowest 3-4-5-6-7, highest T-J-Q-K-A).
Comparing the same type: singles by rank, then suit. Pairs by rank, then the higher suit in the pair. Triples, full houses and four of a kinds by the rank of the three or four matching cards. Straights and straight flushes by their highest card (rank, then suit). Flushes by highest rank, then next highest and so on, then suit.
Play: the holder of 3D starts and the first play must include 3D. Play passes to the left. When leading you may play any combination. Otherwise you must play the same number of cards that beats the last play, or pass. Passing does not lock you out: you may play again later in the same trick if someone else plays. When the other three players pass in a row, the last player to play leads a new trick.
Each turn you see the public state and a list of every legal move."""

CHAT_FORMAT = 'Reply with JSON only: {"choice_id": <number of your chosen move>}.'
MOVE_SCHEMA = {"type": "json_schema", "json_schema": {"name": "big2_move", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "properties": {"choice_id": {"type": "integer"}},
    "required": ["choice_id"]}}}


def card(c: int) -> str:
    return RANKS[c >> 2] + SUITS[c & 3]


def move_cards(mv: int) -> list[int]:
    mask, _ = big2_bot.move_info(mv)
    return [c for c in range(52) if mask >> c & 1]


def move_text(mv: int) -> str:
    if mv == 0:
        return "Pass"
    _, kind = big2_bot.move_info(mv)
    return f"{KINDS[kind]} {' '.join(card(c) for c in move_cards(mv))}"


def state_text(game, seat: int, legal: list[int]) -> str:
    rel = lambda p: NAMES[(p - seat) % 4]
    hand = [c for c in range(52) if game.hand(seat) >> c & 1]
    counts = game.counts()
    played: set[int] = set()
    tricks: list[list[str]] = [[]]
    passes, last_actor = 0, None
    for actor, mv in game.history():
        if mv == 0:
            tricks[-1].append(f"{rel(actor)} pass")
            passes += 1
            if passes >= 3:
                tricks.append([])
                passes = 0
        else:
            tricks[-1].append(f"{rel(actor)} {move_text(mv)}")
            played.update(move_cards(mv))
            passes, last_actor = 0, actor
    lines = [f"Your hand ({len(hand)} cards): {' '.join(card(c) for c in hand)}",
             "Cards left: " + ", ".join(f"{rel(p)} {counts[p]}" for p in [(seat + i) % 4 for i in range(1, 4)]),
             "Turn order: You, Left, Across, Right."]
    if game.last_move is None:
        lines.append("Current trick: you lead." + (" This is the first play: it must include 3D." if not played else ""))
    else:
        lines.append(f"Current trick: {rel(last_actor)} played {move_text(game.last_move)}; you must beat it or pass.")
    lines.append("History, one line per trick:")
    done = [t for t in tricks if t]
    lines += [f"  {i + 1}. " + ", ".join(t) for i, t in enumerate(done)] or ["  none"]
    unseen = [c for c in range(52) if c not in played and not game.hand(seat) >> c & 1]
    lines.append(f"Unseen cards (held by the other three players): {' '.join(card(c) for c in unseen)}")
    lines.append("Legal moves:")
    lines += [f"  {i + 1}. {move_text(m)}" + (f" (leaves {len(hand) - len(move_cards(m))})" if m else "")
              for i, m in enumerate(legal)]
    return "\n".join(lines)


def ordered_legal(game) -> list[int]:
    """Pass first, then by number of cards, then by strength (engine key order within a size)."""
    legal = game.legal()
    return sorted(legal, key=lambda m: (m != 0, len(move_cards(m)) if m else 0, m))


# ---------------------------------------------------------------- API clients

class Budget:
    def __init__(self, total_cap: float, spent: float = 0.0):
        self.cap, self.spent, self.lock = total_cap, spent, threading.Lock()

    def add(self, x: float) -> None:
        with self.lock:
            self.spent += x

    def left(self) -> float:
        with self.lock:
            return self.cap - self.spent


def post(url: str, payload: dict, timeout: float = 300) -> dict:
    """POST with retries on rate limits / transient errors (not counted as invalid answers)."""
    import urllib.request
    key = _openrouter_api_key()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    budget_waits = 0
    attempt = 0
    while attempt < 6:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code == 402 and "in_flight" in body and budget_waits < 15:
                # OpenRouter's in-flight reservation cap: wait for running requests to settle, then retry.
                budget_waits += 1
                time.sleep(float(e.headers.get("Retry-After") or 120) * (0.5 + random.random()))
                continue
            if e.code in (408, 429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(min(60, 2 ** attempt + random.random()))
                attempt += 1
                continue
            return {"error": {"code": e.code, "message": body[:2000]}}
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 5:
                time.sleep(min(60, 2 ** attempt + random.random()))
                attempt += 1
                continue
            return {"error": {"code": -1, "message": str(e)}}
    return {"error": {"code": -1, "message": "retries exhausted"}}


def ask_chat(cfg: dict, state: str, n: int, feedback: str | None) -> dict:
    effort = cfg.get("effort", "none")
    msgs = [{"role": "system", "content": RULES + "\n" + CHAT_FORMAT}, {"role": "user", "content": state}]
    if feedback:
        msgs.append({"role": "user", "content": feedback})
    payload: dict[str, Any] = {"model": cfg["model"], "messages": msgs, "usage": {"include": True},
                               "max_tokens": cfg.get("max_tokens", EFFORT_MAX_TOKENS[effort]),
                               "reasoning": {"effort": effort, "exclude": False}}
    if cfg.get("structured", True):
        payload["response_format"] = MOVE_SCHEMA
    t0 = time.time()
    r = post("https://openrouter.ai/api/v1/chat/completions", payload)
    out = {"t_start": round(t0, 3), "latency": round(time.time() - t0, 3), "routed": r.get("model"),
           "provider": r.get("provider"), "response_id": r.get("id"), "usage": r.get("usage"), "feedback": feedback}
    u = r.get("usage") or {}
    out.update(cost=float(u.get("cost") or 0), prompt_tokens=u.get("prompt_tokens"),
               completion_tokens=u.get("completion_tokens"),
               reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"))
    if "error" in r:
        return {**out, "error": json.dumps(r["error"])[:600]}
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    raw = str(msg.get("content") or "").strip()
    out.update(raw=raw, finish=ch.get("finish_reason"), native_finish=ch.get("native_finish_reason"),
               reasoning_text=msg.get("reasoning"),
               reasoning_details=msg.get("reasoning_details") if not msg.get("reasoning") else None)
    try:
        cid = parse_move_response(raw).choice_id
        if not 1 <= cid <= n:
            return {**out, "error": f"choice_id {cid} out of range 1..{n}"}
        return {**out, "index": cid - 1}
    except Exception as e:
        return {**out, "error": f"unparseable reply ({e.__class__.__name__})"}


def ask_decision(cfg: dict, state: str, legal: list[int]) -> dict:
    criteria = {f"m{i + 1}": move_text(m) for i, m in enumerate(legal)}
    payload = {"model": cfg["model"], "state": RULES + "\n\n" + state,
               "questions": {"move": {"type": "choice", "criteria": criteria,
                                      "instructions": "Which legal move gives you the best chance of winning this game?"}}}
    t0 = time.time()
    r = post("https://openrouter.ai/api/alpha/decisions", payload)
    u = r.get("usage") or {}
    out = {"t_start": round(t0, 3), "latency": round(time.time() - t0, 3), "routed": r.get("model"),
           "provider": r.get("provider"), "response_id": r.get("id"), "usage": u,
           "cost": float(u.get("cost") or 0), "prompt_tokens": u.get("input_tokens"), "completion_tokens": u.get("output_tokens")}
    if "error" in r:
        return {**out, "error": json.dumps(r["error"])[:600]}
    a = (r.get("answers") or {}).get("move") or {}
    if a.get("type") != "choice" or a.get("choice") not in criteria:
        return {**out, "error": f"no valid choice ({a.get('type')})", "raw": json.dumps(a)}
    probs = a.get("probabilities") or {}
    out["probs"] = [float(probs.get(f"m{i + 1}", 0.0)) for i in range(len(legal))]
    out["confidence"] = a.get("confidence")
    out["raw"] = a.get("choice")
    return {**out, "index": int(a["choice"][1:]) - 1}


# ---------------------------------------------------------------- games

def play_game(cfg: dict, deal: int, seat: int, opp: str, budget: Budget, rec: list[dict]) -> dict:
    game = big2_bot.Game(DEAL_SEED0 + deal)
    opp_bots = {p: big2_bot.Bot(resolve_spec(opp), DEAL_SEED0 + deal) for p in range(4) if p != seat}
    greedy = big2_bot.Bot("greedy", 0)
    own = big2_bot.Bot(resolve_spec(cfg["bot"]), DEAL_SEED0 + deal) if cfg.get("bot") else None
    g = {"config": cfg["name"], "model": cfg.get("model") or cfg.get("bot"), "effort": cfg.get("effort"),
         "opponent": opp, "deal": deal, "deal_seed": DEAL_SEED0 + deal, "seat": seat, "decisions": 0, "fallbacks": 0,
         "invalid": 0, "cost": 0.0, "api_calls": 0, "llm_seconds": 0.0, "t_start": round(time.time(), 3)}
    while not game.done:
        p = game.turn
        if p != seat:
            game.step(opp_bots[p].act(game))
            continue
        legal = ordered_legal(game)
        if len(legal) == 1:
            game.step(legal[0])
            continue
        hist_len = len(game.history())
        if own is not None:
            mv = own.act(game)
            game.step(mv)
            g["decisions"] += 1
            continue
        state = state_text(game, seat, legal)
        t_dec = time.time()
        tries, d = [], None
        for attempt in range(2):
            feedback = None if attempt == 0 else (f"Your previous reply was invalid ({tries[-1].get('error')}). "
                                                    + CHAT_FORMAT)
            d = ask_chat(cfg, state, len(legal), feedback) if cfg["kind"] == "chat" else ask_decision(cfg, state, legal)
            budget.add(d.get("cost", 0.0))
            g["cost"] += d.get("cost", 0.0)
            g["api_calls"] += 1
            g["llm_seconds"] += d.get("latency", 0.0)
            tries.append(d)
            if "index" in d:
                break
            g["invalid"] += 1
        fallback = "index" not in d
        mv = greedy.act(game) if fallback else legal[d["index"]]
        g["fallbacks"] += fallback
        g["decisions"] += 1
        rec.append({"config": cfg["name"], "model": cfg.get("model"), "effort": cfg.get("effort"), "kind": cfg["kind"],
                    "opponent": opp, "deal": deal, "deal_seed": DEAL_SEED0 + deal, "seat": seat, "hist_len": hist_len,
                    "cards_left": game.counts(), "leading": game.last_move is None,
                    "legal": legal, "legal_text": [move_text(m) for m in legal], "move": mv, "move_text": move_text(mv),
                    "choice_index": legal.index(mv), "fallback": fallback, "n_tries": len(tries),
                    "decision_seconds": round(time.time() - t_dec, 3), "cost": sum(t.get("cost", 0.0) for t in tries),
                    "prompt": state, "tries": tries})
        game.step(mv)
    g["winner"] = game.winner
    g["won"] = game.winner == seat
    g["final_counts"] = game.counts()
    g["history"] = game.history()
    g["turns"] = len(g["history"])
    g["t_end"] = round(time.time(), 3)
    g["wall_seconds"] = round(g["t_end"] - g["t_start"], 3)
    del game, opp_bots, greedy, own  # unsendable Rust objects must drop on this thread
    return g


def run_config(cfg: dict, n_deals: int, opp: str, budget: Budget, workers: int, tag: str) -> dict:
    out = OUT / tag / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    games_f, dec_f = out / "games.jsonl", out / "decisions.jsonl"
    done = {(g["deal"], g["seat"]) for g in map(json.loads, games_f.open())} if games_f.exists() else set()
    jobs = [(d, s) for d in range(n_deals) for s in range(4) if (d, s) not in done]
    cap = cfg.get("cap", 1e9)
    spent = sum(g["cost"] for g in map(json.loads, games_f.open())) if games_f.exists() else 0.0
    lock = threading.Lock()
    state = {"spent": spent, "stopped": False}

    state.update(dec=0, fb=0, aborted=None)

    def work(job):
        d, s = job
        if state["stopped"] or budget.left() <= 0 or state["spent"] >= cap:
            state["stopped"] = True
            return
        if state["dec"] >= 24 and state["fb"] / state["dec"] > 0.2:
            state["aborted"] = f"fallback rate {state['fb']}/{state['dec']}"
            state["stopped"] = True
            return
        rec: list[dict] = []
        g = play_game(cfg, d, s, opp, budget, rec)
        with lock:
            state["spent"] += g["cost"]
            state["dec"] += g["decisions"]
            state["fb"] += g["fallbacks"]
            with dec_f.open("a") as f:
                for r in rec:
                    f.write(json.dumps(r) + "\n")
            with games_f.open("a") as f:
                f.write(json.dumps(g) + "\n")

    with ThreadPoolExecutor(max_workers=cfg.get("workers", workers)) as ex:
        list(ex.map(work, jobs))
    games = [json.loads(l) for l in games_f.open()] if games_f.exists() else []
    n = len(games)
    s = {"name": cfg["name"], "model": cfg.get("model") or cfg.get("bot"), "effort": cfg.get("effort"), "games": n,
         "wins": sum(g["won"] for g in games), "win_rate": round(sum(g["won"] for g in games) / max(n, 1), 4),
         "cost": round(sum(g["cost"] for g in games), 4), "cost_per_game": round(sum(g["cost"] for g in games) / max(n, 1), 5),
         "decisions": sum(g["decisions"] for g in games), "fallbacks": sum(g["fallbacks"] for g in games),
         "invalid": sum(g["invalid"] for g in games), "stopped": state["stopped"], "aborted": state["aborted"],
         "mean_llm_seconds_per_game": round(sum(g.get("llm_seconds", 0) for g in games) / max(n, 1), 2)}
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", help="JSON: {total_cap, opponent, runs: [{name, kind: chat|decision, model, effort, games, cap}]}")
    ap.add_argument("--bots", help="comma list of our agent specs to run on the same deals")
    ap.add_argument("--deals", type=int, default=25)
    ap.add_argument("--smoke", action="store_true", help="5 games of every run (deals 0-4, rotating seats)")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--opponent", default="smart")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.bots:
        budget = Budget(0.0)
        for b in a.bots.split(","):
            s = run_config({"name": "bot_" + b.replace(":", "_"), "kind": "bot", "bot": b}, a.deals, a.opponent,
                           Budget(1e9), a.workers, a.tag or "main")
            print(json.dumps(s), flush=True)
        return
    plan = json.loads(Path(a.plan).read_text())
    opp = plan.get("opponent", a.opponent)
    tag = a.tag or ("smoke" if a.smoke else "main")
    prior = 0.0
    for p in (OUT / tag).glob("*/games.jsonl") if (OUT / tag).exists() else []:
        prior += sum(json.loads(l)["cost"] for l in p.open())
    budget = Budget(plan["total_cap"], prior)
    only = set(filter(None, a.only.split(",")))
    runs = [c for c in plan["runs"] if not only or c["name"] in only]

    def one(cfg):
        deals = 2 if a.smoke else max(1, cfg["games"] // 4)
        c = dict(cfg)
        if a.smoke:
            c["cap"] = cfg.get("smoke_cap", 0.5)
        s = run_config(c, deals, opp, budget, a.workers, tag)
        print(json.dumps(s), flush=True)
        print(f"total spent so far: ${budget.spent:.3f} of ${budget.cap}", flush=True)

    with ThreadPoolExecutor(max_workers=plan.get("concurrent_runs", 1)) as ex:
        list(ex.map(one, runs))


if __name__ == "__main__":
    main()
