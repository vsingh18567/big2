"""Local API for playing Big 2 against three of our bots. Run: .venv/bin/python -m play.server"""
from __future__ import annotations

import random
from pathlib import Path

import big2_bot
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from big2.bot.harness import resolve_spec

ROOT = Path(__file__).resolve().parents[1]
BOTS = ("fast", "best", "smart_v2")
HUMAN = 0

app = FastAPI()
# The Rust objects are single-threaded: every handler is async (runs on the event-loop thread) and the
# objects are created lazily there.
_policy = None


def policy():
    global _policy
    if _policy is None:
        _policy = big2_bot.Policy(str(ROOT / "models" / "policy.bin"))
    return _policy


def cards(mv: int) -> list[int]:
    mask, _ = big2_bot.move_info(mv)
    return [c for c in range(52) if mask >> c & 1]


class Session:
    def __init__(self, bots: str):
        self.bots_key = bots
        self.game = big2_bot.Game(random.getrandbits(63))
        spec = resolve_spec(bots)
        self.bots = {p: big2_bot.Bot(spec, random.getrandbits(63)) for p in (1, 2, 3)}

    def trick(self) -> tuple[list[dict], list[dict], dict[int, str]]:
        """Plays of the current trick, the previous trick, and each player's last action in the current trick."""
        current: list[dict] = []
        previous: list[dict] = []
        last: dict[int, str] = {}
        passes = 0
        for actor, mv in self.game.history():
            if mv == 0:
                passes += 1
                last[actor] = "pass"
                if passes >= 3:
                    previous, current, last, passes = current, [], {}, 0
            else:
                current.append({"player": actor, "cards": cards(mv)})
                last[actor] = "play"
                passes = 0
        return current, previous, last

    def state(self) -> dict:
        g = self.game
        current, previous, last = self.trick()
        mine = g.turn == HUMAN and not g.done
        s = {
            "bots": self.bots_key,
            "hand": [c for c in range(52) if g.hand(HUMAN) >> c & 1],
            "counts": g.counts(),
            "turn": g.turn,
            "done": g.done,
            "winner": g.winner,
            "trick": current,
            "previousTrick": previous,
            "lastAction": {str(k): v for k, v in last.items()},
            "leading": g.last_move is None,
            "legal": [{"id": m, "cards": cards(m)} for m in g.legal()] if mine else [],
            "probs": None,
            "hands": None,
        }
        if mine:
            ps, _ = policy().probs(g)
            s["probs"] = {"moves": [{"id": m, "cards": cards(m), "p": p} for m, p in ps[:6]]}
        if g.done:
            s["hands"] = [[c for c in range(52) if g.hand(p) >> c & 1] for p in range(4)]
        return s


session: Session | None = None


def current() -> Session:
    global session
    if session is None:
        session = Session("fast")
    return session


class NewGame(BaseModel):
    bots: str = "fast"


class Play(BaseModel):
    move: int


@app.get("/api/state")
async def get_state():
    return current().state()


@app.post("/api/new")
async def new_game(req: NewGame):
    global session
    if req.bots not in BOTS:
        raise HTTPException(400, "unknown bots")
    session = Session(req.bots)
    return session.state()


@app.post("/api/step")
async def bot_step():
    session = current()
    g = session.game
    if g.done or g.turn == HUMAN:
        raise HTTPException(409, "not a bot's turn")
    g.step(session.bots[g.turn].act(g))
    return session.state()


@app.post("/api/play")
async def play(req: Play):
    session = current()
    g = session.game
    if g.done or g.turn != HUMAN:
        raise HTTPException(409, "not your turn")
    if req.move not in g.legal():
        raise HTTPException(400, "illegal move")
    g.step(req.move)
    return session.state()


dist = Path(__file__).parent / "web" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)
