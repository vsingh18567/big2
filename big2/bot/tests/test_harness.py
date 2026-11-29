"""The harness adapter must rebuild public history exactly (checked against the Rust eval)."""

import json
import random
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
POLICY = ROOT / "models" / "policy.bin"
EVAL = ROOT / "big2-bot" / "target" / "release" / "eval"


@pytest.mark.skipif(not (POLICY.exists() and EVAL.exists()), reason="needs models/policy.bin and release build")
def test_harness_matches_rust_eval():
    pytest.importorskip("big2_bot")
    from big2.benchmarks.evaluate import evaluate
    from big2.bot.harness import HarnessBot

    games, seed = 48, 11
    res = evaluate(HarnessBot(f"net:{POLICY}"), opponent="smart", games=games, seed=seed)
    rng = random.Random(seed)
    sched = []
    while len(sched) < games:
        block = list(range(4))
        rng.shuffle(block)
        sched.extend(block)
    out = subprocess.run([str(EVAL), "--bot", f"net:{POLICY}", "--opp", "smart", "--seed", str(seed),
                          "--threads", "2", "--python-schedule", ",".join(map(str, sched[:games]))],
                         check=True, capture_output=True, text=True).stdout
    rust = json.loads(out)
    assert rust["wins"] == res.wins
    assert abs(rust["avg_reward"] - res.average_reward) < 1e-3


@pytest.mark.skipif(not POLICY.exists(), reason="needs models/policy.bin")
def test_search_bot_returns_legal_moves():
    pytest.importorskip("big2_bot")
    from big2.benchmarks.evaluate import evaluate
    from big2.bot.harness import HarnessBot

    spec = f"search:net={POLICY}+worlds=8+k=3+batch=8"
    res = evaluate(HarnessBot(spec), opponent="random", games=4, seed=3)  # harness validates legality
    assert res.games == 4
