"""Run a bot against three fixed opponents without assuming any bot architecture."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Literal

from big2.benchmarks.env_adapter import RustBatch, RustVecEnvAdapter
from big2.benchmarks.metadata import MoveMetadataTable
from big2.benchmarks.opponents import greedy_slot, random_slot, smart_slot

Opponent = Literal["random", "greedy", "smart"]
MoveSelector = Callable[[RustBatch, int, MoveMetadataTable], int]


def fixed_opponent(name: Opponent, rng: random.Random) -> MoveSelector:
    """Return a selector of legal global move IDs (not candidate slots)."""
    if name not in ("random", "greedy", "smart"):
        raise ValueError(f"Unknown opponent: {name}")

    def select(batch: RustBatch, row: int, metadata: MoveMetadataTable) -> int:
        ids, mask = batch.candidate_ids[row], batch.candidate_mask[row]
        if name == "random":
            slot = random_slot(mask, rng)
        elif name == "greedy":
            slot = greedy_slot(ids, mask, metadata)
        else:
            slot = smart_slot(batch.obs[row], ids, mask, metadata)
        return int(ids[slot])

    return select


@dataclass(frozen=True)
class EvalResult:
    opponent: Opponent
    seed: int
    games: int
    wins: int
    win_rate: float
    win_rate_ci95_low: float
    win_rate_ci95_high: float
    average_reward: float
    games_by_seat: tuple[int, ...]
    wins_by_seat: tuple[int, ...]


def evaluate(bot: MoveSelector, *, opponent: Opponent, games: int, seed: int, max_candidates: int = 2048) -> EvalResult:
    """Play seeded games with a balanced rotation of the evaluated bot's seat.

    The callback receives only the acting player's observation and legal moves.
    Rust validates every chosen move. No training code is needed.
    """
    if games < 1:
        raise ValueError("games must be positive")
    env = RustVecEnvAdapter(num_envs=1, seed=seed, max_candidates=max_candidates)
    select_opponent = fixed_opponent(opponent, random.Random(seed))
    seat_rng = random.Random(seed)
    schedule: list[int] = []
    while len(schedule) < games:
        block = list(range(4))
        seat_rng.shuffle(block)
        schedule.extend(block)

    wins_by_seat = [0] * 4
    games_by_seat = [0] * 4
    rewards = []
    for seat in schedule[:games]:
        batch = env.reset()
        while not batch.done[0]:
            if batch.truncated_candidate_lists:
                raise RuntimeError("Candidate list truncated; increase max_candidates")
            selector = bot if batch.current_player[0] == seat else select_opponent
            move_id = selector(batch, 0, env.metadata)
            if move_id not in batch.candidate_ids[0, batch.candidate_mask[0]]:
                raise ValueError(f"Selector returned illegal move ID: {move_id}")
            batch = env.step([move_id])
        reward = float(batch.final_rewards[0, seat])
        rewards.append(reward)
        games_by_seat[seat] += 1
        wins_by_seat[seat] += int(reward > 0)

    wins = sum(wins_by_seat)
    rate = wins / games
    z = 1.96
    denominator = 1 + z * z / games
    center = (rate + z * z / (2 * games)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / games + z * z / (4 * games * games)) / denominator
    return EvalResult(
        opponent,
        seed,
        games,
        wins,
        rate,
        max(0.0, center - margin),
        min(1.0, center + margin),
        sum(rewards) / games,
        tuple(games_by_seat),
        tuple(wins_by_seat),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot", choices=["random", "greedy", "smart"], default="smart")
    parser.add_argument("--opponent", choices=["random", "greedy", "smart"], default="greedy")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    bot = fixed_opponent(args.bot, random.Random(args.seed + 1))
    result = evaluate(bot, opponent=args.opponent, games=args.games, seed=args.seed)
    print(json.dumps({"bot": args.bot, **asdict(result)}, indent=2))


if __name__ == "__main__":
    main()
