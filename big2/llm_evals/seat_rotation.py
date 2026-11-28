from __future__ import annotations

import random


def shuffled_balanced_seats(*, games: int, seed: int) -> list[int]:
    """Return a seeded schedule where each full four-game block uses every seat once."""

    rng = random.Random(seed)
    seats: list[int] = []
    while len(seats) < games:
        block = [0, 1, 2, 3]
        rng.shuffle(block)
        seats.extend(block)
    return seats[:games]

