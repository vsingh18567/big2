"""Adapter that plugs a `big2_bot` agent into the official benchmark harness.

The harness hands the bot only its observation row and legal candidates. The
observation contains a 16-action public history window; between two of the
bot's turns exactly three other actions happen, so the adapter can rebuild the
complete public history incrementally. Everything used is public information
plus the bot's own hand.

Usage:
    .venv/bin/python -m big2.bot.harness --spec net:models/best.bin --opponent smart --games 1000
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import numpy as np

OBS_CARDS_REMAINING_START = 120
OBS_PUBLIC_HISTORY_START = 135
PUBLIC_HISTORY_LEN = 16
SLOT_DIM = 74

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
#: Named bot configurations. "fast": network only (~0.1 ms/move). "best": rollout search (~1 s/move, all cores).
PRESETS = {
    "fast": f"net:{MODELS / 'policy.bin'}",
    "best": (f"search:net={MODELS / 'policy.bin'}+rollnet={MODELS / 'rollout.bin'}+mix={MODELS / 'opponent.bin'}"
             "+select=64+smargin=0.5+tprior=5+belief=8+bbeta=-0.25+ms=950+threads=14+batch=16+k=8+minp=0.01+lw=0.02"),
    # Previous best (before belief weighting over hidden hands was fixed and enabled).
    "best-v1": (f"search:net={MODELS / 'policy_small.bin'}+rollnet={MODELS / 'rollout.bin'}+mix={MODELS / 'opponent.bin'}"
                "+select=64+smargin=0.5+tprior=5+ms=950+threads=14+batch=16+k=8+minp=0.01+lw=0.02"),
    # Same search without the learned opponent model (opponents modelled as our own rollout policy).
    "best-noopp": (f"search:net={MODELS / 'policy.bin'}+rollnet={MODELS / 'rollout.bin'}"
                   "+ms=950+threads=14+batch=16+k=8+minp=0.01+lw=0.02"),
}


def resolve_spec(spec: str) -> str:
    return PRESETS.get(spec, spec)


class HarnessBot:
    """Callable `(batch, row, metadata) -> move_id` wrapping a Rust agent spec."""

    def __init__(self, spec: str, seed: int = 0):
        import big2_bot

        self.bot = big2_bot.Bot(resolve_spec(spec), seed)
        self.history: list[tuple[int, int]] = []
        self._mask_to_id: dict[int, int] | None = None
        self._bit_weights = (1 << np.arange(52, dtype=np.uint64)).astype(np.uint64)

    def _mask(self, bits: np.ndarray) -> int:
        return int(np.sum(self._bit_weights[bits[:52] > 0.5], dtype=np.uint64))

    def _window(self, obs: np.ndarray) -> list[tuple[int, int]]:
        out = []
        for slot in range(PUBLIC_HISTORY_LEN):
            off = OBS_PUBLIC_HISTORY_START + slot * SLOT_DIM
            if obs[off] < 0.5:
                continue
            actor = int(np.argmax(obs[off + 1 : off + 5]))
            mask = self._mask(obs[off + 5 : off + 57])
            out.append((actor, self._mask_to_id[mask]))
        return out

    def __call__(self, batch, row: int, metadata) -> int:
        if self._mask_to_id is None:
            self._mask_to_id = {m.mask: m.move_id for m in metadata.rows}
        obs = batch.obs[row]
        window = self._window(obs)
        own = [i for i, (actor, _) in enumerate(window) if actor == 0]
        if not own:
            self.history = list(window)  # new game: the window holds the whole history
        else:
            self.history.extend(window[own[-1] + 1 :])
        hand = self._mask(obs[:52])
        # Consistency check against the public card counts.
        played = [0, 0, 0, 0]
        for actor, mv in self.history:
            played[actor] += metadata.get(mv).num_cards
        counts = np.rint(obs[OBS_CARDS_REMAINING_START : OBS_CARDS_REMAINING_START + 4] * 13).astype(int)
        if any(13 - played[p] != counts[p] for p in range(4)):
            raise RuntimeError("history reconstruction out of sync with observation")
        legal = [int(x) for x in batch.candidate_ids[row, batch.candidate_mask[row]]]
        mv = int(self.bot.choose(hand, self.history, legal))
        self.history.append((0, mv))
        return mv


def main() -> None:
    from big2.benchmarks.evaluate import evaluate

    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True, help="agent spec or preset name: " + ", ".join(PRESETS))
    p.add_argument("--opponent", default="smart")
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--seed", type=int, default=123)
    a = p.parse_args()
    bot = HarnessBot(a.spec, seed=a.seed + 17)
    res = evaluate(bot, opponent=a.opponent, games=a.games, seed=a.seed)
    print(json.dumps({"spec": a.spec, **asdict(res)}))


if __name__ == "__main__":
    main()
