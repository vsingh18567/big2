from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from big2.training.big2_v2.metadata import MoveMetadata, MoveMetadataTable
from big2.training.big2_v2.model import OBS_FREE_LEAD

OBS_OWN_HAND_START = 0
OBS_OWN_HAND_END = 52
OBS_CARDS_REMAINING_START = 120
OBS_PASSED_START = 124
OBS_FIRST_TURN = 129

RANK_NAMES = ["3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A", "2"]
SUIT_NAMES = ["D", "C", "H", "S"]
KIND_NAMES = {
    0: "Pass",
    1: "Single",
    2: "Pair",
    3: "Triple",
    4: "Straight",
    5: "Flush",
    6: "FullHouse",
    7: "FourOfKind",
    8: "StraightFlush",
}


@dataclass(frozen=True)
class MoveOption:
    choice_id: int
    move_id: int
    kind: str
    cards: tuple[str, ...]
    is_pass: bool

    @property
    def prompt_line(self) -> str:
        if self.is_pass:
            return f"{self.choice_id}. Pass"
        return f"{self.choice_id}. {self.kind} {' '.join(self.cards)}"

    def prompt_line_with_left_count(self, hand_size: int) -> str:
        if self.is_pass:
            return f"{self.choice_id}. Pass (left={hand_size})"
        return f"{self.prompt_line} (left={hand_size - len(self.cards)})"


@dataclass(frozen=True)
class PublicAction:
    player: int
    move_id: int
    kind: str
    cards: tuple[str, ...]
    is_pass: bool

    @property
    def display(self) -> str:
        if self.is_pass:
            return f"P{self.player}: Pass"
        return f"P{self.player}: {self.kind} {' '.join(self.cards)}"


def card_name(card: int) -> str:
    return f"{RANK_NAMES[card // 4]}{SUIT_NAMES[card % 4]}"


def cards_from_mask(mask: int) -> tuple[int, ...]:
    return tuple(card for card in range(52) if mask & (1 << card))


def move_cards(meta: MoveMetadata) -> tuple[str, ...]:
    return tuple(card_name(card) for card in cards_from_mask(meta.mask))


def format_move_option(choice_id: int, move_id: int, metadata: MoveMetadataTable) -> MoveOption:
    meta = metadata.get(move_id)
    return MoveOption(
        choice_id=choice_id,
        move_id=move_id,
        kind=KIND_NAMES.get(meta.kind, f"Kind{meta.kind}"),
        cards=move_cards(meta),
        is_pass=meta.is_pass,
    )


def format_public_action(player: int, move_id: int, metadata: MoveMetadataTable) -> PublicAction:
    meta = metadata.get(move_id)
    return PublicAction(
        player=player,
        move_id=move_id,
        kind=KIND_NAMES.get(meta.kind, f"Kind{meta.kind}"),
        cards=move_cards(meta),
        is_pass=meta.is_pass,
    )


def legal_options(
    candidate_ids_row: torch.Tensor,
    candidate_mask_row: torch.Tensor,
    metadata: MoveMetadataTable,
) -> list[MoveOption]:
    options: list[MoveOption] = []
    valid_slots = torch.nonzero(candidate_mask_row, as_tuple=False).flatten().tolist()
    for choice_id, slot in enumerate(valid_slots, start=1):
        move_id = int(candidate_ids_row[int(slot)].item())
        options.append(format_move_option(choice_id, move_id, metadata))
    return options


def build_prompt(
    *,
    seat: int,
    obs_row: torch.Tensor,
    options: list[MoveOption],
    history: list[PublicAction],
    recent_history_limit: int,
) -> str:
    hand = _hand_from_obs(obs_row)
    counts = _relative_counts_by_absolute_seat(seat, obs_row)
    passed = _relative_passed_by_absolute_seat(seat, obs_row)
    current_trick = "none" if _flag(obs_row, OBS_FREE_LEAD) else _current_trick(history)
    played_by_player = _played_by_player(history)
    recent = history[-recent_history_limit:] if recent_history_limit else []
    hand_size = len(hand)

    lines = [
        f"You are seat P{seat}.",
        f"Your hand ({hand_size}): {_format_cards(hand)}",
        "Cards remaining: " + ", ".join(f"P{player}={counts[player]}" for player in range(4)),
        f"Threats: {_format_threats(seat, counts)}",
        f"Passed: {_format_passed(passed)}",
        f"Mode: {'lead' if _flag(obs_row, OBS_FREE_LEAD) else 'respond'}",
        f"First turn: {'yes; play must include 3D' if _flag(obs_row, OBS_FIRST_TURN) else 'no'}",
        f"Current trick: {current_trick}",
        "Played cards: "
        + " | ".join(
            f"P{player}: {_format_cards(played_by_player[player])}" for player in range(4)
        ),
    ]
    lines.append("Recent actions:")
    if recent:
        lines.extend(f"  {action.display}" for action in recent)
    else:
        lines.append("  none")
    lines.append("Legal moves: (left=hand size after move)")
    lines.extend(option.prompt_line_with_left_count(hand_size) for option in options)
    lines.extend(
        [
            "",
            'Reply JSON only: {"choice_id": <number>}',
        ]
    )
    return "\n".join(lines)


def system_prompt() -> str:
    return "\n".join(
        [
            "You play Big 2. Goal: empty your hand first.",
            "Card order low-high: ranks 3 4 5 6 7 8 9 T J Q K A 2; suits D C H S.",
            "First play must include 3D.",
            "Legal moves are already filtered. On response, pass or beat the current trick; on lead, set the trick.",
            "Five-card order: Straight < Flush < FullHouse < FourOfKind < StraightFlush.",
            "Choose a listed choice_id. Prefer going out, shedding more cards, and the lowest adequate winning move; conserve 2s/bombs unless needed to win, keep control, or stop a low-card opponent.",
            'Return JSON only: {"choice_id": number}.',
        ]
    )


def public_state_for_log(
    *,
    seat: int,
    obs_row: torch.Tensor,
    options: list[MoveOption],
    history: list[PublicAction],
    recent_history_limit: int,
) -> dict[str, Any]:
    counts = _relative_counts_by_absolute_seat(seat, obs_row)
    passed = _relative_passed_by_absolute_seat(seat, obs_row)
    played = _played_by_player(history)
    recent = history[-recent_history_limit:] if recent_history_limit else []
    return {
        "seat": seat,
        "hand": _hand_from_obs(obs_row),
        "cards_remaining": counts,
        "passed": passed,
        "free_lead": _flag(obs_row, OBS_FREE_LEAD),
        "first_turn": _flag(obs_row, OBS_FIRST_TURN),
        "current_trick": "none" if _flag(obs_row, OBS_FREE_LEAD) else _current_trick(history),
        "played_cards": {str(player): played[player] for player in range(4)},
        "recent_actions": [action.display for action in recent],
        "legal_moves": [option.prompt_line for option in options],
    }


def _hand_from_obs(obs_row: torch.Tensor) -> list[str]:
    return [
        card_name(card)
        for card in range(OBS_OWN_HAND_START, OBS_OWN_HAND_END)
        if float(obs_row[card].item()) > 0.5
    ]


def _relative_counts_by_absolute_seat(seat: int, obs_row: torch.Tensor) -> dict[int, int]:
    return {
        (seat + relative) % 4: int(round(float(obs_row[OBS_CARDS_REMAINING_START + relative].item()) * 13.0))
        for relative in range(4)
    }


def _relative_passed_by_absolute_seat(seat: int, obs_row: torch.Tensor) -> dict[int, bool]:
    return {
        (seat + relative) % 4: _flag(obs_row, OBS_PASSED_START + relative)
        for relative in range(4)
    }


def _played_by_player(history: list[PublicAction]) -> dict[int, list[str]]:
    played = {player: [] for player in range(4)}
    for action in history:
        if not action.is_pass:
            played[action.player].extend(action.cards)
    return played


def _current_trick(history: list[PublicAction]) -> str:
    for action in reversed(history):
        if not action.is_pass:
            return action.display
    return "none"


def _format_cards(cards: list[str] | tuple[str, ...]) -> str:
    return " ".join(cards) if cards else "none"


def _format_passed(passed: dict[int, bool]) -> str:
    players = [f"P{player}" for player, did_pass in passed.items() if did_pass]
    return " ".join(players) if players else "none"


def _format_threats(seat: int, counts: dict[int, int]) -> str:
    threats = [
        f"P{player}={count}"
        for player, count in sorted(counts.items())
        if player != seat and count <= 2
    ]
    return " ".join(threats) if threats else "none"


def _flag(obs_row: torch.Tensor, index: int) -> bool:
    return float(obs_row[index].item()) > 0.5
