from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import torch

from big2.llm_evals.config import LLMEvalConfig, LLMModelConfig
from big2.llm_evals.openrouter_player import LLMChoice, LLMClient, OpenRouterLLMClient
from big2.llm_evals.seat_rotation import shuffled_balanced_seats
from big2.llm_evals.state_format import (
    MoveOption,
    PublicAction,
    build_prompt,
    format_public_action,
    legal_options,
    public_state_for_log,
)
from big2.training.big2_v2.diagnose_policy import load_policy_from_checkpoint
from big2.training.big2_v2.env_adapter import RustBatch, RustVecEnvAdapter
from big2.training.big2_v2.metadata import MoveMetadataTable
from big2.training.big2_v2.model import Big2V2ActorCritic
from big2.training.big2_v2.opponents import greedy_key, valid_slots

OpponentSelector = Callable[[RustBatch, int, MoveMetadataTable], int]
ClientFactory = Callable[[LLMModelConfig], LLMClient]


@dataclass
class GameResult:
    game_index: int
    seed: int
    llm_seat: int
    winner: int
    llm_won: bool
    turns: int
    invalid_responses: int
    retries: int
    fallback_moves: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    llm_messages: int = 0
    llm_latency_seconds: float = 0.0


@dataclass
class ModelEvalResult:
    model_name: str
    games: int
    wins: int
    win_rate: float
    invalid_responses: int
    retries: int
    fallback_moves: int
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    total_cost: float
    average_cost_per_game: float
    average_turns: float
    llm_messages: int
    average_latency_per_message: float
    parallelism: int
    seat_breakdown: dict[str, dict[str, int | float]]
    transcript_path: str
    summary_path: str
    game_results: list[GameResult] = field(repr=False)


class LLMMatchRunner:
    def __init__(
        self,
        *,
        config: LLMEvalConfig,
        client_factory: ClientFactory | None = None,
        opponent_selector: OpponentSelector | None = None,
        policy: Big2V2ActorCritic | None = None,
    ):
        self.config = config
        self.client_factory = client_factory or OpenRouterLLMClient
        self.opponent_selector = opponent_selector
        self.policy = policy
        self._policy_lock = Lock()

    def run_all(self) -> list[ModelEvalResult]:
        return [self.run_model(model_config) for model_config in self.config.models]

    def run_model(self, model_config: LLMModelConfig) -> ModelEvalResult:
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        transcript_path = output_dir / f"{_safe_name(model_config.name)}_transcript.jsonl"
        summary_path = output_dir / f"{_safe_name(model_config.name)}_summary.json"
        if transcript_path.exists():
            transcript_path.unlink()

        policy = self.policy or self._load_policy()
        schedule = shuffled_balanced_seats(games=self.config.games_per_model, seed=self.config.seed)
        parallelism = min(self.config.parallelism, len(schedule))

        game_results: list[GameResult] = []
        transcript_lock = Lock()
        with transcript_path.open("a") as transcript:
            with ThreadPoolExecutor(max_workers=parallelism) as executor:
                futures = [
                    executor.submit(
                        self._run_game,
                        model_config=model_config,
                        client=self.client_factory(model_config),
                        policy=policy,
                        game_index=game_index,
                        game_seed=self.config.seed + game_index,
                        llm_seat=llm_seat,
                        transcript=transcript,
                        transcript_lock=transcript_lock,
                    )
                    for game_index, llm_seat in enumerate(schedule)
                ]
                for future in as_completed(futures):
                    game_results.append(future.result())

        game_results.sort(key=lambda result: result.game_index)

        summary = _summarize(
            model_name=model_config.name,
            results=game_results,
            parallelism=self.config.parallelism,
            transcript_path=transcript_path,
            summary_path=summary_path,
        )
        summary_path.write_text(json.dumps(_summary_json(summary), indent=2) + "\n")
        return summary

    def _load_policy(self) -> Big2V2ActorCritic:
        policy, _config = load_policy_from_checkpoint(
            checkpoint=Path(self.config.checkpoint),
            device=self.config.device,
            max_candidates=self.config.max_candidates,
            num_envs=1,
            seed=self.config.seed,
        )
        policy.eval()
        return policy

    @torch.no_grad()
    def _run_game(
        self,
        *,
        model_config: LLMModelConfig,
        client: LLMClient,
        policy: Big2V2ActorCritic,
        game_index: int,
        game_seed: int,
        llm_seat: int,
        transcript: Any,
        transcript_lock: Lock,
    ) -> GameResult:
        env = RustVecEnvAdapter(
            num_envs=1,
            seed=game_seed,
            max_candidates=self.config.max_candidates,
            device=self.config.device,
        )
        batch = env.reset()
        history: list[PublicAction] = []
        turns = 0
        invalid_responses = 0
        retries = 0
        fallback_moves = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        cost = 0.0
        llm_messages = 0
        llm_latency_seconds = 0.0

        while not bool(batch.done[0].item()):
            if not bool(batch.candidate_mask[0].any().item()):
                raise RuntimeError("Rust env produced a nonterminal row with no legal candidates")
            if batch.truncated_candidate_lists:
                raise RuntimeError("Candidate list was truncated; refusing to hide legal moves from LLM eval")

            current_player = int(batch.current_player[0].item())
            if current_player == llm_seat:
                decision = self._choose_llm_move(
                    model_config=model_config,
                    client=client,
                    batch=batch,
                    env=env,
                    game_index=game_index,
                    game_seed=game_seed,
                    llm_seat=llm_seat,
                    history=history,
                )
                move_id = decision["move_id"]
                invalid_responses += int(decision["invalid_response"])
                retries += int(decision["retries"])
                fallback_moves += int(decision["fallback"])
                prompt_tokens += int(decision["prompt_tokens"])
                completion_tokens += int(decision["completion_tokens"])
                total_tokens += int(decision["total_tokens"])
                cost += float(decision["cost"])
                llm_messages += int(decision["llm_messages"])
                llm_latency_seconds += float(decision["llm_latency_seconds"])
                with transcript_lock:
                    transcript.write(json.dumps(decision["log"], sort_keys=True) + "\n")
                    transcript.flush()
            else:
                move_id = self._choose_checkpoint_move(policy=policy, batch=batch, env=env)

            history.append(format_public_action(current_player, move_id, env.metadata))
            batch = env.step([move_id])
            turns += 1

        rewards = batch.final_rewards[0].detach().cpu().tolist()
        winner = int(max(range(4), key=lambda seat: rewards[seat]))
        return GameResult(
            game_index=game_index,
            seed=game_seed,
            llm_seat=llm_seat,
            winner=winner,
            llm_won=winner == llm_seat,
            turns=turns,
            invalid_responses=invalid_responses,
            retries=retries,
            fallback_moves=fallback_moves,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost=cost,
            llm_messages=llm_messages,
            llm_latency_seconds=llm_latency_seconds,
        )

    def _choose_llm_move(
        self,
        *,
        model_config: LLMModelConfig,
        client: LLMClient,
        batch: RustBatch,
        env: RustVecEnvAdapter,
        game_index: int,
        game_seed: int,
        llm_seat: int,
        history: list[PublicAction],
    ) -> dict[str, Any]:
        options = legal_options(batch.candidate_ids[0], batch.candidate_mask[0], env.metadata)
        prompt = build_prompt(
            seat=llm_seat,
            obs_row=batch.obs[0],
            options=options,
            history=history,
            recent_history_limit=self.config.recent_history_limit,
        )
        public_state = public_state_for_log(
            seat=llm_seat,
            obs_row=batch.obs[0],
            options=options,
            history=history,
            recent_history_limit=self.config.recent_history_limit,
        )
        choice_by_id = {option.choice_id: option for option in options}
        attempts: list[LLMChoice] = []
        selected: MoveOption | None = None
        invalid_response = False
        started_at = time.perf_counter()

        for attempt in range(self.config.response_retries + 1):
            choice = client.choose(prompt=prompt, options=options)
            attempts.append(choice)
            if choice.error is None and choice.choice_id in choice_by_id:
                selected = choice_by_id[choice.choice_id]
                break
            invalid_response = True
            if attempt < self.config.response_retries:
                prompt = (
                    f"{prompt}\n\nYour previous response was invalid. "
                    "Reply with JSON only and choose one listed choice_id."
                )

        fallback = False
        if selected is None:
            fallback = True
            selected = _fallback_option(options, env.metadata)

        final_choice = attempts[-1]
        prompt_tokens = sum(choice.prompt_tokens or 0 for choice in attempts)
        completion_tokens = sum(choice.completion_tokens or 0 for choice in attempts)
        total_tokens = sum(choice.total_tokens or 0 for choice in attempts)
        cost = sum(choice.cost or 0.0 for choice in attempts)
        llm_latency_seconds = sum(choice.latency_seconds for choice in attempts)
        log = {
            "event": "llm_turn",
            "model_name": model_config.name,
            "model": model_config.model,
            "game_index": game_index,
            "deal_seed": game_seed,
            "llm_seat": llm_seat,
            "current_player": llm_seat,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt": prompt,
            "public_state": public_state,
            "raw_response": final_choice.raw_response,
            "reasoning": final_choice.reasoning,
            "choice_id": selected.choice_id,
            "move_id": selected.move_id,
            "invalid_response": invalid_response,
            "retries": max(0, len(attempts) - 1),
            "fallback": fallback,
            "latency_seconds": time.perf_counter() - started_at,
            "llm_api_latency_seconds": llm_latency_seconds,
            "llm_messages": len(attempts),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost": cost,
            "error": final_choice.error,
            "finish_reason": final_choice.finish_reason,
            "provider_error": final_choice.provider_error,
            "response_metadata": final_choice.response_metadata,
        }
        return {
            "move_id": selected.move_id,
            "invalid_response": invalid_response,
            "retries": max(0, len(attempts) - 1),
            "fallback": fallback,
            "choice": final_choice,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost": cost,
            "llm_messages": len(attempts),
            "llm_latency_seconds": llm_latency_seconds,
            "log": log,
        }

    @torch.no_grad()
    def _choose_checkpoint_move(
        self,
        *,
        policy: Big2V2ActorCritic,
        batch: RustBatch,
        env: RustVecEnvAdapter,
    ) -> int:
        if self.opponent_selector is not None:
            return self.opponent_selector(batch, 0, env.metadata)
        with self._policy_lock:
            selection = policy.act(
                batch.obs,
                batch.candidate_ids,
                batch.candidate_mask,
                sample=self.config.opponent_sample,
            )
        return int(selection.move_ids[0].item())


def _fallback_option(options: list[MoveOption], metadata: MoveMetadataTable) -> MoveOption:
    for option in options:
        if option.is_pass:
            return option
    return min(options, key=lambda option: greedy_key(option.move_id, metadata))


def first_legal_opponent(batch: RustBatch, env_idx: int, metadata: MoveMetadataTable) -> int:
    slots = valid_slots(batch.candidate_mask[env_idx])
    if not slots:
        raise ValueError("Cannot choose from an empty candidate row")
    return int(batch.candidate_ids[env_idx, slots[0]].item())


def _summarize(
    *,
    model_name: str,
    results: list[GameResult],
    parallelism: int,
    transcript_path: Path,
    summary_path: Path,
) -> ModelEvalResult:
    games = len(results)
    wins = sum(int(result.llm_won) for result in results)
    seat_breakdown: dict[str, dict[str, int | float]] = {}
    for seat in range(4):
        seat_results = [result for result in results if result.llm_seat == seat]
        seat_games = len(seat_results)
        seat_wins = sum(int(result.llm_won) for result in seat_results)
        seat_breakdown[str(seat)] = {
            "games": seat_games,
            "wins": seat_wins,
            "win_rate": seat_wins / seat_games if seat_games else 0.0,
        }
    return ModelEvalResult(
        model_name=model_name,
        games=games,
        wins=wins,
        win_rate=wins / games if games else 0.0,
        invalid_responses=sum(result.invalid_responses for result in results),
        retries=sum(result.retries for result in results),
        fallback_moves=sum(result.fallback_moves for result in results),
        total_tokens=sum(result.total_tokens for result in results),
        prompt_tokens=sum(result.prompt_tokens for result in results),
        completion_tokens=sum(result.completion_tokens for result in results),
        total_cost=sum(result.cost for result in results),
        average_cost_per_game=sum(result.cost for result in results) / games if games else 0.0,
        average_turns=sum(result.turns for result in results) / games if games else 0.0,
        llm_messages=sum(result.llm_messages for result in results),
        average_latency_per_message=(
            sum(result.llm_latency_seconds for result in results) / sum(result.llm_messages for result in results)
            if sum(result.llm_messages for result in results)
            else 0.0
        ),
        parallelism=parallelism,
        seat_breakdown=seat_breakdown,
        transcript_path=str(transcript_path),
        summary_path=str(summary_path),
        game_results=results,
    )


def _summary_json(summary: ModelEvalResult) -> dict[str, Any]:
    return {
        "model_name": summary.model_name,
        "games": summary.games,
        "wins": summary.wins,
        "win_rate": summary.win_rate,
        "invalid_responses": summary.invalid_responses,
        "retries": summary.retries,
        "fallback_moves": summary.fallback_moves,
        "total_tokens": summary.total_tokens,
        "prompt_tokens": summary.prompt_tokens,
        "completion_tokens": summary.completion_tokens,
        "total_cost": summary.total_cost,
        "average_cost_per_game": summary.average_cost_per_game,
        "average_turns": summary.average_turns,
        "llm_messages": summary.llm_messages,
        "average_latency_per_message": summary.average_latency_per_message,
        "parallelism": summary.parallelism,
        "seat_breakdown": summary.seat_breakdown,
        "transcript_path": summary.transcript_path,
        "summary_path": summary.summary_path,
        "games_detail": [result.__dict__ for result in summary.game_results],
    }


def _safe_name(name: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in name).strip("_") or "model"
