from __future__ import annotations

import json
import os
from pathlib import Path

import big2.llm_evals.openrouter_player as openrouter_player
from big2.llm_evals.config import LLMEvalConfig, load_eval_config
from big2.llm_evals.match_runner import LLMMatchRunner, first_legal_opponent
from big2.llm_evals.openrouter_player import LLMChoice, OpenRouterLLMClient, parse_move_response
from big2.llm_evals.seat_rotation import shuffled_balanced_seats
from big2.llm_evals.state_format import (
    build_prompt,
    format_public_action,
    legal_options,
    public_state_for_log,
)
from big2.training.big2_v2.env_adapter import RustVecEnvAdapter


class FakeLLMClient:
    def choose(self, *, prompt, options):
        for option in options:
            if not option.is_pass:
                return LLMChoice(
                    choice_id=option.choice_id,
                    raw_response=json.dumps({"choice_id": option.choice_id, "reasoning": "fake"}),
                    reasoning="fake",
                    latency_seconds=0.0,
                    prompt_tokens=1,
                    completion_tokens=1,
                    total_tokens=2,
                    cost=0.0,
                )
        return LLMChoice(
            choice_id=options[0].choice_id,
            raw_response=json.dumps({"choice_id": options[0].choice_id}),
            reasoning=None,
            latency_seconds=0.0,
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            cost=0.0,
        )


def test_config_loads_multiple_models(tmp_path: Path) -> None:
    config_path = tmp_path / "llm_eval.json"
    config_path.write_text(
        json.dumps(
            {
                "games_per_model": 3,
                "parallelism": 2,
                "models": [
                    {"name": "a", "model": "openrouter/openai/gpt-4o-mini"},
                    {"name": "b", "model": "openrouter/anthropic/claude-sonnet-4.5", "temperature": 0.1},
                ],
            }
        )
    )

    config = load_eval_config(config_path)

    assert config.games_per_model == 3
    assert config.parallelism == 2
    assert [model.name for model in config.models] == ["a", "b"]
    assert config.models[1].temperature == 0.1


def test_seeded_seat_rotation_is_balanced_in_four_game_blocks() -> None:
    seats = shuffled_balanced_seats(games=10, seed=123)

    assert sorted(seats[:4]) == [0, 1, 2, 3]
    assert sorted(seats[4:8]) == [0, 1, 2, 3]
    assert seats == shuffled_balanced_seats(games=10, seed=123)


def test_prompt_is_compact_public_state_without_internal_move_metadata() -> None:
    env = RustVecEnvAdapter(num_envs=1, seed=123, max_candidates=256, device="cpu")
    batch = env.reset()
    seat = int(batch.current_player[0].item())
    options = legal_options(batch.candidate_ids[0], batch.candidate_mask[0], env.metadata)

    prompt = build_prompt(
        seat=seat,
        obs_row=batch.obs[0],
        options=options,
        history=[],
        recent_history_limit=12,
    )

    assert "Your hand (" in prompt
    assert "Played cards:" in prompt
    assert "Legal moves:" in prompt
    assert "(left=" in prompt
    assert '"choice_id"' in prompt
    assert "move_id" not in prompt
    assert "primary" not in prompt.lower()
    assert "high_suit" not in prompt


def test_played_cards_are_attributed_without_hidden_opponent_hands() -> None:
    env = RustVecEnvAdapter(num_envs=1, seed=123, max_candidates=256, device="cpu")
    batch = env.reset()
    first_player = int(batch.current_player[0].item())
    first_move = int(batch.candidate_ids[0, 0].item())
    history = [format_public_action(first_player, first_move, env.metadata)]

    state = public_state_for_log(
        seat=first_player,
        obs_row=batch.obs[0],
        options=legal_options(batch.candidate_ids[0], batch.candidate_mask[0], env.metadata),
        history=history,
        recent_history_limit=12,
    )

    assert state["played_cards"][str(first_player)]
    assert set(state["played_cards"]) == {"0", "1", "2", "3"}
    assert "hand" in state
    assert "opponent_hands" not in state


def test_parse_move_response_accepts_json_inside_text() -> None:
    parsed = parse_move_response('choice: {"choice_id": 3, "reasoning": "ok"}')

    assert parsed.choice_id == 3
    assert parsed.reasoning == "ok"


def test_openrouter_client_posts_reasoning_and_usage_cost(monkeypatch) -> None:
    captured = {}

    def fake_post_json(*, url, api_key, payload, timeout):
        captured.update({"url": url, "api_key": api_key, "payload": payload, "timeout": timeout})
        return {
            "choices": [{"message": {"content": '{"choice_id": 1, "reasoning": "ok"}'}}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
                "cost": 0.0015,
            },
        }

    monkeypatch.setattr(openrouter_player, "_post_json", fake_post_json)
    monkeypatch.setitem(os.environ, "OPENROUTER_API_KEY", "test-key")
    config = LLMEvalConfig(
        models=[
            {
                "name": "gpt",
                "model": "openrouter/openai/gpt-5.4-mini",
                "reasoning_effort": "medium",
            }
        ]
    )

    choice = OpenRouterLLMClient(config.models[0]).choose(prompt="Legal moves:\n1. Pass", options=[])

    assert choice.choice_id == 1
    assert choice.cost == 0.0015
    assert captured["api_key"] == "test-key"
    assert captured["payload"]["reasoning"] == {"effort": "medium", "exclude": True}
    schema = captured["payload"]["response_format"]["json_schema"]["schema"]
    assert schema["required"] == ["choice_id"]


def test_fake_llm_completes_one_game_against_simple_opponents(tmp_path: Path) -> None:
    config = LLMEvalConfig(
        games_per_model=1,
        seed=321,
        max_candidates=256,
        output_dir=str(tmp_path),
        models=[{"name": "fake", "model": "fake/model"}],
    )
    runner = LLMMatchRunner(
        config=config,
        client_factory=lambda _model: FakeLLMClient(),
        opponent_selector=first_legal_opponent,
        policy=object(),  # Opponent selector bypasses checkpoint policy in this test.
    )

    results = runner.run_all()

    assert len(results) == 1
    assert results[0].games == 1
    assert Path(results[0].transcript_path).exists()
    assert Path(results[0].summary_path).exists()


def test_multiple_models_use_same_deals_and_seats(tmp_path: Path) -> None:
    config = LLMEvalConfig(
        games_per_model=4,
        parallelism=2,
        seed=321,
        max_candidates=256,
        output_dir=str(tmp_path),
        models=[
            {"name": "fake_a", "model": "fake/a"},
            {"name": "fake_b", "model": "fake/b"},
        ],
    )
    runner = LLMMatchRunner(
        config=config,
        client_factory=lambda _model: FakeLLMClient(),
        opponent_selector=first_legal_opponent,
        policy=object(),  # Opponent selector bypasses checkpoint policy in this test.
    )

    results = runner.run_all()
    schedule_a = [(game.seed, game.llm_seat) for game in results[0].game_results]
    schedule_b = [(game.seed, game.llm_seat) for game in results[1].game_results]

    assert schedule_a == schedule_b
    assert sorted(seat for _seed, seat in schedule_a) == [0, 1, 2, 3]
    assert results[0].parallelism == 2
