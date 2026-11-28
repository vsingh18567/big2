from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

DEFAULT_CHECKPOINT = (
    "runs/big2_v2/dynamic_action_winloss_table_profiles_seed2442_checkpoints/batch_000550.pt"
)


class LLMModelConfig(BaseModel):
    name: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=200, ge=1)
    timeout_seconds: float | None = Field(default=None, gt=0.0)
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None
    reasoning_exclude: bool = True
    reasoning_max_tokens: int = Field(default=1200, ge=1)
    structured_output: bool = True


class LLMEvalConfig(BaseModel):
    checkpoint: str = DEFAULT_CHECKPOINT
    games_per_model: int = Field(default=20, ge=1)
    parallelism: int = Field(default=1, ge=1)
    seed: int = 9200
    max_candidates: int = Field(default=256, ge=1)
    output_dir: str = "runs/llm_evals"
    device: str = "cpu"
    response_retries: int = Field(default=1, ge=0)
    recent_history_limit: int = Field(default=12, ge=0)
    opponent_sample: bool = False
    models: list[LLMModelConfig] = Field(..., min_length=1)

    @field_validator("models")
    @classmethod
    def model_names_must_be_unique(cls, models: list[LLMModelConfig]) -> list[LLMModelConfig]:
        names = [model.name for model in models]
        if len(names) != len(set(names)):
            raise ValueError("model names must be unique")
        return models


def load_eval_config(path: str | Path) -> LLMEvalConfig:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError("LLM eval config must be a JSON object")
    return LLMEvalConfig.model_validate(raw)


def config_to_jsonable(config: LLMEvalConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")
