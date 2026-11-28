from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from big2.llm_evals.config import LLMModelConfig
from big2.llm_evals.state_format import MoveOption, system_prompt


class LLMClient(Protocol):
    def choose(self, *, prompt: str, options: list[MoveOption]) -> LLMChoice:
        ...


class MoveResponse(BaseModel):
    choice_id: int = Field(..., ge=1)
    reasoning: str | None = None


@dataclass(frozen=True)
class LLMChoice:
    choice_id: int | None
    raw_response: str
    reasoning: str | None
    latency_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost: float | None = None
    error: str | None = None
    finish_reason: str | None = None
    provider_error: Any | None = None
    response_metadata: dict[str, Any] | None = None


class OpenRouterLLMClient:
    endpoint = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, config: LLMModelConfig):
        self.config = config
        self._messages = [{"role": "system", "content": system_prompt()}]
        self._api_key = _openrouter_api_key()
        if not self._api_key:
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouter LLM evals")

    def choose(self, *, prompt: str, options: list[MoveOption]) -> LLMChoice:
        started_at = time.perf_counter()
        messages = [*self._messages, {"role": "user", "content": prompt}]
        try:
            payload: dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "temperature": self.config.temperature,
                "max_tokens": _max_tokens_for_request(self.config),
            }
            if self.config.reasoning_effort is not None:
                payload["reasoning"] = {
                    "effort": self.config.reasoning_effort,
                    "exclude": self.config.reasoning_exclude,
                }
            if self.config.structured_output:
                payload["response_format"] = _move_response_format()

            response = _post_json(
                url=self.endpoint,
                api_key=self._api_key,
                payload=payload,
                timeout=self.config.timeout_seconds,
            )
            latency = time.perf_counter() - started_at
            if "error" in response:
                raise RuntimeError(f"OpenRouter error: {response['error']}")
            if "choices" not in response:
                raise RuntimeError(f"OpenRouter response missing choices: {response}")
            choice_payload = response["choices"][0]
            raw = str(choice_payload["message"].get("content") or "").strip()
            parsed = parse_move_response(raw)
            usage = response.get("usage") or {}
            return LLMChoice(
                choice_id=parsed.choice_id,
                raw_response=raw,
                reasoning=parsed.reasoning,
                latency_seconds=latency,
                prompt_tokens=_optional_int(usage.get("prompt_tokens")),
                completion_tokens=_optional_int(usage.get("completion_tokens")),
                total_tokens=_optional_int(usage.get("total_tokens")),
                cost=_optional_float(usage.get("cost")),
                finish_reason=choice_payload.get("finish_reason"),
                response_metadata=_response_metadata(response),
            )
        except Exception as exc:
            return LLMChoice(
                choice_id=None,
                raw_response="",
                reasoning=None,
                latency_seconds=time.perf_counter() - started_at,
                error=str(exc),
                provider_error=_provider_error_from_exception(exc),
            )


def parse_move_response(raw: str) -> MoveResponse:
    raw = raw.strip()
    candidates = [raw]
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            return MoveResponse.model_validate(json.loads(candidate))
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
    raise ValueError(f"Could not parse LLM move response as JSON: {last_error}")


def _post_json(
    *,
    url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float | None,
) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {body}") from exc
    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise ValueError("OpenRouter response must be a JSON object")
    return parsed


def _optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def _optional_float(value: Any) -> float | None:
    return float(value) if value is not None else None


def _openrouter_api_key() -> str | None:
    load_dotenv(override=False)
    return os.environ.get("OPENROUTER_API_KEY")


def _max_tokens_for_request(config: LLMModelConfig) -> int:
    if config.reasoning_effort is None or config.reasoning_effort == "none":
        return config.max_tokens
    return max(config.max_tokens, config.reasoning_max_tokens)


def _move_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "big2_move_response",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "choice_id": {
                        "type": "integer",
                        "minimum": 1,
                    },
                    "reasoning": {
                        "type": "string",
                    },
                },
                "required": ["choice_id"],
            },
        },
    }


def _response_metadata(response: dict[str, Any]) -> dict[str, Any]:
    return {
        key: response.get(key)
        for key in ("id", "provider", "model", "created")
        if key in response
    }


def _provider_error_from_exception(exc: Exception) -> Any | None:
    message = str(exc)
    marker = "OpenRouter error: "
    if marker not in message:
        return None
    _, payload = message.split(marker, 1)
    try:
        return json.loads(payload.replace("'", '"'))
    except json.JSONDecodeError:
        return payload
